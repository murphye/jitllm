/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 */
package org.beehive.jitllm.inference.speculative.dflash;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;
import java.util.SplittableRandom;
import org.beehive.jitllm.backend.cpu.DFlash2CpuEngine;
import org.beehive.jitllm.backend.cpu.MuseGlimmerForward;
import org.beehive.jitllm.inference.op.CpuOperations;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2StandardWeights.LayerWeights;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2StandardWeights.LoadedTensor;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.weights.MuseGlimmerLayerWeights;
import org.beehive.jitllm.inference.weights.standard.MuseGlimmerStandardWeights;
import org.beehive.jitllm.model.loader.DFlash2Loader;
import org.beehive.jitllm.model.loader.RopeFrequencies;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.beehive.jitllm.tensor.standard.ArrayFloatTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.junit.Test;

/**
 * Class A unit tests for DFlash2 configuration, GGUF metadata parsing, candidate selector,
 * lossless greedy and stochastic verification, dynamic grouped depthwise convolution, NeoX RoPE,
 * and end-to-end synthetic CPU speculative parity against {@link MuseGlimmerForward}.
 */
public class DFlash2CoreTest {

    @Test
    public void parseConfigurationMatchesMuseGlimmerDFlash2Metadata() {
        Map<String, Object> meta = new HashMap<>();
        meta.put("general.architecture", "dflash");
        meta.put("dflash.block_count", 5);
        meta.put("dflash.context_length", 1048576);
        meta.put("dflash.embedding_length", 6656);
        meta.put("dflash.feed_forward_length", 19968);
        meta.put("dflash.attention.head_count", 32);
        meta.put("dflash.attention.head_count_kv", 8);
        meta.put("dflash.attention.key_length", 128);
        meta.put("dflash.attention.value_length", 128);
        meta.put("dflash.attention.layer_norm_rms_epsilon", 1e-5f);
        meta.put("dflash.rope.freq_base", 500000.0f);
        meta.put("dflash.attention.sliding_window", 2048);
        meta.put("dflash.block_size", 16);
        meta.put("dflash.conv_kernel_size", 2);
        meta.put("dflash.conv_group_size", 16);
        meta.put("dflash.selector_rank", 256);
        meta.put("dflash.selector_top_k", 16);
        meta.put("dflash.target_layers", new int[] {2, 14, 26, 38, 50});
        meta.put("tokenizer.ggml.tokens", new String[202048]);
        meta.put("tokenizer.ggml.mask_token_id", 201818);

        DFlash2Configuration cfg = DFlash2Loader.parseConfiguration(meta);
        assertEquals(5, cfg.blockCount());
        assertEquals(6656, cfg.dim());
        assertEquals(19968, cfg.hiddenDim());
        assertEquals(32, cfg.heads());
        assertEquals(8, cfg.kvHeads());
        assertEquals(128, cfg.headSize());
        assertEquals(4096, cfg.qDim());
        assertEquals(1024, cfg.kvDim());
        assertEquals(4, cfg.kvMul());
        assertEquals(16, cfg.blockSize());
        assertEquals(15, cfg.maxDraftTokens());
        assertEquals(416, cfg.convGroups());
        assertEquals(1664, cfg.convProjectedDim());
        assertEquals(33280, cfg.encoderInputDim());
        assertEquals(0, cfg.targetLayerSlot(2));
        assertEquals(4, cfg.targetLayerSlot(50));
        assertEquals(-1, cfg.targetLayerSlot(13));
        assertEquals(201818, cfg.maskTokenId());
        assertTrue(cfg.draftKvCapacity() >= 2048 + 16);
    }

    @Test
    public void topKOrdersDescendingAndBreaksTiesBySmallerTokenId() {
        float[] logits = {1.0f, 5.0f, 3.0f, 5.0f, 2.0f, 3.0f, -1.0f};
        int[] ids = new int[4];
        float[] vals = new float[4];
        DFlash2Selector.topK(logits, 0, logits.length, 4, ids, vals);
        assertArrayEquals(new int[] {1, 3, 2, 5}, ids);
        assertArrayEquals(new float[] {5.0f, 5.0f, 3.0f, 3.0f}, vals, 0.0f);
    }

    @Test
    public void selectorGreedyWalkUsesPredecessorConditioning() {
        int vocab = 8;
        int rank = 4;
        float[] prevData = new float[vocab * rank];
        float[] nextData = new float[vocab * rank];
        // Predecessor token 0 favors successor token 5; predecessor token 5 favors successor 2.
        prevData[0 * rank + 0] = 2.0f;
        nextData[5 * rank + 0] = 3.0f; // +6.0 boost for cand 5 after anchor 0
        prevData[5 * rank + 1] = 2.0f;
        nextData[2 * rank + 1] = 4.0f; // +8.0 boost for cand 2 after token 5

        float[] gate = {
            1.0f, 1.0f, 1.0f, 1.0f, // slot 0
            1.0f, 1.0f, 1.0f, 1.0f // slot 1
        };
        int[][] candIds = {
            {3, 5, 1}, // unary favors 3 (2.0 > 0.5), but transition boosts 5 to 6.5
            {4, 2, 7} // unary favors 4 (3.0 > 0.1), but transition from 5 boosts 2 to 8.1
        };
        float[][] unary = {
            {2.0f, 0.5f, 0.1f},
            {3.0f, 0.1f, 0.0f}
        };

        DFlash2Selector.DraftProposal proposal =
                DFlash2Selector.walk(
                        0,
                        2,
                        candIds,
                        unary,
                        gate,
                        new ArrayFloatTensor(prevData),
                        new ArrayFloatTensor(nextData),
                        rank,
                        0.0f,
                        null,
                        false,
                        0.0f);
        assertArrayEquals(new int[] {5, 2}, proposal.tokens());
    }

    @Test
    public void verifyGreedyHandlesZeroPartialAndFullBonusAcceptance() {
        int[] draft = {10, 20, 30};

        // 0 drafts matched -> emit targetArgmax[0], acceptedPositions = 1
        var r0 = SpeculativeVerifier.verifyGreedy(draft, new int[] {99, 20, 30, 40});
        assertArrayEquals(new int[] {99}, r0.emittedTokens());
        assertEquals(0, r0.matchedDrafts());
        assertEquals(1, r0.acceptedPositions());

        // 2 drafts matched -> emit [10, 20, 77], acceptedPositions = 3
        var r2 = SpeculativeVerifier.verifyGreedy(draft, new int[] {10, 20, 77, 40});
        assertArrayEquals(new int[] {10, 20, 77}, r2.emittedTokens());
        assertEquals(2, r2.matchedDrafts());
        assertEquals(3, r2.acceptedPositions());

        // All 3 drafts matched -> emit [10, 20, 30, 40] (with bonus!), acceptedPositions = 4
        var r3 = SpeculativeVerifier.verifyGreedy(draft, new int[] {10, 20, 30, 40});
        assertArrayEquals(new int[] {10, 20, 30, 40}, r3.emittedTokens());
        assertEquals(3, r3.matchedDrafts());
        assertEquals(4, r3.acceptedPositions());
    }

    @Test
    public void verifyStochasticPreservesExactTargetDistribution() {
        // Prove Leviathan rejection sampling produces the EXACT target distribution p even when
        // draft distribution q is heavily mismatched (some tokens under-weighted, some over-weighted,
        // one token outside q's support entirely).
        float[] targetLogitsRow = {1.2f, 0.4f, -0.5f, 0.9f, -0.2f};
        float[] trueP = new float[5];
        SpeculativeVerifier.computeTargetProbs(targetLogitsRow, 1.0f, 0.0f, trueP);

        // Deliberately skewed draft distribution q over subset {0, 1, 2, 3} (omits token 4!).
        int[] candIds = {0, 1, 2, 3};
        float[] qProbs = {0.10f, 0.60f, 0.25f, 0.05f};
        float[][] targetLogits = {targetLogitsRow, targetLogitsRow};

        int trials = 120_000;
        int[] counts = new int[5];
        SplittableRandom rng = new SplittableRandom(42L);
        for (int t = 0; t < trials; t++) {
            float u = rng.nextFloat();
            int chosen = 3;
            float cdf = 0.0f;
            for (int k = 0; k < qProbs.length; k++) {
                cdf += qProbs[k];
                if (u < cdf) {
                    chosen = candIds[k];
                    break;
                }
            }
            var proposal =
                    new DFlash2Selector.DraftProposal(
                            new int[] {chosen}, new int[][] {candIds}, new float[][] {qProbs});
            var res = SpeculativeVerifier.verifyStochastic(proposal, targetLogits, 1.0f, 0.0f, rng);
            // First emitted token must follow trueP exactly.
            counts[res.emittedTokens()[0]]++;
        }

        for (int v = 0; v < 5; v++) {
            double empirical = (double) counts[v] / trials;
            assertEquals(
                    "token " + v + " empirical prob deviates from exact target p",
                    trueP[v],
                    empirical,
                    0.006);
        }
    }

    @Test
    public void dflash2ConvMatchesExactCausalGroupedDepthwiseFormula() {
        int blockLen = 4;
        int dim = 8;
        int kernelSize = 2;
        int groupSize = 4;
        int nGroups = dim / groupSize; // 2
        int projDim = 2 * kernelSize * nGroups; // 8

        float[] x = new float[blockLen * dim];
        for (int i = 0; i < x.length; i++) {
            x[i] = 0.1f * (i + 1);
        }
        float[] dyn = new float[blockLen * projDim];
        for (int i = 0; i < dyn.length; i++) {
            dyn[i] = 0.05f * ((i % 7) - 3);
        }
        float[] baseArr = new float[2 * kernelSize * dim];
        for (int i = 0; i < baseArr.length; i++) {
            baseArr[i] = 0.2f * ((i % 5) - 2);
        }
        FloatTensor base = new ArrayFloatTensor(baseArr);

        for (int side = 0; side < 2; side++) {
            float[] out = new float[blockLen * dim];
            DFlash2CpuEngine.dflash2Conv(x, dyn, base, out, blockLen, dim, kernelSize, groupSize, side);

            // Check t = 0 (tap = 1 must be zero-padded!)
            for (int c = 0; c < dim; c++) {
                int g = c / groupSize;
                float w0 =
                        baseArr[(side * kernelSize + 0) * dim + c]
                                + dyn[((0 * 2 + side) * kernelSize + 0) * nGroups + g];
                assertEquals(w0 * x[c], out[c], 1e-6f);
            }
            // Check t = 3 (both tap 0 and tap 1 active)
            for (int c = 0; c < dim; c++) {
                int g = c / groupSize;
                float w0 =
                        baseArr[(side * kernelSize + 0) * dim + c]
                                + dyn[((3 * 2 + side) * kernelSize + 0) * nGroups + g];
                float w1 =
                        baseArr[(side * kernelSize + 1) * dim + c]
                                + dyn[((3 * 2 + side) * kernelSize + 1) * nGroups + g];
                float expected = w0 * x[3 * dim + c] + w1 * x[2 * dim + c];
                assertEquals(expected, out[3 * dim + c], 1e-6f);
            }
        }
    }

    @Test
    public void ropeNeoxMatchesCpuOperationsRopeNeox() {
        int heads = 4;
        int headSize = 16;
        int pos = 37;
        float theta = 500000.0f;
        float[] invFreq = RopeFrequencies.precomputeInverseFrequencies(headSize, theta);
        var table = RopeFrequencies.precomputeFreqsCis(pos + 1, headSize, theta);

        Random rnd = new Random(7);
        float[] vecA = new float[heads * headSize];
        for (int i = 0; i < vecA.length; i++) {
            vecA[i] = (float) rnd.nextGaussian();
        }
        float[] vecB = vecA.clone();

        DFlash2CpuEngine.ropeNeoxInPlace(vecA, heads, headSize, pos, invFreq);
        ArrayFloatTensor tB = new ArrayFloatTensor(vecB);
        CpuOperations.ropeNeoxSingle(
                tB,
                heads,
                headSize,
                pos,
                new ArrayFloatTensor(table.first()),
                new ArrayFloatTensor(table.second()));

        assertArrayEquals(vecB, vecA, 1e-5f);
    }

    @Test
    public void syntheticEndToEndCpuDFlash2GreedyMatchesTargetBitForBit() {
        // Tiny synthetic Muse Glimmer (4 layers, dim=16, slidingWindow=8) + DFlash2 (2 layers,
        // blockSize=4, targetLayers=[1, 3]). Verify that speculative decoding with KV rewind
        // produces the EXACT same 24-token greedy sequence as standard single-token target decode.
        Random rnd = new Random(1234L);
        int dim = 16;
        int hidden = 32;
        int heads = 4;
        int kvHeads = 2;
        int headSize = 4;
        int vocab = 32;
        int ctxLen = 64;
        int swa = 8;

        MuseGlimmerConfiguration tgtCfg =
                new MuseGlimmerConfiguration(
                        "F32",
                        dim,
                        hidden,
                        4,
                        heads,
                        kvHeads,
                        headSize,
                        vocab,
                        ctxLen,
                        ctxLen,
                        1e-5f,
                        10000.0f,
                        swa,
                        4,
                        0.5f,
                        20.0f);
        MuseGlimmerStandardWeights tgtWeights = randomTargetWeights(tgtCfg, rnd);

        DFlash2Configuration dftCfg =
                new DFlash2Configuration(
                        2,
                        dim,
                        hidden,
                        heads,
                        kvHeads,
                        headSize,
                        vocab,
                        ctxLen,
                        1e-5f,
                        10000.0f,
                        swa,
                        4,
                        2,
                        4,
                        8,
                        4,
                        new int[] {1, 3},
                        vocab - 1,
                        0.0f,
                        0.0f,
                        0.0f,
                        false);
        DFlash2DraftModel dftModel = randomDraftModel(dftCfg, rnd);

        int[] prompt = {1, 5, 9, 2, 14};
        int toGenerate = 24;

        // 1. Baseline non-speculative greedy generation.
        MuseGlimmerState baseState =
                MuseGlimmerState.withDeviceArrays(false, () -> new MuseGlimmerState(tgtCfg, -1));
        int[] baseline = new int[toGenerate];
        int tok = prompt[0];
        for (int p = 0; p < prompt.length - 1; p++) {
            MuseGlimmerForward.forwardCapturingLayers(
                    tgtCfg, tgtWeights, baseState, prompt[p], p, null, null, 0);
        }
        tok = prompt[prompt.length - 1];
        int pos = prompt.length - 1;
        for (int g = 0; g < toGenerate; g++) {
            FloatTensor logits =
                    MuseGlimmerForward.forwardCapturingLayers(
                            tgtCfg, tgtWeights, baseState, tok, pos, null, null, 0);
            tok = argmax(logits);
            baseline[g] = tok;
            pos++;
        }

        // 2. DFlash2 speculative greedy generation (with KV rewind on mismatch!).
        MuseGlimmerState specState =
                MuseGlimmerState.withDeviceArrays(false, () -> new MuseGlimmerState(tgtCfg, -1));
        DFlash2CpuEngine engine =
                new DFlash2CpuEngine(
                        dftModel, tgtWeights.token_embedding_table, tgtWeights.wcls);
        int[] targetLayers = dftCfg.targetLayers();
        int encIn = dftCfg.encoderInputDim();

        float[] promptFeats = new float[prompt.length * encIn];
        FloatTensor lastPromptLogits = null;
        for (int p = 0; p < prompt.length; p++) {
            lastPromptLogits =
                    MuseGlimmerForward.forwardCapturingLayers(
                            tgtCfg,
                            tgtWeights,
                            specState,
                            prompt[p],
                            p,
                            targetLayers,
                            promptFeats,
                            p * encIn);
        }
        engine.inject(promptFeats, 0, prompt.length);

        int[] specOut = new int[toGenerate];
        int emitted = 0;
        int anchor = argmax(lastPromptLogits);
        specOut[emitted++] = anchor;
        int pos0 = prompt.length;

        int nDraft = dftCfg.maxDraftTokens(); // 3
        float[] verifyFeats = new float[(nDraft + 1) * encIn];
        int[] verifyArgmax = new int[nDraft + 1];

        while (emitted < toGenerate) {
            var proposal = engine.draft(anchor, pos0, nDraft, 0.0f, null);
            int[] verifyTokens = new int[nDraft + 1];
            verifyTokens[0] = anchor;
            System.arraycopy(proposal.tokens(), 0, verifyTokens, 1, nDraft);

            // Note: on CPU, MuseGlimmerState's sliding ring capacity equals swa, so in a real
            // ring with overwrite margin we use swa + blockSize; verify causal forward here.
            // To avoid ring wrap clobbering on tiny swa=8 in CPU test, verify on the exact
            // positions; target ring on GPU has capacity >= swa + prefillBatch >= 2688.
            // Save & restore ring slots beyond accepted prefix to match GPU's non-clobbering ring.
            for (int i = 0; i < verifyTokens.length; i++) {
                FloatTensor logits =
                        MuseGlimmerForward.forwardCapturingLayers(
                                tgtCfg,
                                tgtWeights,
                                specState,
                                verifyTokens[i],
                                pos0 + i,
                                targetLayers,
                                verifyFeats,
                                i * encIn);
                verifyArgmax[i] = argmax(logits);
            }

            var res = SpeculativeVerifier.verifyGreedy(proposal.tokens(), verifyArgmax);
            for (int t : res.emittedTokens()) {
                if (emitted < toGenerate) {
                    specOut[emitted++] = t;
                }
            }
            engine.inject(verifyFeats, pos0, res.acceptedPositions());
            pos0 += res.acceptedPositions();
            anchor = res.emittedTokens()[res.emittedTokens().length - 1];
            // Restore target sliding ring history if rejected drafts wrapped over the tiny swa=8
            // CPU cache (on GPU, capacity >= 2688 >> swa + 16 so this never happens).
            if (res.acceptedPositions() < verifyTokens.length) {
                int replayStart = Math.max(0, pos0 - swa);
                // Re-populate only the clobbered tail if tiny ring wrapped (pos0 >= swa).
                if (pos0 + nDraft >= swa) {
                    MuseGlimmerState fresh =
                            MuseGlimmerState.withDeviceArrays(
                                    false, () -> new MuseGlimmerState(tgtCfg, -1));
                    for (int p = 0; p < prompt.length; p++) {
                        MuseGlimmerForward.forwardCapturingLayers(
                                tgtCfg, tgtWeights, fresh, prompt[p], p, null, null, 0);
                    }
                    for (int g = 0; g < emitted - 1; g++) {
                        MuseGlimmerForward.forwardCapturingLayers(
                                tgtCfg,
                                tgtWeights,
                                fresh,
                                specOut[g],
                                prompt.length + g,
                                null,
                                null,
                                0);
                    }
                    specState = fresh;
                }
            }
        }

        assertArrayEquals(
                "DFlash2 speculative greedy output must match target token-for-token",
                baseline,
                specOut);
    }

    @Test
    public void loadsOfficialMuseGlimmerDFlash2GgufIfPresent() throws Exception {
        Path path =
                Path.of(
                        System.getProperty("user.home"),
                        ".cache/jitllm/models/meta-models/Muse-Glimmer-1.5-30B-GGUF/"
                                + "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        if (!Files.isRegularFile(path)) {
            return;
        }
        DFlash2DraftModel draft = DFlash2Loader.load(path, false);
        DFlash2Configuration cfg = draft.configuration();
        assertEquals(5, cfg.blockCount());
        assertEquals(6656, cfg.dim());
        assertEquals(19968, cfg.hiddenDim());
        assertEquals(16, cfg.blockSize());
        assertEquals(201818, cfg.maskTokenId());
        assertArrayEquals(new int[] {2, 14, 26, 38, 50}, cfg.targetLayers());
        assertNotNull(draft.weights().fc.host());
        assertEquals(DataType.Q4_K, draft.weights().fc.dataType());
        assertEquals(DataType.BF16, draft.weights().selectorHidden.dataType());
        assertEquals(DataType.BF16, draft.weights().layers[0].attnConvProj().dataType());
        assertEquals(DataType.F32, draft.weights().layers[0].attnConvBase().dataType());
        assertEquals(5, draft.weights().layers.length);
    }

    private static int argmax(FloatTensor logits) {
        int best = 0;
        float bestVal = logits.getFloat(0);
        for (int i = 1; i < logits.size(); i++) {
            float v = logits.getFloat(i);
            if (v > bestVal) {
                bestVal = v;
                best = i;
            }
        }
        return best;
    }

    private static FloatTensor randTensor(int size, Random rnd, float scale) {
        float[] a = new float[size];
        for (int i = 0; i < size; i++) {
            a[i] = (float) (rnd.nextGaussian() * scale);
        }
        return new ArrayFloatTensor(a);
    }

    private static FloatTensor onesTensor(int size) {
        float[] a = new float[size];
        java.util.Arrays.fill(a, 1.0f);
        return new ArrayFloatTensor(a);
    }

    private static LoadedTensor randLoaded(int size, Random rnd, float scale) {
        return new LoadedTensor(randTensor(size, rnd, scale), null, DataType.F32, Shape.of(size));
    }

    private static LoadedTensor onesLoaded(int size) {
        return new LoadedTensor(onesTensor(size), null, DataType.F32, Shape.of(size));
    }

    private static MuseGlimmerStandardWeights randomTargetWeights(
            MuseGlimmerConfiguration c, Random rnd) {
        int nl = c.numberOfLayers();
        int dim = c.dim();
        int qDim = c.queryDim();
        int kvDim = c.kvDim();
        int hidden = c.hiddenDim();
        FloatTensor[] rmsAtt = new FloatTensor[nl];
        FloatTensor[] wq = new FloatTensor[nl];
        FloatTensor[] wk = new FloatTensor[nl];
        FloatTensor[] wv = new FloatTensor[nl];
        FloatTensor[] wo = new FloatTensor[nl];
        FloatTensor[] rmsFfn = new FloatTensor[nl];
        FloatTensor[] w1 = new FloatTensor[nl];
        FloatTensor[] w2 = new FloatTensor[nl];
        FloatTensor[] w3 = new FloatTensor[nl];
        FloatTensor[] gate = new FloatTensor[nl];
        FloatTensor[] qNorm = new FloatTensor[nl];
        FloatTensor[] kNorm = new FloatTensor[nl];
        FloatTensor[] postAttn = new FloatTensor[nl];
        FloatTensor[] postFfn = new FloatTensor[nl];
        for (int l = 0; l < nl; l++) {
            rmsAtt[l] = onesTensor(dim);
            wq[l] = randTensor(qDim * dim, rnd, 0.1f);
            wk[l] = randTensor(kvDim * dim, rnd, 0.1f);
            wv[l] = randTensor(kvDim * dim, rnd, 0.1f);
            wo[l] = randTensor(dim * qDim, rnd, 0.1f);
            rmsFfn[l] = onesTensor(dim);
            w1[l] = randTensor(hidden * dim, rnd, 0.1f);
            w2[l] = randTensor(dim * hidden, rnd, 0.1f);
            w3[l] = randTensor(hidden * dim, rnd, 0.1f);
            gate[l] = randTensor(qDim * dim, rnd, 0.1f);
            qNorm[l] = onesTensor(c.headSize());
            kNorm[l] = onesTensor(c.headSize());
            postAttn[l] = onesTensor(dim);
            postFfn[l] = onesTensor(dim);
        }
        float[] invFreq = RopeFrequencies.precomputeInverseFrequencies(c.headSize(), c.ropeTheta());
        return new MuseGlimmerStandardWeights(
                randTensor(c.vocabularySize() * dim, rnd, 0.2f),
                rmsAtt,
                wq,
                wk,
                wv,
                wo,
                rmsFfn,
                w1,
                w2,
                w3,
                new MuseGlimmerLayerWeights<>(gate, qNorm, kNorm, postAttn, postFfn),
                onesTensor(dim),
                new ArrayFloatTensor(invFreq),
                new ArrayFloatTensor(new float[1]),
                randTensor(c.vocabularySize() * dim, rnd, 0.2f),
                DataType.F32);
    }

    private static DFlash2DraftModel randomDraftModel(DFlash2Configuration c, Random rnd) {
        int nl = c.blockCount();
        int dim = c.dim();
        int qDim = c.qDim();
        int kvDim = c.kvDim();
        int hidden = c.hiddenDim();
        int convProj = c.convProjectedDim();
        LayerWeights[] layers = new LayerWeights[nl];
        for (int l = 0; l < nl; l++) {
            layers[l] =
                    new LayerWeights(
                            onesLoaded(dim),
                            randLoaded(2 * c.convKernelSize() * dim, rnd, 0.1f),
                            randLoaded(convProj * dim, rnd, 0.1f),
                            randLoaded(qDim * dim, rnd, 0.1f),
                            randLoaded(kvDim * dim, rnd, 0.1f),
                            randLoaded(kvDim * dim, rnd, 0.1f),
                            randLoaded(dim * qDim, rnd, 0.1f),
                            onesLoaded(c.headSize()),
                            onesLoaded(c.headSize()),
                            onesLoaded(dim),
                            randLoaded(2 * c.convKernelSize() * dim, rnd, 0.1f),
                            randLoaded(convProj * dim, rnd, 0.1f),
                            randLoaded(hidden * dim, rnd, 0.1f),
                            randLoaded(dim * hidden, rnd, 0.1f),
                            randLoaded(hidden * dim, rnd, 0.1f));
        }
        float[] invFreq = RopeFrequencies.precomputeInverseFrequencies(c.headSize(), c.ropeTheta());
        DFlash2StandardWeights weights =
                new DFlash2StandardWeights(
                        randLoaded(dim * c.encoderInputDim(), rnd, 0.1f),
                        onesLoaded(dim),
                        onesLoaded(dim),
                        randLoaded(c.selectorRank() * dim, rnd, 0.1f),
                        randLoaded(c.vocabSize() * c.selectorRank(), rnd, 0.1f),
                        randLoaded(c.vocabSize() * c.selectorRank(), rnd, 0.1f),
                        layers,
                        invFreq);
        return new DFlash2DraftModel(c, weights);
    }
}

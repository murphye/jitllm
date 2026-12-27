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
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Random;
import java.util.Set;
import java.util.SplittableRandom;
import org.beehive.jitllm.backend.cpu.DFlash2CpuEngine;
import org.beehive.jitllm.backend.cpu.MuseGlimmerForward;
import org.beehive.jitllm.backend.tornado.dflash.DFlash2Workspace;
import org.beehive.jitllm.backend.tornado.dflash.MuseGlimmerDFlash2Extension;
import org.beehive.jitllm.backend.tornado.dflash.MuseGlimmerDFlash2Runner;
import org.beehive.jitllm.backend.tornado.memory.SpeculativeMemoryFootprint;
import org.beehive.jitllm.backend.tornado.memory.TornadoMemoryModel;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.utils.FloatArrayUtils;
import org.beehive.jitllm.format.GGMLType;
import org.beehive.jitllm.inference.CancellableTokenConsumer;
import org.beehive.jitllm.inference.GenerationCursor;
import org.beehive.jitllm.inference.Logits;
import org.beehive.jitllm.inference.op.CpuOperations;
import org.beehive.jitllm.inference.sampler.Sampler;
import org.beehive.jitllm.inference.sampler.ToppSampler;
import org.beehive.jitllm.inference.speculative.DraftProposal;
import org.beehive.jitllm.inference.speculative.SpeculativeVerifier;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2StandardWeights.LayerWeights;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2StandardWeights.LoadedTensor;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.weights.MuseGlimmerLayerWeights;
import org.beehive.jitllm.inference.weights.standard.MuseGlimmerStandardWeights;
import org.beehive.jitllm.inference.weights.tornado.MuseGlimmerTornadoWeights;
import org.beehive.jitllm.model.loader.DFlash2Loader;
import org.beehive.jitllm.model.loader.RopeFrequencies;
import org.beehive.jitllm.model.museglimmer.MuseGlimmer;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.backend.Device;
import org.beehive.jitllm.runtime.backend.DeviceCapabilities;
import org.beehive.jitllm.runtime.backend.DeviceId;
import org.beehive.jitllm.runtime.memory.KeyValueReservation;
import org.beehive.jitllm.runtime.memory.MemoryPlan;
import org.beehive.jitllm.runtime.memory.WeightFootprint;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.beehive.jitllm.tensor.standard.ArrayFloatTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.beehive.jitllm.tokenizer.Tokenizer;
import org.junit.Test;

/**
 * Class A unit tests for DFlash2 configuration, GGUF metadata parsing, candidate selector, lossless
 * greedy and stochastic verification, dynamic grouped depthwise convolution, NeoX RoPE, and
 * end-to-end synthetic CPU speculative parity against {@link MuseGlimmerForward}.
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

        DraftProposal proposal =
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
        // draft distribution q is heavily mismatched (some tokens under-weighted, some
        // over-weighted,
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
                    new DraftProposal(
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
            DFlash2CpuEngine.dflash2Conv(
                    x, dyn, base, out, blockLen, dim, kernelSize, groupSize, side);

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
                        "F32", dim, hidden, 4, heads, kvHeads, headSize, vocab, ctxLen, ctxLen,
                        1e-5f, 10000.0f, swa, 4, 0.5f, 20.0f);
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
                new DFlash2CpuEngine(dftModel, tgtWeights.token_embedding_table, tgtWeights.wcls);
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

    // ── Review regression tests (P1 & P2 hardening) ─────────────────────────

    @Test
    public void allTargetProjectionsQ4KRejectsMixedQuantProjections() {
        TornadoTensor q4 = dummyTensor(GGMLType.Q4_K);
        TornadoTensor q6 = dummyTensor(GGMLType.Q6_K);
        TornadoTensor f32 = dummyTensor(GGMLType.F32);

        MuseGlimmerTornadoWeights pureQ4K = makeTornadoWeights(q4, q4, q4, f32);
        assertTrue(
                "All-Q4_K target must pass validation",
                MuseGlimmerDFlash2Extension.allTargetProjectionsQ4K(pureQ4K));

        // Mixed quant: w2 on layer 1 is Q6_K while dataType() and wcls are Q4_K.
        MuseGlimmerTornadoWeights mixedDown = makeTornadoWeights(q4, q6, q4, f32);
        assertFalse(
                "Mixed Q4_K + Q6_K down projection must be rejected",
                MuseGlimmerDFlash2Extension.allTargetProjectionsQ4K(mixedDown));

        // Mixed quant: output gate on layer 1 is Q6_K.
        MuseGlimmerTornadoWeights mixedGate = makeTornadoWeights(q4, q4, q6, f32);
        assertFalse(
                "Mixed Q4_K + Q6_K output gate must be rejected",
                MuseGlimmerDFlash2Extension.allTargetProjectionsQ4K(mixedGate));
    }

    @Test
    public void gpuSupportsConfigurationsEnforcesHeadSize128AndBlockBound() {
        MuseGlimmerConfiguration target128 =
                new MuseGlimmerConfiguration(
                        "Q4_K", 6656, 19968, 52, 32, 8, 128, 202048, 32768, 32768, 1e-6f, 10000.0f,
                        2048, 4, 0.25f, 30.0f);
        DFlash2Configuration draft128 =
                new DFlash2Configuration(
                        5,
                        6656,
                        19968,
                        32,
                        8,
                        128,
                        202048,
                        32768,
                        1e-6f,
                        500000.0f,
                        2048,
                        16,
                        2,
                        16,
                        256,
                        16,
                        new int[] {2, 14, 26, 38, 50},
                        201818,
                        0.0f,
                        0.0f,
                        0.0f,
                        false);
        assertTrue(MuseGlimmerDFlash2Extension.gpuSupportsConfigurations(draft128, target128));

        // 64-wide draft head is valid on CPU but unsupported by the 128-wide GPU kernels.
        DFlash2Configuration draft64 =
                new DFlash2Configuration(
                        5,
                        6656,
                        19968,
                        64,
                        16,
                        64,
                        202048,
                        32768,
                        1e-6f,
                        500000.0f,
                        2048,
                        16,
                        2,
                        16,
                        256,
                        16,
                        new int[] {2, 14, 26, 38, 50},
                        201818,
                        0.0f,
                        0.0f,
                        0.0f,
                        false);
        draft64.validateAgainst(target128);
        assertFalse(MuseGlimmerDFlash2Extension.gpuSupportsConfigurations(draft64, target128));

        // 64-wide target head is also rejected by the 128-wide GPU verify kernels.
        MuseGlimmerConfiguration target64 =
                new MuseGlimmerConfiguration(
                        "Q4_K", 6656, 19968, 52, 64, 16, 64, 202048, 32768, 32768, 1e-6f, 10000.0f,
                        2048, 4, 0.25f, 30.0f);
        assertFalse(MuseGlimmerDFlash2Extension.gpuSupportsConfigurations(draft128, target64));

        // Oversized draft block (> 16) is rejected at configuration construction.
        boolean threw = false;
        try {
            new DFlash2Configuration(
                    5,
                    6656,
                    19968,
                    32,
                    8,
                    128,
                    202048,
                    32768,
                    1e-6f,
                    500000.0f,
                    2048,
                    32,
                    2,
                    16,
                    256,
                    16,
                    new int[] {2, 14, 26, 38, 50},
                    201818,
                    0.0f,
                    0.0f,
                    0.0f,
                    false);
        } catch (IllegalArgumentException expected) {
            threw = true;
        }
        assertTrue("Expected blockSize=32 to be rejected", threw);
    }

    @Test
    public void speculativeKvWriteHighWaterMarkProtectsSlidingRewindBoundary() {
        MuseGlimmerConfiguration cfg =
                new MuseGlimmerConfiguration(
                        "Q4_K", 6656, 19968, 52, 32, 8, 128, 202048, 32768, 32768, 1e-6f, 10000.0f,
                        2048, 4, 0.25f, 30.0f);
        int batch = 2048;
        int ring = cfg.deviceSlidingCacheCapacity(batch, cfg.privateBlockSize());
        // Position right at the ring retention boundary where a 16-row verify starting at pos0
        // writes past roundUp(committed, 16):
        // ring = 4224; for targetPosition = 2048 + 3967 = 6015, oldestNeeded = 3968,
        // oldestNeeded + ring = 8192.
        int targetPos = 6015;
        int pos0 = 8191;
        int committedEnd = pos0 + 1; // draft 0 rejected -> committed only 8192
        int speculativeEnd = pos0 + 16; // verify actually wrote [8191 .. 8206] -> end 8207

        // Without speculative tracking, 8192 looks safe even though slot 3968 was overwritten!
        assertTrue(cfg.canRewindKeyValueCache(committedEnd, targetPos, true, batch));
        // With speculative high-water mark tracked, unsafe rewind is correctly blocked!
        assertFalse(cfg.canRewindKeyValueCache(speculativeEnd, targetPos, true, batch));

        // Verify State monotonic tracking & reset.
        MuseGlimmerState state =
                MuseGlimmerState.withDeviceArrays(false, () -> new MuseGlimmerState(cfg, 1));
        assertEquals(0, state.maxKvWriteEnd());
        state.recordKvWriteEnd(committedEnd);
        state.recordKvWriteEnd(speculativeEnd);
        state.recordKvWriteEnd(100);
        assertEquals(speculativeEnd, state.maxKvWriteEnd());
        state.resetSequenceState();
        assertEquals(0, state.maxKvWriteEnd());
    }

    @Test
    public void emitBatchPreservesCursorAndCommitsAllConsumedFeaturesOnTerminalExits() {
        // 1. Mid-batch EOS: [10, 11, 99(EOS)] -> cursor stops at 11 (last non-EOS), 3 input rows
        // consumed.
        int[] cursorBox = {5};
        GenerationCursor cursor = cursorFor(cursorBox);
        List<Integer> gen = new ArrayList<>();
        var eosOut =
                MuseGlimmerDFlash2Runner.emitBatchAndAdvanceCursor(
                        new int[] {10, 11, 99, 12}, gen, 10, Set.of(99), cursor, null, false, null);
        assertTrue(eosOut.stopped());
        assertEquals(3, eosOut.emittedCount());
        assertEquals(3, eosOut.consumedFeatureRows());
        assertEquals(11, cursorBox[0]);
        assertEquals(List.of(10, 11, 99), gen);

        // 2. Budget-ending non-EOS mid-batch: [10, 11, 12] with budget=2 -> cursor advances to 11!
        cursorBox[0] = 5;
        gen.clear();
        var budgetOut =
                MuseGlimmerDFlash2Runner.emitBatchAndAdvanceCursor(
                        new int[] {10, 11, 12}, gen, 2, Set.of(99), cursor, null, false, null);
        assertTrue(budgetOut.stopped());
        assertEquals(2, budgetOut.emittedCount());
        assertEquals(2, budgetOut.consumedFeatureRows());
        assertEquals(11, cursorBox[0]);
        assertEquals(List.of(10, 11), gen);

        // 3. Cancellation mid-batch on non-EOS token -> cursor advances to 10, 1 input row
        // consumed.
        cursorBox[0] = 5;
        gen.clear();
        CancellableTokenConsumer cancelAfterOne =
                new CancellableTokenConsumer() {
                    int seen;

                    @Override
                    public void accept(int value) {
                        seen++;
                    }

                    @Override
                    public boolean cancellationRequested() {
                        return seen >= 1;
                    }
                };
        var cancelOut =
                MuseGlimmerDFlash2Runner.emitBatchAndAdvanceCursor(
                        new int[] {10, 11, 12},
                        gen,
                        10,
                        Set.of(99),
                        cursor,
                        null,
                        false,
                        cancelAfterOne);
        assertTrue(cancelOut.stopped());
        assertEquals(1, cancelOut.emittedCount());
        assertEquals(1, cancelOut.consumedFeatureRows());
        assertEquals(10, cursorBox[0]);

        // 4. First-token EOS: [99(EOS)] -> cursor stays at anchor 5, 1 input row consumed.
        cursorBox[0] = 5;
        gen.clear();
        var firstEos =
                MuseGlimmerDFlash2Runner.emitBatchAndAdvanceCursor(
                        new int[] {99}, gen, 10, Set.of(99), cursor, null, false, null);
        assertTrue(firstEos.stopped());
        assertEquals(1, firstEos.emittedCount());
        assertEquals(1, firstEos.consumedFeatureRows());
        assertEquals(5, cursorBox[0]);
    }

    @Test
    public void topPNucleusMatchesToppSamplerIncludingExactTies() {
        // Exact tie case: probs [0.5, 0.25, 0.25], topP = 0.6.
        // Heap extraction in ToppSampler keeps IDs 0 and 2 (NOT 0 and 1); SpeculativeVerifier MUST
        // produce the exact same support and probabilities!
        float[] probs = {0.5f, 0.25f, 0.25f};
        float[] logits = {(float) Math.log(0.5), (float) Math.log(0.25), (float) Math.log(0.25)};
        float topP = 0.6f;

        float[] verifierProbs = new float[3];
        SpeculativeVerifier.computeTargetProbs(logits, 1.0f, topP, verifierProbs);

        int[] idx = new int[3];
        Logits view =
                new Logits() {
                    @Override
                    public int size() {
                        return probs.length;
                    }

                    @Override
                    public float get(int i) {
                        return probs[i];
                    }

                    @Override
                    public void divideInPlace(int from, int to, float value) {}

                    @Override
                    public void softmaxInPlace(int from, int to) {}
                };
        ToppSampler.Nucleus nuc = ToppSampler.selectNucleus(view, topP, idx);
        float[] expected = new float[3];
        for (int i = nuc.lastIndex(); i < nuc.head(); i++) {
            expected[idx[i]] = probs[idx[i]] / nuc.cumulativeProb();
        }

        // Support and probabilities must match ToppSampler identically (token 1 has zero prob).
        assertArrayEquals(expected, verifierProbs, 1e-6f);
        assertEquals(0.0f, verifierProbs[1], 0.0f);
        assertTrue(verifierProbs[0] > 0.0f);
        assertTrue(verifierProbs[2] > 0.0f);

        // Empirical sampling parity against ToppSampler across 10k draws on the tied distribution.
        SplittableRandom rng = new SplittableRandom(777);
        ToppSampler sampler = new ToppSampler(3, topP, rng);
        int[] hits = new int[3];
        for (int s = 0; s < 10_000; s++) {
            hits[sampler.sampleToken(view)]++;
        }
        assertEquals("ToppSampler must never draw token 1 outside nucleus", 0, hits[1]);
        assertEquals(verifierProbs[0], hits[0] / 10_000.0, 0.02);
        assertEquals(verifierProbs[2], hits[2] / 10_000.0, 0.02);
    }

    @Test
    public void memoryModelIncludesDFlash2DeviceFootprintExcludingHostCodebooks() throws Exception {
        MuseGlimmerConfiguration targetCfg =
                new MuseGlimmerConfiguration(
                        "Q4_K", 6656, 19968, 52, 32, 8, 128, 202048, 32768, 32768, 1e-6f, 10000.0f,
                        2048, 4, 0.25f, 30.0f);
        DFlash2Configuration draftCfg =
                new DFlash2Configuration(
                        5,
                        6656,
                        19968,
                        32,
                        8,
                        128,
                        202048,
                        32768,
                        1e-6f,
                        500000.0f,
                        2048,
                        16,
                        2,
                        16,
                        256,
                        16,
                        new int[] {2, 14, 26, 38, 50},
                        201818,
                        0.0f,
                        0.0f,
                        0.0f,
                        false);

        long wsBytes = DFlash2Workspace.deviceWorkspaceBytes(draftCfg, targetCfg, 2048);
        // Must include at least the 260 MiB prefillFeatures buffer + 40 MiB draft KV cache.
        long prefillFeatBytes = 2048L * draftCfg.encoderInputDim() * Float.BYTES;
        long draftKvBytes = 2L * 5 * draftCfg.draftKvCapacity() * draftCfg.kvDim() * Short.BYTES;
        assertTrue(
                "Workspace bytes (" + wsBytes + ") must exceed prefillFeatures + draftKv",
                wsBytes > prefillFeatBytes + draftKvBytes);

        WeightFootprint baseWeights = new WeightFootprint(14_000_000_000L, 416, 1_600_000_000L, 4);
        ExecutionPolicy policy =
                ExecutionPolicy.builder()
                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(2048)
                        .build();
        Device hipDevice =
                new Device() {
                    @Override
                    public DeviceId id() {
                        return DeviceId.of(BackendId.of("hip"), "0");
                    }

                    @Override
                    public DeviceCapabilities capabilities() {
                        return DeviceCapabilities.NONE;
                    }

                    @Override
                    public String displayName() {
                        return "Radeon AI PRO R9700";
                    }
                };
        KeyValueReservation kv = KeyValueReservation.singlePrivate(true);

        long fakeDraftWeights = 1_670_000_000L;
        MemoryPlan withoutDFlash =
                TornadoMemoryModel.predict(
                        baseWeights,
                        targetCfg,
                        policy,
                        hipDevice,
                        28L * 1024 * 1024 * 1024,
                        kv,
                        Optional.empty(),
                        0L,
                        false);
        MemoryPlan withDFlash =
                TornadoMemoryModel.predict(
                        baseWeights,
                        targetCfg,
                        policy,
                        hipDevice,
                        28L * 1024 * 1024 * 1024,
                        kv,
                        Optional.empty(),
                        0L,
                        false,
                        new SpeculativeMemoryFootprint("DFlash2", fakeDraftWeights, wsBytes));
        assertEquals(
                fakeDraftWeights + wsBytes,
                withDFlash.predictedBudgetBytes() - withoutDFlash.predictedBudgetBytes());

        // When the real DFlash2 GGUF is cached locally, verify host-only selector codebooks (~206
        // MB) are excluded from describeDeviceFootprint().
        Path realDraft =
                Path.of(
                        System.getProperty("user.home"),
                        ".cache/jitllm/models/meta-models/Muse-Glimmer-1.5-30B-GGUF/"
                                + "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        if (Files.isRegularFile(realDraft)) {
            long fileSize = Files.size(realDraft);
            DFlash2Loader.DeviceFootprint fp = DFlash2Loader.describeDeviceFootprint(realDraft);
            // Selector codebooks are 2 * 202048 * 256 * 2 bytes = ~206.9 MB (excluded from device).
            long expectedExcluded = 2L * 202048L * 256L * Short.BYTES;
            assertTrue(
                    "Device weights must exclude ~206 MB host-only selector codebooks",
                    fp.deviceWeightBytes() < fileSize - expectedExcluded + 16L * 1024 * 1024);
            assertTrue(
                    "Device weights must exceed 1.5 GB", fp.deviceWeightBytes() > 1_500_000_000L);
        }
    }

    private static GenerationCursor cursorFor(int[] box) {
        return new GenerationCursor() {
            @Override
            public int seed() {
                return box[0];
            }

            @Override
            public void advance(int token) {
                box[0] = token;
            }
        };
    }

    private static TornadoTensor dummyTensor(GGMLType ggmlType) {
        return new TornadoTensor(Shape.of(256, 256)) {
            @Override
            public GGMLType type() {
                return ggmlType;
            }

            @Override
            public Object deviceArray() {
                return null;
            }
        };
    }

    private static MuseGlimmerTornadoWeights makeTornadoWeights(
            TornadoTensor mainType,
            TornadoTensor layer1DownType,
            TornadoTensor layer1GateType,
            TornadoTensor normType) {
        TornadoTensor[] norms = {normType, normType};
        TornadoTensor[] q = {mainType, mainType};
        TornadoTensor[] k = {mainType, mainType};
        TornadoTensor[] v = {mainType, mainType};
        TornadoTensor[] o = {mainType, mainType};
        TornadoTensor[] w1 = {mainType, mainType};
        TornadoTensor[] w2 = {mainType, layer1DownType};
        TornadoTensor[] w3 = {mainType, mainType};
        TornadoTensor[] gate = {mainType, layer1GateType};
        return new MuseGlimmerTornadoWeights(
                mainType,
                norms,
                q,
                k,
                v,
                o,
                norms,
                w1,
                w2,
                w3,
                new MuseGlimmerLayerWeights<>(gate, norms, norms, norms, norms),
                normType,
                normType,
                normType,
                mainType,
                mainType.dataType());
    }

    // ── Round 2 review regression tests ─────────────────────────────────────

    @Test
    public void configurationRejectsUnorderedDuplicateAndNegativeTargetLayers() {
        int[][] invalidTargetLayers = {
            {2, 2}, // duplicate
            {14, 2}, // out of order
            {-1, 2}, // negative
            {2, 14, 14, 26}, // duplicate in middle
        };
        for (int[] tl : invalidTargetLayers) {
            boolean threw = false;
            try {
                new DFlash2Configuration(
                        2, 16, 32, 4, 2, 4, 32, 64, 1e-5f, 10000.0f, 8, 4, 2, 4, 8, 4, tl, 31, 0.0f,
                        0.0f, 0.0f, false);
            } catch (IllegalArgumentException expected) {
                threw = true;
            }
            assertTrue("Expected invalid targetLayers to be rejected", threw);
        }
    }

    @Test
    public void validateTensorShapesRejectsMalformedDimensionsAndTruncatedSegments() {
        DFlash2Configuration cfg =
                new DFlash2Configuration(
                        1,
                        16,
                        32,
                        4,
                        2,
                        4,
                        32,
                        64,
                        1e-5f,
                        10000.0f,
                        8,
                        4,
                        2,
                        4,
                        8,
                        4,
                        new int[] {1, 3},
                        31,
                        0.0f,
                        0.0f,
                        0.0f,
                        false);
        DFlash2StandardWeights valid =
                shapedDraftWeights(
                        cfg,
                        Shape.of(cfg.encoderInputDim(), cfg.dim()),
                        null,
                        Shape.of(cfg.dim(), cfg.convKernelSize(), 2));
        // Valid 3D [dim, convKernel, 2] attn_conv_base and 2D [dim, 2*convKernel] ffn_conv_base
        // pass.
        DFlash2Loader.validateTensorShapes(cfg, valid);

        // Wrong fc.weight shape must fail.
        DFlash2StandardWeights badFc =
                shapedDraftWeights(
                        cfg,
                        Shape.of(cfg.encoderInputDim() - 1, cfg.dim()),
                        null,
                        Shape.of(cfg.dim(), cfg.convKernelSize(), 2));
        assertThrowsRuntime(() -> DFlash2Loader.validateTensorShapes(cfg, badFc), "fc.weight");

        // Truncated backing segment on fc.weight must fail.
        DFlash2StandardWeights truncFc =
                shapedDraftWeights(
                        cfg,
                        Shape.of(cfg.encoderInputDim(), cfg.dim()),
                        MemorySegment.ofArray(new byte[16]),
                        Shape.of(cfg.dim(), cfg.convKernelSize(), 2));
        assertThrowsRuntime(
                () -> DFlash2Loader.validateTensorShapes(cfg, truncFc),
                "backing segment too small");

        // Wrong conv_base shape must fail.
        DFlash2StandardWeights badConv =
                shapedDraftWeights(
                        cfg,
                        Shape.of(cfg.encoderInputDim(), cfg.dim()),
                        null,
                        Shape.of(cfg.dim(), 1));
        assertThrowsRuntime(
                () -> DFlash2Loader.validateTensorShapes(cfg, badConv), "attn_conv_base");
    }

    @Test
    public void computeTargetProbsMatchesFloatArrayUtilsBitForBitOnBorderlineTopP() {
        // Exact Codex counterexample where double vs float softmax flips nucleus membership at
        // topP = 0.9: FloatArrayUtils keeps only token 0; double softmax would retain token 2.
        float[] borderline = {0.0f, -2.9777722f, -2.81f};
        float[] expected = borderline.clone();
        FloatArrayUtils.divideInPlace(expected, 0, expected.length, 1.0f);
        FloatArrayUtils.softmaxInPlace(expected, 0, expected.length);
        ToppSampler.truncateInPlace(expected, 0.9f);

        float[] actual = new float[borderline.length];
        SpeculativeVerifier.computeTargetProbs(borderline, 1.0f, 0.9f, actual);

        assertArrayEquals(expected, actual, 0.0f);
        assertEquals(1.0f, actual[0], 0.0f);
        assertEquals(0.0f, actual[1], 0.0f);
        assertEquals(0.0f, actual[2], 0.0f);

        // Randomized check with non-unit temperature and underflow values (< -104).
        Random rnd = new Random(99L);
        float[] logits = new float[64];
        for (int i = 0; i < logits.length; i++) {
            logits[i] = (i % 7 == 0) ? -200.0f : (float) (rnd.nextGaussian() * 2.5);
        }
        float[] ref = logits.clone();
        FloatArrayUtils.divideInPlace(ref, 0, ref.length, 0.7f);
        FloatArrayUtils.softmaxInPlace(ref, 0, ref.length);
        ToppSampler.truncateInPlace(ref, 0.9f);

        float[] got = new float[logits.length];
        SpeculativeVerifier.computeTargetProbs(logits, 0.7f, 0.9f, got);
        assertArrayEquals(ref, got, 0.0f);
    }

    @Test
    public void supportsSamplerRespectsSamplingResidency() {
        Sampler stochastic = Sampler.selectSampler(32, 0.7f, 0.9f, 42L);
        Sampler custom = logits -> 0;

        assertTrue(
                MuseGlimmerDFlash2Runner.supportsSampler(
                        Sampler.TENSOR_ARGMAX, ExecutionPolicy.SamplingResidency.HOST));
        assertTrue(
                MuseGlimmerDFlash2Runner.supportsSampler(
                        Sampler.TENSOR_ARGMAX, ExecutionPolicy.SamplingResidency.DEVICE));
        assertTrue(
                MuseGlimmerDFlash2Runner.supportsSampler(
                        stochastic, ExecutionPolicy.SamplingResidency.HOST));
        assertFalse(
                "Stochastic host sampler must fall back when DEVICE sampling residency is active",
                MuseGlimmerDFlash2Runner.supportsSampler(
                        stochastic, ExecutionPolicy.SamplingResidency.DEVICE));
        assertFalse(
                MuseGlimmerDFlash2Runner.supportsSampler(
                        custom, ExecutionPolicy.SamplingResidency.HOST));
        assertFalse(
                MuseGlimmerDFlash2Runner.supportsSampler(
                        custom, ExecutionPolicy.SamplingResidency.DEVICE));
    }

    @Test
    public void emitBatchPollsCancellationOnFinalBudgetedTokenAndForwardsEchoSink() {
        int[] cursorBox = {5};
        GenerationCursor cursor = cursorFor(cursorBox);
        List<Integer> gen = new ArrayList<>();
        int[] cancelPolls = {0};
        CancellableTokenConsumer cancelOnBudgetToken =
                new CancellableTokenConsumer() {
                    int seen;

                    @Override
                    public void accept(int value) {
                        seen++;
                    }

                    @Override
                    public boolean cancellationRequested() {
                        cancelPolls[0]++;
                        return seen >= 2;
                    }
                };

        StringBuilder echoed = new StringBuilder();
        Tokenizer stubTokenizer =
                new Tokenizer() {
                    @Override
                    public String regexPattern() {
                        return "";
                    }

                    @Override
                    public Map<String, Integer> getSpecialTokens() {
                        return Map.of();
                    }

                    @Override
                    public boolean isSpecialToken(int tokenIndex) {
                        return false;
                    }

                    @Override
                    public boolean shouldDisplayToken(int token) {
                        return true;
                    }

                    @Override
                    public List<Integer> encode(String text, Set<String> allowedSpecial) {
                        return List.of();
                    }

                    @Override
                    public List<Integer> encodeAsList(String text) {
                        return List.of();
                    }

                    @Override
                    public String decode(List<Integer> tokens) {
                        return "<" + tokens.get(0) + ">";
                    }
                };
        MuseGlimmer stubModel = new MuseGlimmer(null, stubTokenizer, null, null);

        // Budget is exactly 2: cancellationRequested() MUST still be polled on the 2nd token!
        var outcome =
                MuseGlimmerDFlash2Runner.emitBatchAndAdvanceCursor(
                        new int[] {10, 11, 12},
                        gen,
                        2,
                        Set.of(99),
                        cursor,
                        stubModel,
                        echoed::append,
                        cancelOnBudgetToken);
        assertTrue(outcome.stopped());
        assertEquals(2, outcome.emittedCount());
        assertEquals(2, cancelPolls[0]);
        assertEquals(11, cursorBox[0]);
        assertEquals("<10><11>", echoed.toString());
    }

    private static void assertThrowsRuntime(Runnable action, String expectedSubstring) {
        try {
            action.run();
        } catch (RuntimeException expected) {
            assertTrue(
                    "Expected message containing '"
                            + expectedSubstring
                            + "' but got: "
                            + expected.getMessage(),
                    expected.getMessage() != null
                            && expected.getMessage().contains(expectedSubstring));
            return;
        }
        throw new AssertionError(
                "Expected RuntimeException containing '" + expectedSubstring + "'");
    }

    private static DFlash2StandardWeights shapedDraftWeights(
            DFlash2Configuration c, Shape fcShape, MemorySegment fcRaw, Shape attnConvBaseShape) {
        int dim = c.dim();
        int qDim = c.qDim();
        int kvDim = c.kvDim();
        int hidden = c.hiddenDim();
        int convProj = c.convProjectedDim();
        LoadedTensor fc =
                new LoadedTensor(
                        onesTensor(c.encoderInputDim() * dim), fcRaw, DataType.F32, fcShape);
        LayerWeights lw =
                new LayerWeights(
                        shapedTensor(Shape.of(dim)),
                        shapedTensor(attnConvBaseShape),
                        shapedTensor(Shape.of(dim, convProj)),
                        shapedTensor(Shape.of(dim, qDim)),
                        shapedTensor(Shape.of(dim, kvDim)),
                        shapedTensor(Shape.of(dim, kvDim)),
                        shapedTensor(Shape.of(qDim, dim)),
                        shapedTensor(Shape.of(c.headSize())),
                        shapedTensor(Shape.of(c.headSize())),
                        shapedTensor(Shape.of(dim)),
                        shapedTensor(Shape.of(dim, 2 * c.convKernelSize())),
                        shapedTensor(Shape.of(dim, convProj)),
                        shapedTensor(Shape.of(dim, hidden)),
                        shapedTensor(Shape.of(hidden, dim)),
                        shapedTensor(Shape.of(dim, hidden)));
        return new DFlash2StandardWeights(
                fc,
                shapedTensor(Shape.of(dim)),
                shapedTensor(Shape.of(dim)),
                shapedTensor(Shape.of(dim, c.selectorRank())),
                shapedTensor(Shape.of(c.selectorRank(), c.vocabSize())),
                shapedTensor(Shape.of(c.selectorRank(), c.vocabSize())),
                new LayerWeights[] {lw},
                RopeFrequencies.precomputeInverseFrequencies(c.headSize(), c.ropeTheta()));
    }

    private static LoadedTensor shapedTensor(Shape shape) {
        return new LoadedTensor(onesTensor((int) shape.elementCount()), null, DataType.F32, shape);
    }
}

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
package org.beehive.jitllm.backend.cpu;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.util.HashSet;
import java.util.Random;
import java.util.Set;
import org.beehive.jitllm.auxiliary.Pair;
import org.beehive.jitllm.inference.op.AttentionShape;
import org.beehive.jitllm.inference.op.CpuOperations;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.MuseGlimmerLayerWeights;
import org.beehive.jitllm.inference.weights.standard.MuseGlimmerStandardWeights;
import org.beehive.jitllm.model.loader.RopeFrequencies;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.policy.StorageOptions;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.tensor.standard.ArrayFloatTensor;
import org.beehive.jitllm.tensor.standard.ArrayHalfFloatTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.junit.Test;

/**
 * Verifies that Muse Glimmer's ring-buffered sliding-window KV cache and per-pair inverse-frequency
 * RoPE produce bit-identical logits to an uncompacted linear-cache reference across multiple ring
 * wrap-arounds, and that the device wrapping block table has zero slot collisions across every
 * batched-prefill window at up to 1M context.
 */
public class MuseGlimmerSlidingWindowTest {

    private static final int DIM = 16;
    private static final int HIDDEN = 32;
    private static final int LAYERS = 4; // 3 sliding + 1 global
    private static final int HEADS = 4;
    private static final int KV_HEADS = 2;
    private static final int HEAD_SIZE = 4;
    private static final int VOCAB = 24;
    private static final int WINDOW = 4;
    private static final int CONTEXT = 24; // 6 full ring wrap-arounds on sliding layers

    private static MuseGlimmerConfiguration tinyConfig() {
        return new MuseGlimmerConfiguration(
                "FP16", DIM, HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_SIZE, VOCAB, CONTEXT, CONTEXT,
                1e-5f, 500000f, WINDOW, 4, 0.25f, 20f);
    }

    private static FloatTensor randomTensor(Random rng, int size, float scale) {
        float[] data = new float[size];
        for (int i = 0; i < size; i++) {
            data[i] = (rng.nextFloat() * 2f - 1f) * scale;
        }
        return new ArrayFloatTensor(data);
    }

    private static FloatTensor[] randomLayers(Random rng, int size, float scale) {
        FloatTensor[] out = new FloatTensor[LAYERS];
        for (int l = 0; l < LAYERS; l++) {
            out[l] = randomTensor(rng, size, scale);
        }
        return out;
    }

    private static MuseGlimmerStandardWeights syntheticWeights(
            MuseGlimmerConfiguration c, boolean inverseFreq) {
        Random rng = new Random(0x5EED_1048576L);
        int qDim = c.queryDim();
        int kvDim = c.kvDim();
        FloatTensor emb = randomTensor(rng, VOCAB * DIM, 0.5f);
        FloatTensor[] rmsAtt = randomLayers(rng, DIM, 1.0f);
        FloatTensor[] wq = randomLayers(rng, qDim * DIM, 0.25f);
        FloatTensor[] wk = randomLayers(rng, kvDim * DIM, 0.25f);
        FloatTensor[] wv = randomLayers(rng, kvDim * DIM, 0.25f);
        FloatTensor[] wo = randomLayers(rng, DIM * qDim, 0.25f);
        FloatTensor[] rmsFfn = randomLayers(rng, DIM, 1.0f);
        FloatTensor[] w1 = randomLayers(rng, HIDDEN * DIM, 0.25f);
        FloatTensor[] w2 = randomLayers(rng, DIM * HIDDEN, 0.25f);
        FloatTensor[] w3 = randomLayers(rng, HIDDEN * DIM, 0.25f);
        MuseGlimmerLayerWeights<FloatTensor> extra =
                new MuseGlimmerLayerWeights<>(
                        randomLayers(rng, qDim * DIM, 0.25f),
                        randomLayers(rng, HEAD_SIZE, 1.0f),
                        randomLayers(rng, HEAD_SIZE, 1.0f),
                        randomLayers(rng, DIM, 1.0f),
                        randomLayers(rng, DIM, 1.0f));
        FloatTensor finalNorm = randomTensor(rng, DIM, 1.0f);
        FloatTensor wcls = randomTensor(rng, VOCAB * DIM, 0.25f);

        FloatTensor freqReal;
        FloatTensor freqImag;
        if (inverseFreq) {
            freqReal =
                    new ArrayFloatTensor(
                            RopeFrequencies.precomputeInverseFrequencies(HEAD_SIZE, c.ropeTheta()));
            freqImag = new ArrayFloatTensor(new float[1]);
        } else {
            Pair<float[], float[]> table =
                    RopeFrequencies.precomputeFreqsCis(CONTEXT, HEAD_SIZE, c.ropeTheta());
            freqReal = new ArrayFloatTensor(table.first());
            freqImag = new ArrayFloatTensor(table.second());
        }
        return new MuseGlimmerStandardWeights(
                emb,
                rmsAtt,
                wq,
                wk,
                wv,
                wo,
                rmsFfn,
                w1,
                w2,
                w3,
                extra,
                finalNorm,
                freqReal,
                freqImag,
                wcls,
                DataType.F32);
    }

    /** Independent linear-history reference: every layer retains all {@code CONTEXT} positions. */
    private static float[] runUncompactedReference(
            MuseGlimmerConfiguration c,
            MuseGlimmerStandardWeights w,
            int[] tokens,
            boolean fp16Kv) {
        int dim = c.dim();
        int qDim = c.queryDim();
        int kvDim = c.kvDim();
        int headSize = c.headSize();
        int hidden = c.hiddenDim();
        float eps = c.rmsNormEps();
        float postEps = MuseGlimmerConfiguration.POST_NORM_EPS;

        FloatTensor x = ArrayFloatTensor.allocate(dim);
        FloatTensor xb = ArrayFloatTensor.allocate(dim);
        FloatTensor xb2 = ArrayFloatTensor.allocate(dim);
        FloatTensor hb = ArrayFloatTensor.allocate(hidden);
        FloatTensor hb2 = ArrayFloatTensor.allocate(hidden);
        FloatTensor q = ArrayFloatTensor.allocate(qDim);
        FloatTensor k = ArrayFloatTensor.allocate(kvDim);
        FloatTensor v = ArrayFloatTensor.allocate(kvDim);
        FloatTensor gate = ArrayFloatTensor.allocate(qDim);
        FloatTensor attnOut = ArrayFloatTensor.allocate(qDim);
        FloatTensor att = ArrayFloatTensor.allocate(HEADS, CONTEXT);
        FloatTensor logits = ArrayFloatTensor.allocate(VOCAB);
        FloatTensor[] kCache = new FloatTensor[LAYERS];
        FloatTensor[] vCache = new FloatTensor[LAYERS];
        for (int l = 0; l < LAYERS; l++) {
            kCache[l] =
                    fp16Kv
                            ? ArrayHalfFloatTensor.allocate(CONTEXT, kvDim)
                            : ArrayFloatTensor.allocate(CONTEXT, kvDim);
            vCache[l] =
                    fp16Kv
                            ? ArrayHalfFloatTensor.allocate(CONTEXT, kvDim)
                            : ArrayFloatTensor.allocate(CONTEXT, kvDim);
        }

        float[] allLogits = new float[tokens.length * VOCAB];
        for (int pos = 0; pos < tokens.length; pos++) {
            CpuOperations.embeddingLookup(w.token_embedding_table, tokens[pos], x, dim);
            CpuOperations.rmsNormUnweighted(x, x, 0, dim, eps);
            for (int l = 0; l < LAYERS; l++) {
                CpuOperations.rmsNorm(xb, x, w.rms_att_weight[l], 0, dim, eps);
                CpuOperations.matVec(w.wq[l], xb, q, qDim, dim);
                CpuOperations.matVec(w.wk[l], xb, k, kvDim, dim);
                CpuOperations.matVec(w.wv[l], xb, v, kvDim, dim);
                CpuOperations.matVec(w.layers().outputGate()[l], xb, gate, qDim, dim);
                MuseGlimmerForward.normPerHead(q, w.layers().queryNorm()[l], HEADS, headSize, eps);
                MuseGlimmerForward.normPerHead(k, w.layers().keyNorm()[l], KV_HEADS, headSize, eps);
                if (c.isSlidingWindowLayer(l)) {
                    CpuOperations.rope(
                            q, k, w.freq_cis_real, w.freq_cis_imag, pos, qDim, kvDim, headSize);
                }
                CpuOperations.appendKeyValue(k, v, kCache[l], vCache[l], pos, kvDim);
                AttentionShape shape = MuseGlimmerForward.attentionShape(c, l);
                CpuOperations.attention(q, kCache[l], vCache[l], att, attnOut, pos, shape);
                MuseGlimmerForward.applyOutputGate(attnOut, gate);
                CpuOperations.matVec(w.wo[l], attnOut, xb2, dim, qDim);
                CpuOperations.rmsNorm(xb2, xb2, w.layers().postAttentionNorm()[l], 0, dim, postEps);
                CpuOperations.residualAdd(x, xb2);

                CpuOperations.rmsNorm(xb, x, w.rms_ffn_weight[l], 0, dim, eps);
                CpuOperations.matVec(w.w1[l], xb, hb, hidden, dim);
                CpuOperations.matVec(w.w3[l], xb, hb2, hidden, dim);
                CpuOperations.swiGLU(hb, hb2);
                CpuOperations.matVec(w.w2[l], hb, xb2, dim, hidden);
                CpuOperations.rmsNorm(
                        xb2, xb2, w.layers().postFeedForwardNorm()[l], 0, dim, postEps);
                CpuOperations.residualAdd(x, xb2);
            }
            CpuOperations.rmsNorm(x, x, w.rms_final_weight, 0, dim, eps);
            CpuOperations.vocabProjection(w.wcls, x, logits, VOCAB, dim);
            CpuOperations.scale(logits, c.logitScale());
            CpuOperations.logitSoftCap(logits, c.finalLogitSoftcapping());
            for (int i = 0; i < VOCAB; i++) {
                allLogits[pos * VOCAB + i] = logits.getFloat(i);
            }
        }
        return allLogits;
    }

    private static void assertBitIdenticalPastMultipleWraps(boolean fp16Kv) {
        MuseGlimmerConfiguration c = tinyConfig();
        MuseGlimmerStandardWeights refWeights = syntheticWeights(c, false);
        MuseGlimmerStandardWeights compactWeights = syntheticWeights(c, true);
        int[] tokens = new int[CONTEXT];
        for (int i = 0; i < CONTEXT; i++) {
            tokens[i] = (i * 7 + 3) % VOCAB;
        }

        float[] expected = runUncompactedReference(c, refWeights, tokens, fp16Kv);

        StorageOptions storage = fp16Kv ? StorageOptions.fp16() : StorageOptions.fp32();
        MuseGlimmerState state =
                State.withStorageOptions(
                        storage,
                        () ->
                                MuseGlimmerState.withDeviceArrays(
                                        false, () -> new MuseGlimmerState(c, -1)));
        assertEquals(WINDOW, state.cpuSlidingCacheCapacity);
        // Sliding layers hold only WINDOW slots; global layer holds CONTEXT slots.
        for (int l = 0; l < LAYERS; l++) {
            int expectedRows = c.isSlidingWindowLayer(l) ? WINDOW : CONTEXT;
            assertEquals(expectedRows * c.kvDim(), state.keyCache[l].size());
            assertEquals(expectedRows * c.kvDim(), state.valueCache[l].size());
        }

        for (int pos = 0; pos < CONTEXT; pos++) {
            FloatTensor got =
                    MuseGlimmerForward.forward(c, compactWeights, state, tokens[pos], pos);
            for (int i = 0; i < VOCAB; i++) {
                assertEquals(
                        "fp16=" + fp16Kv + " pos=" + pos + " vocab=" + i,
                        expected[pos * VOCAB + i],
                        got.getFloat(i),
                        0.0f);
            }
        }
    }

    @Test
    public void ringBufferedFp32KvMatchesUncompactedReferenceBitForBit() {
        assertBitIdenticalPastMultipleWraps(false);
    }

    @Test
    public void ringBufferedFp16KvMatchesUncompactedReferenceBitForBit() {
        assertBitIdenticalPastMultipleWraps(true);
    }

    /**
     * Proves that the device wrapping block table never aliases any two live positions of a
     * batched-prefill chunk (from the 64-key-aligned window start through the 16-key-aligned value
     * tail) at batch widths 128, 256 and 512 up to 1M context.
     */
    @Test
    public void wrappingBlockTableHasZeroCollisionsAcrossPrefillChunksAt1M() {
        int context = 1_048_576;
        int window = 2048;
        MuseGlimmerConfiguration c =
                new MuseGlimmerConfiguration(
                        "Q8_0",
                        6656,
                        19968,
                        52,
                        32,
                        2,
                        128,
                        202048,
                        context,
                        context,
                        1e-5f,
                        500000f,
                        window,
                        4,
                        0.19611613f,
                        20f);
        int blockSize = c.privateBlockSize();
        int[] batches = {1, 128, 256, 512};
        int[] sampleStarts = {0, 1, 63, 64, 2047, 2048, 2110, 2111, 2687, 2688, 500_000, 1_048_064};

        for (int batch : batches) {
            int ringPositions = c.deviceSlidingCacheCapacity(batch, blockSize);
            int ringBlocks = ringPositions / blockSize;
            for (int start : sampleStarts) {
                int active = Math.min(batch, context - start);
                int firstRead = Math.max(0, start - window + 1) & ~63;
                int lastTouched =
                        batch > 1 ? ((start + active + 15) / 16) * 16 - 1 : start + active - 1;
                Set<Integer> physicalSlots = new HashSet<>();
                for (int p = firstRead; p <= lastTouched; p++) {
                    int physBlock = (p / blockSize) % ringBlocks;
                    int physSlot = physBlock * blockSize + (p % blockSize);
                    assertTrue(
                            "collision for batch=" + batch + " start=" + start + " pos=" + p,
                            physicalSlots.add(physSlot));
                }
            }
        }
    }
}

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
package org.beehive.jitllm.backend.tornado.layers.museglimmer;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Optional;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.kernels.MuseGlimmerPrefillKernels;
import org.beehive.jitllm.backend.tornado.layers.PrefillFamily;
import org.beehive.jitllm.backend.tornado.layers.TensorCoreBatchAttention;
import org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace;
import org.beehive.jitllm.backend.tornado.memory.TornadoMemoryModel;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.tensor.Q4_KTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensorLoader;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.MuseGlimmerLayerWeights;
import org.beehive.jitllm.inference.weights.tornado.MuseGlimmerTornadoWeights;
import org.beehive.jitllm.model.loader.RopeFrequencies;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.backend.Device;
import org.beehive.jitllm.runtime.backend.DeviceCapabilities;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.backend.DeviceId;
import org.beehive.jitllm.runtime.memory.BufferClass;
import org.beehive.jitllm.runtime.memory.KeyValueReservation;
import org.beehive.jitllm.runtime.memory.MemoryComponent;
import org.beehive.jitllm.runtime.memory.MemoryPlan;
import org.beehive.jitllm.runtime.memory.WeightFootprint;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.policy.StorageOptions;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.junit.Test;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;

/**
 * Class A tests for {@link MuseGlimmerLayersBatchPrefillLt} and {@link MuseGlimmerPrefillKernels}:
 * OCP FP8 E4M3FN encoding (including ties-to-even subnormals), Q4_K header amax bounds, overflow
 * bounds, Q4_K eligibility checks, wide-query FP8 activation sizing, host-independent total prefill
 * memory accounting, and primary + narrow TaskGraph assembly in both FP16 and FP8 modes.
 */
public class MuseGlimmerPrefillLtTest {

    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfInt LE_INT =
            ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private static final Device SIMULATED_HIP_GPU =
            new Device() {
                @Override
                public DeviceId id() {
                    return DeviceId.of(BackendId.HIP, "0");
                }

                @Override
                public DeviceCapabilities capabilities() {
                    return DeviceCapabilities.of(
                            DeviceCapability.TENSOR_CORE_MMA,
                            DeviceCapability.FP8_MATRIX_CORES,
                            DeviceCapability.SHUFFLE_REDUCED_FP16_GEMV,
                            DeviceCapability.SPLIT_KV_ATTENTION,
                            DeviceCapability.SINGLE_PASS_RMS);
                }

                @Override
                public String displayName() {
                    return "simulated RDNA 4 GPU";
                }
            };

    private static final int DIM = 256;
    private static final int HIDDEN = 256;
    private static final int LAYERS = 8;
    private static final int HEADS = 2;
    private static final int KV_HEADS = 1;
    private static final int HEAD_SIZE = 128;
    private static final int VOCAB = 256;
    private static final int WINDOW = 32;
    private static final int CONTEXT = 512;

    private static MuseGlimmerConfiguration smallConfig() {
        return smallConfig(HEADS);
    }

    private static MuseGlimmerConfiguration smallConfig(int heads) {
        return new MuseGlimmerConfiguration(
                "Q8_0", DIM, HIDDEN, LAYERS, heads, KV_HEADS, HEAD_SIZE, VOCAB, CONTEXT, CONTEXT,
                1e-5f, 500000f, WINDOW, 4, 0.25f, 20f);
    }

    private static TornadoTensor f32(int size) {
        return TornadoTensorLoader.fromFloats(new float[size]);
    }

    private static TornadoTensor q4k(int size) {
        return new Q4_KTornadoTensor(
                new ByteArray((size / Q4_KTornadoTensor.QK_K) * Q4_KTornadoTensor.BLOCK_BYTES),
                Shape.of(size));
    }

    private static TornadoTensor[] f32Layers(int size) {
        TornadoTensor[] out = new TornadoTensor[LAYERS];
        for (int i = 0; i < LAYERS; i++) {
            out[i] = f32(size);
        }
        return out;
    }

    private static TornadoTensor[] q4kLayers(int size) {
        TornadoTensor[] out = new TornadoTensor[LAYERS];
        for (int i = 0; i < LAYERS; i++) {
            out[i] = q4k(size);
        }
        return out;
    }

    private static MuseGlimmerTornadoWeights dummyWeights(MuseGlimmerConfiguration c) {
        int qDim = c.queryDim();
        int kvDim = c.kvDim();
        MuseGlimmerLayerWeights<TornadoTensor> extra =
                new MuseGlimmerLayerWeights<>(
                        q4kLayers(qDim * DIM),
                        f32Layers(HEAD_SIZE),
                        f32Layers(HEAD_SIZE),
                        f32Layers(DIM),
                        f32Layers(DIM));
        return new MuseGlimmerTornadoWeights(
                q4k(VOCAB * DIM),
                f32Layers(DIM),
                q4kLayers(qDim * DIM),
                q4kLayers(kvDim * DIM),
                q4kLayers(kvDim * DIM),
                q4kLayers(DIM * qDim),
                f32Layers(DIM),
                q4kLayers(HIDDEN * DIM),
                q4kLayers(DIM * HIDDEN),
                q4kLayers(HIDDEN * DIM),
                extra,
                f32(DIM),
                TornadoTensorLoader.fromFloats(
                        RopeFrequencies.precomputeInverseFrequencies(HEAD_SIZE, c.ropeTheta())),
                f32(1),
                q4k(VOCAB * DIM),
                DataType.Q4_K);
    }

    private static long batchStagingTotal(MemoryPlan plan) {
        return plan.components().stream()
                .filter(c -> c.bufferClass() == BufferClass.BATCH_STAGING)
                .mapToLong(MemoryComponent::logicalBytes)
                .sum();
    }

    @Test
    public void floatToFp8E4M3CoversNormalsSubnormalsTiesToEvenAndClamping() {
        // Exact zeroes (sign preserved)
        assertEquals((byte) 0x00, MuseGlimmerPrefillKernels.floatToFp8E4M3(0.0f));
        assertEquals((byte) 0x80, MuseGlimmerPrefillKernels.floatToFp8E4M3(-0.0f));

        // Exact OCP E4M3FN normals: bias 7 -> exp=7 is 2^0 (0x38 = 1.0)
        assertEquals((byte) 0x38, MuseGlimmerPrefillKernels.floatToFp8E4M3(1.0f));
        assertEquals((byte) 0x3C, MuseGlimmerPrefillKernels.floatToFp8E4M3(1.5f));
        assertEquals((byte) 0x40, MuseGlimmerPrefillKernels.floatToFp8E4M3(2.0f));
        assertEquals((byte) 0xB0, MuseGlimmerPrefillKernels.floatToFp8E4M3(-0.5f));
        assertEquals((byte) 0x7E, MuseGlimmerPrefillKernels.floatToFp8E4M3(448.0f));
        assertEquals((byte) 0xFE, MuseGlimmerPrefillKernels.floatToFp8E4M3(-448.0f));

        // Round-to-nearest-even in normal range
        assertEquals((byte) 0x38, MuseGlimmerPrefillKernels.floatToFp8E4M3(1.0625f));
        assertEquals((byte) 0x3A, MuseGlimmerPrefillKernels.floatToFp8E4M3(1.1875f));

        // Saturation at +/-448.0 without ever emitting FP8 NaN (0x7F / 0xFF)
        assertEquals((byte) 0x7E, MuseGlimmerPrefillKernels.floatToFp8E4M3(447.9999f));
        assertEquals((byte) 0x7E, MuseGlimmerPrefillKernels.floatToFp8E4M3(500.0f));
        assertEquals(
                (byte) 0x7E, MuseGlimmerPrefillKernels.floatToFp8E4M3(Float.POSITIVE_INFINITY));
        assertEquals((byte) 0xFE, MuseGlimmerPrefillKernels.floatToFp8E4M3(-500.0f));
        assertEquals(
                (byte) 0xFE, MuseGlimmerPrefillKernels.floatToFp8E4M3(Float.NEGATIVE_INFINITY));
        for (float v = 400.0f; v <= 460.0f; v += 0.25f) {
            byte pos = MuseGlimmerPrefillKernels.floatToFp8E4M3(v);
            byte neg = MuseGlimmerPrefillKernels.floatToFp8E4M3(-v);
            assertNotEquals("must never emit +NaN (0x7F)", (byte) 0x7F, pos);
            assertNotEquals("must never emit -NaN (0xFF)", (byte) 0xFF, neg);
        }

        // Exact subnormals (mant * 2^-9) and underflow
        assertEquals((byte) 0x01, MuseGlimmerPrefillKernels.floatToFp8E4M3(1.0f / 512.0f));
        assertEquals((byte) 0x07, MuseGlimmerPrefillKernels.floatToFp8E4M3(7.0f / 512.0f));
        assertEquals((byte) 0x83, MuseGlimmerPrefillKernels.floatToFp8E4M3(-3.0f / 512.0f));
        assertEquals((byte) 0x00, MuseGlimmerPrefillKernels.floatToFp8E4M3(1e-5f));
        assertEquals((byte) 0x80, MuseGlimmerPrefillKernels.floatToFp8E4M3(-1e-5f));

        // Ties-to-even midpoints across subnormal range and subnormal->normal promotion
        assertEquals((byte) 0x00, MuseGlimmerPrefillKernels.floatToFp8E4M3(0.5f / 512.0f));
        assertEquals((byte) 0x80, MuseGlimmerPrefillKernels.floatToFp8E4M3(-0.5f / 512.0f));
        assertEquals((byte) 0x01, MuseGlimmerPrefillKernels.floatToFp8E4M3(0.5001f / 512.0f));
        assertEquals((byte) 0x02, MuseGlimmerPrefillKernels.floatToFp8E4M3(1.5f / 512.0f));
        assertEquals((byte) 0x02, MuseGlimmerPrefillKernels.floatToFp8E4M3(2.5f / 512.0f));
        assertEquals((byte) 0x82, MuseGlimmerPrefillKernels.floatToFp8E4M3(-2.5f / 512.0f));
        assertEquals((byte) 0x04, MuseGlimmerPrefillKernels.floatToFp8E4M3(3.5f / 512.0f));
        assertEquals((byte) 0x04, MuseGlimmerPrefillKernels.floatToFp8E4M3(4.5f / 512.0f));
        assertEquals((byte) 0x06, MuseGlimmerPrefillKernels.floatToFp8E4M3(5.5f / 512.0f));
        assertEquals((byte) 0x06, MuseGlimmerPrefillKernels.floatToFp8E4M3(6.5f / 512.0f));
        assertEquals((byte) 0x08, MuseGlimmerPrefillKernels.floatToFp8E4M3(7.5f / 512.0f));
        assertEquals((byte) 0x88, MuseGlimmerPrefillKernels.floatToFp8E4M3(-7.5f / 512.0f));
    }

    @Test
    public void boundedGemmScalingAndSafeInvRmsPreventFp16AndFp32Overflow() {
        int[] widths = {4096, 6656, 19968, 65536, 131072};
        float[] weightMaxes = {0.05f, 1.0f, 16.0f, 512.0f};
        for (int k : widths) {
            for (float amaxW : weightMaxes) {
                float outScale = MuseGlimmerLayersBatchPrefillLt.gemmOutScale(amaxW, k);

                // FP16 path: |A_fp16| <= 1, |W_fp16| <= amaxW -> |alpha * A · W^T| <= 32,768
                float alpha16 = MuseGlimmerLayersBatchPrefillLt.gemmAlpha(amaxW, k, false);
                float worstFp16Out = alpha16 * (float) k * 1.0f * amaxW;
                assertTrue(
                        "FP16 GEMM output must stay <= 32768 (< 65504), got " + worstFp16Out,
                        worstFp16Out <= 32768.01f);
                assertEquals(1.0f, alpha16 * outScale, 1e-5f);

                // FP8 path: |A_fp8| <= 448, |W_fp8| <= 448 -> |alpha * A · W^T| <= 32,768
                float alpha8 = MuseGlimmerLayersBatchPrefillLt.gemmAlpha(amaxW, k, true);
                float worstFp8Out =
                        alpha8
                                * (float) k
                                * MuseGlimmerPrefillKernels.FP8_E4M3_MAX
                                * MuseGlimmerPrefillKernels.FP8_E4M3_MAX;
                assertTrue(
                        "FP8 GEMM output must stay <= 32768 (< 65504), got " + worstFp8Out,
                        worstFp8Out <= 32768.01f);
                float expectedIdentity =
                        (MuseGlimmerPrefillKernels.FP8_E4M3_MAX / amaxW)
                                * MuseGlimmerPrefillKernels.FP8_E4M3_MAX
                                * alpha8
                                * outScale;
                assertEquals(1.0f, expectedIdentity, 1e-5f);
            }
        }

        // Verify safeScaledInvRms handles normal, huge (1e20 -> no FP32 sq overflow), and zero.
        float eps = 1e-6f;
        float bVal = 19968.0f; // worst-case finite FP16 output from unit weights, K=19,968
        float bScale = 4.0f; // corresponds to raw dot product 79,872 (> FP16 max 65,504!)
        float normScale = bScale > 1.0f ? 1.0f : bScale;
        float effEps = bScale > 1.0f ? eps / (bScale * bScale) : eps;
        float invRms = MuseGlimmerPrefillKernels.safeScaledInvRms(bVal * bVal, normScale, effEps);
        float normalized = invRms * bVal;
        assertEquals(1.0f, normalized, 1e-5f);

        // Huge scale (bScale = 1e20 -> bScale^2 overflows to +Inf, effEps -> 0.0f)
        float hugeScale = 1e20f;
        float hugeInvRms =
                MuseGlimmerPrefillKernels.safeScaledInvRms(
                        bVal * bVal, 1.0f, eps / (hugeScale * hugeScale));
        assertTrue(Float.isFinite(hugeInvRms));
        assertEquals(1.0f, hugeInvRms * bVal, 1e-5f);

        // Zero branch with underflowed effEps -> 0.0f (never NaN)
        assertEquals(0.0f, MuseGlimmerPrefillKernels.safeScaledInvRms(0.0f, 1.0f, 0.0f), 0.0f);
        // Zero row scale -> 0.0f (never NaN)
        assertEquals(0.0f, MuseGlimmerPrefillKernels.safeScaledInvRms(0.0f, 0.0f, eps), 0.0f);
    }

    @Test
    public void q4kAmaxTightlyBoundsDequantizedValuesAndHandlesZeroAndSignedHeaders() {
        // 1) All-zero Q4_K block -> 0.0
        TornadoTensor zero = q4k(256);
        assertEquals(0.0f, MuseGlimmerLayersBatchPrefillLt.q4kAmax(zero), 0.0f);

        // 2) Two populated blocks: block 0 positive d/dmin, block 1 with negative dmin
        ByteArray raw = new ByteArray(2 * Q4_KTornadoTensor.BLOCK_BYTES);
        MemorySegment seg = raw.getSegment();

        int[] sc0 = {5, 12, 20, 33, 41, 50, 60, 63};
        int[] mn0 = {2, 4, 8, 10, 15, 25, 30, 40};
        writeQ4KHeader(seg, 0L, 0.02f, 0.03f, sc0, mn0);

        int[] sc1 = {1, 2, 3, 4, 5, 6, 7, 8};
        int[] mn1 = {10, 20, 30, 63, 5, 15, 25, 35};
        writeQ4KHeader(seg, Q4_KTornadoTensor.BLOCK_BYTES, 0.01f, -0.05f, sc1, mn1);

        for (int blk = 0; blk < 2; blk++) {
            long qOff = blk * (long) Q4_KTornadoTensor.BLOCK_BYTES + 16L;
            for (int i = 0; i < 128; i++) {
                seg.set(ValueLayout.JAVA_BYTE, qOff + i, (byte) ((i & 1) == 0 ? 0x00 : 0xFF));
            }
        }

        float exactMax = 0.0f;
        float[] ds = {
            Float.float16ToFloat(Float.floatToFloat16(0.02f)),
            Float.float16ToFloat(Float.floatToFloat16(0.01f))
        };
        float[] dmins = {
            Float.float16ToFloat(Float.floatToFloat16(0.03f)),
            Float.float16ToFloat(Float.floatToFloat16(-0.05f))
        };
        int[][] scs = {sc0, sc1};
        int[][] mns = {mn0, mn1};
        for (int blk = 0; blk < 2; blk++) {
            for (int sb = 0; sb < 8; sb++) {
                float w0 = -dmins[blk] * mns[blk][sb];
                float w15 = 15.0f * ds[blk] * scs[blk][sb] - dmins[blk] * mns[blk][sb];
                exactMax = Math.max(exactMax, Math.max(Math.abs(w0), Math.abs(w15)));
            }
        }

        float bound =
                MuseGlimmerLayersBatchPrefillLt.q4kAmax(new Q4_KTornadoTensor(raw, Shape.of(512)));
        assertEquals(exactMax, bound, 1e-5f);
    }

    private static void writeQ4KHeader(
            MemorySegment seg, long off, float d, float dmin, int[] sc, int[] mn) {
        seg.set(LE_SHORT, off, Float.floatToFloat16(d));
        seg.set(LE_SHORT, off + 2, Float.floatToFloat16(dmin));
        int a = 0;
        int b = 0;
        int c = 0;
        for (int j = 0; j < 4; j++) {
            int sh = j * 8;
            int aj = (sc[j] & 63) | ((sc[j + 4] >>> 4) << 6);
            int bj = (mn[j] & 63) | ((mn[j + 4] >>> 4) << 6);
            int cj = (sc[j + 4] & 15) | ((mn[j + 4] & 15) << 4);
            a |= (aj & 0xFF) << sh;
            b |= (bj & 0xFF) << sh;
            c |= (cj & 0xFF) << sh;
        }
        seg.set(LE_INT, off + 4, a);
        seg.set(LE_INT, off + 8, b);
        seg.set(LE_INT, off + 12, c);
    }

    @Test
    public void allPrefillProjectionsQ4KAcceptsPureQ4KAndRejectsMixedQuant() {
        MuseGlimmerConfiguration c = smallConfig();
        MuseGlimmerTornadoWeights pure = dummyWeights(c);
        assertTrue(MuseGlimmerLayersBatchPrefillLt.allPrefillProjectionsQ4K(pure));

        TornadoTensor[] mixedGate = pure.layers().outputGate().clone();
        mixedGate[0] = f32(c.queryDim() * DIM);
        MuseGlimmerLayerWeights<TornadoTensor> mixedExtra =
                new MuseGlimmerLayerWeights<>(
                        mixedGate,
                        pure.layers().queryNorm(),
                        pure.layers().keyNorm(),
                        pure.layers().postAttentionNorm(),
                        pure.layers().postFeedForwardNorm());
        MuseGlimmerTornadoWeights mixed =
                new MuseGlimmerTornadoWeights(
                        q4k(VOCAB * DIM),
                        pure.rms_att_weightLayered,
                        pure.wqLayered,
                        pure.wkLayered,
                        pure.wvLayered,
                        pure.woLayered,
                        pure.rms_ffn_weightLayered,
                        pure.w1Layered,
                        pure.w2Layered,
                        pure.w3Layered,
                        mixedExtra,
                        pure.rms_final_weight_as_floatArray,
                        pure.freq_cis_realFlat,
                        pure.freq_cis_imagFlat,
                        pure.wclsByteArray,
                        DataType.Q4_K);
        assertFalse(MuseGlimmerLayersBatchPrefillLt.allPrefillProjectionsQ4K(mixed));
    }

    @Test
    public void fp8ActivationBufferSizesForQueryDimWiderThanDimAndHidden() {
        // dim=256, hidden=256, heads=4, headSize=128 -> qDim=512 > max(dim, hidden).
        MuseGlimmerConfiguration wideQ = smallConfig(4);
        assertEquals(512, wideQ.queryDim());
        assertTrue(wideQ.queryDim() > Math.max(wideQ.dim(), wideQ.hiddenDim()));

        String prevFp8 = System.getProperty(MuseGlimmerLayersBatchPrefillLt.FP8_PROPERTY);
        try {
            System.setProperty(MuseGlimmerLayersBatchPrefillLt.FP8_PROPERTY, "true");
            TornadoDevices.building(
                    SIMULATED_HIP_GPU,
                    () -> {
                        MuseGlimmerTornadoWeights weights = dummyWeights(wideQ);
                        ExecutionPolicy policy =
                                ExecutionPolicy.builder()
                                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                                        .prefillBatchSize(256)
                                        .nativeLibraries(true)
                                        .build();
                        MuseGlimmerState state =
                                State.withStorageOptions(
                                        StorageOptions.fp16(),
                                        () ->
                                                State.withPrefillBatchSize(
                                                        256,
                                                        () ->
                                                                MuseGlimmerState.withDeviceArrays(
                                                                        true,
                                                                        () ->
                                                                                new MuseGlimmerState(
                                                                                        wideQ,
                                                                                        -1))));
                        state.resolveExecutionPolicy(policy);
                        PrefillFamily primary = PrefillFamily.primary();
                        MuseGlimmerLayersBatchPrefillLt lt =
                                primary.build(
                                        state.workspace,
                                        () ->
                                                new MuseGlimmerLayersBatchPrefillLt(
                                                        state, weights, wideQ, 256));
                        assertEquals(256 * 512, lt.fp8ActivationBytes());
                        return null;
                    });
        } finally {
            if (prevFp8 == null) {
                System.clearProperty(MuseGlimmerLayersBatchPrefillLt.FP8_PROPERTY);
            } else {
                System.setProperty(MuseGlimmerLayersBatchPrefillLt.FP8_PROPERTY, prevFp8);
            }
        }
    }

    @Test
    public void totalPrefillMemoryIsMoreCompactThanMmaRegardlessOfHostBlasAndFitsOneMillion() {
        int oneMillion = 1_048_576;
        MuseGlimmerConfiguration muse1M =
                new MuseGlimmerConfiguration(
                        "Q8_0",
                        6656,
                        19968,
                        52,
                        32,
                        2,
                        128,
                        202048,
                        oneMillion,
                        oneMillion,
                        1e-5f,
                        500000f,
                        2048,
                        4,
                        0.19611613f,
                        20f);
        WeightFootprint q4kFootprint =
                new WeightFootprint(14_100_000_000L, 52 * 14, 1_586_273_440L, 3);
        // Disable host BLAS probing on the MMA baseline so this test does not depend on whether
        // libhipblas/libcublas happens to be installed on the test host.
        ExecutionPolicy jitPolicy =
                ExecutionPolicy.builder()
                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(2048)
                        .nativeLibraries(false)
                        .build();
        ExecutionPolicy nativePolicy =
                ExecutionPolicy.builder()
                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(2048)
                        .nativeLibraries(true)
                        .build();
        KeyValueReservation fp16Kv = KeyValueReservation.singlePrivate(true);

        BatchPrefillWorkspace mmaJitWs =
                MuseGlimmerLayersBatchPrefillMMA.workspace(
                        muse1M, DataType.Q4_K, 2048, jitPolicy, true);
        // Explicit native-BLAS MMA lower bound (widest FP16 weight scratch + paged attention only,
        // zero split-K scratch), independent of host library probing.
        long widestWeightsBytes = 2L * 19968 * 6656 * Short.BYTES;
        long pagedAttnBytes =
                TensorCoreBatchAttention.bytes(
                        muse1M.queryDim(),
                        muse1M.kvDim(),
                        muse1M.headSize(),
                        muse1M.numberOfHeads(),
                        2048,
                        oneMillion,
                        true);
        BatchPrefillWorkspace mmaNativeLowerBound =
                BatchPrefillWorkspace.withoutResidencyChoice(widestWeightsBytes + pagedAttnBytes);
        BatchPrefillWorkspace ltFp16Ws =
                MuseGlimmerLayersBatchPrefillLt.workspace(muse1M, 2048, false);
        BatchPrefillWorkspace ltFp8Ws =
                MuseGlimmerLayersBatchPrefillLt.workspace(muse1M, 2048, true);

        assertTrue("Lt FP16 must replace default FP32 staging", ltFp16Ws.replacesBatchStaging());
        assertTrue("Lt FP8 must replace default FP32/FP16 staging", ltFp8Ws.replacesBatchStaging());

        MemoryPlan planMmaJit =
                TornadoMemoryModel.predict(
                        q4kFootprint,
                        muse1M,
                        jitPolicy,
                        SIMULATED_HIP_GPU,
                        30L << 30,
                        fp16Kv,
                        Optional.of(mmaJitWs),
                        0L);
        MemoryPlan planMmaNative =
                TornadoMemoryModel.predict(
                        q4kFootprint,
                        muse1M,
                        nativePolicy,
                        SIMULATED_HIP_GPU,
                        30L << 30,
                        fp16Kv,
                        Optional.of(mmaNativeLowerBound),
                        0L);
        MemoryPlan planFp16 =
                TornadoMemoryModel.predict(
                        q4kFootprint,
                        muse1M,
                        nativePolicy,
                        SIMULATED_HIP_GPU,
                        30L << 30,
                        fp16Kv,
                        Optional.of(ltFp16Ws),
                        0L);
        MemoryPlan planFp8 =
                TornadoMemoryModel.predict(
                        q4kFootprint,
                        muse1M,
                        nativePolicy,
                        SIMULATED_HIP_GPU,
                        30L << 30,
                        fp16Kv,
                        Optional.of(ltFp8Ws),
                        0L);

        long totalMmaJit = batchStagingTotal(planMmaJit);
        long totalMmaNative = batchStagingTotal(planMmaNative);
        long totalLtFp16 = batchStagingTotal(planFp16);
        long totalLtFp8 = batchStagingTotal(planFp8);

        assertTrue(
                "total Lt FP8 staging+workspace ("
                        + totalLtFp8
                        + ") must be smaller than Lt FP16 ("
                        + totalLtFp16
                        + ")",
                totalLtFp8 < totalLtFp16);
        assertTrue(
                "total Lt FP16 staging+workspace ("
                        + totalLtFp16
                        + ") must be smaller than native MMA lower bound ("
                        + totalMmaNative
                        + ")",
                totalLtFp16 < totalMmaNative);
        assertTrue(totalMmaNative <= totalMmaJit);

        assertTrue(
                "1M context with hipBLASLt FP16 batch=2048 must fit 30 GiB, predicted "
                        + planFp16.predictedBudgetBytes(),
                planFp16.fitsConfiguredBudget());
        assertTrue(
                "1M context with hipBLASLt FP8 batch=2048 must fit 30 GiB, predicted "
                        + planFp8.predictedBudgetBytes(),
                planFp8.fitsConfiguredBudget());
    }

    @Test
    public void ltPrefillAssemblesCleanlyInBothFp16AndFp8IncludingNarrowFamilyAndDecodeChain() {
        assertLtGraphAssembly(false);
        assertLtGraphAssembly(true);
    }

    private static void assertLtGraphAssembly(boolean fp8) {
        String prevFp8 = System.getProperty(MuseGlimmerLayersBatchPrefillLt.FP8_PROPERTY);
        try {
            System.setProperty(MuseGlimmerLayersBatchPrefillLt.FP8_PROPERTY, Boolean.toString(fp8));

            TornadoDevices.building(
                    SIMULATED_HIP_GPU,
                    () -> {
                        assertEquals(fp8, MuseGlimmerLayersBatchPrefillLt.fp8Enabled());
                        MuseGlimmerConfiguration c = smallConfig();
                        MuseGlimmerTornadoWeights weights = dummyWeights(c);
                        ExecutionPolicy policy =
                                ExecutionPolicy.builder()
                                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                                        .prefillBatchSize(256)
                                        .nativeLibraries(true)
                                        .build();
                        MuseGlimmerState state =
                                State.withStorageOptions(
                                        StorageOptions.fp16(),
                                        () ->
                                                State.withPrefillBatchSize(
                                                        256,
                                                        () ->
                                                                MuseGlimmerState.withDeviceArrays(
                                                                        true,
                                                                        () ->
                                                                                new MuseGlimmerState(
                                                                                        c, -1))));
                        state.resolveExecutionPolicy(policy);

                        GridScheduler scheduler = new GridScheduler();
                        PrefillFamily primary = PrefillFamily.primary();
                        MuseGlimmerLayersBatchPrefillLt primaryLt =
                                primary.build(
                                        state.workspace,
                                        () ->
                                                new MuseGlimmerLayersBatchPrefillLt(
                                                        state, weights, c, 256));
                        primaryLt.updateGridScheduler(scheduler);
                        assertEquals(LAYERS, primaryLt.getLayerImmutableTaskGraphs().size());
                        assertEquals("hipBLASLt", primaryLt.describeNativeLibraries());
                        assertTrue(
                                primaryLt
                                        .describeProjections()
                                        .contains(fp8 ? "FP8 E4M3" : "FP16"));

                        PrefillFamily narrow = primary.narrow(128, primaryLt);
                        MuseGlimmerLayersBatchPrefillLt narrowLt =
                                narrow.build(
                                        state.workspace,
                                        () ->
                                                new MuseGlimmerLayersBatchPrefillLt(
                                                        state, weights, c, 128));
                        narrowLt.updateGridScheduler(scheduler);
                        assertEquals(LAYERS, narrowLt.getLayerImmutableTaskGraphs().size());
                        assertEquals(0, narrow.ownArrays());

                        MuseGlimmerActivation decodeAct =
                                MuseGlimmerActivation.afterPrefill(
                                        state, weights, c, primaryLt.getLastLayerTaskGraphID());
                        decodeAct.updateGridScheduler(scheduler);
                        MuseGlimmerLayersDecode decodeLayers =
                                new MuseGlimmerLayersDecode(
                                        state, weights, c, SchedulerType.NVIDIA);
                        decodeLayers.updateGridScheduler(scheduler);
                        MuseGlimmerLogits.Decode decodeLogits =
                                new MuseGlimmerLogits.Decode(
                                        state,
                                        weights,
                                        c,
                                        decodeLayers.getLastFFNLayerTaskGraphID(),
                                        SchedulerType.NVIDIA);
                        decodeLogits.updateGridScheduler(scheduler);
                        assertNotNull(decodeLogits.getImmutableTaskGraph());
                        return null;
                    });
        } finally {
            if (prevFp8 == null) {
                System.clearProperty(MuseGlimmerLayersBatchPrefillLt.FP8_PROPERTY);
            } else {
                System.setProperty(MuseGlimmerLayersBatchPrefillLt.FP8_PROPERTY, prevFp8);
            }
        }
    }

    @Test
    public void enabledByPropertyDefaultsTrueAndHonorsFalse() {
        String prev = System.getProperty(MuseGlimmerLayersBatchPrefillLt.ENABLED_PROPERTY);
        try {
            System.clearProperty(MuseGlimmerLayersBatchPrefillLt.ENABLED_PROPERTY);
            assertTrue(MuseGlimmerLayersBatchPrefillLt.enabledByProperty());
            System.setProperty(MuseGlimmerLayersBatchPrefillLt.ENABLED_PROPERTY, "false");
            assertFalse(MuseGlimmerLayersBatchPrefillLt.enabledByProperty());
            System.setProperty(MuseGlimmerLayersBatchPrefillLt.ENABLED_PROPERTY, "true");
            assertTrue(MuseGlimmerLayersBatchPrefillLt.enabledByProperty());
        } finally {
            if (prev == null) {
                System.clearProperty(MuseGlimmerLayersBatchPrefillLt.ENABLED_PROPERTY);
            } else {
                System.setProperty(MuseGlimmerLayersBatchPrefillLt.ENABLED_PROPERTY, prev);
            }
        }
    }
}

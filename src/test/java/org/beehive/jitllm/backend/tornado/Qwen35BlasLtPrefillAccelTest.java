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
package org.beehive.jitllm.backend.tornado;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.kernels.Fp8QuantKernels;
import org.beehive.jitllm.backend.tornado.ops.nativelib.nvidia.BlasLtPrefillOptions;
import org.beehive.jitllm.backend.tornado.ops.nativelib.nvidia.NativePrefillSupport;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.FP32TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.IQ4_XSTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q5_KTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q8_0TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.WeightAmaxScanner;
import org.beehive.jitllm.golden.TupleInfo;
import org.beehive.jitllm.inference.Logits;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen35MoeTornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen35TornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.model.format.ChatFormat;
import org.beehive.jitllm.model.qwen35.Qwen35;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.model.qwen4exp.Qwen4Exp;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.backend.DeviceSplit;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.policy.StorageOptions;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.LongIndexedTensor;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.beehive.jitllm.tensor.standard.IQ4_XSFloatTensor;
import org.beehive.jitllm.tensor.standard.Q5_KFloatTensor;
import org.beehive.jitllm.tensor.standard.Q8_0FloatTensor;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/**
 * Class B physical GPU verification for PR 10: {@code cuBLASLt} / {@code hipBLASLt} FP16 and OCP
 * FP8 E4M3FN batched prefill across {@code qwen35} and {@code qwen4exp} (including Q5_K/Q8_0/IQ4_XS
 * FP8 decoders, dynamic FP32 activation scaling, fused residual widening, narrow prefill, and
 * single/multi-GPU parity against JIT fragment prefill).
 */
public class Qwen35BlasLtPrefillAccelTest {

    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private final Map<String, String> previous = new HashMap<>();

    @Before
    public void saveProperties() {
        assumeTrue("no TornadoVM device", TupleInfo.acceleratorPresent());
        for (String key :
                new String[] {
                    "use.tornadovm",
                    "jitllm.withPrefillDecode",
                    "jitllm.prefillBatchSize",
                    "jitllm.deviceSample",
                    "jitllm.prefill.native",
                    BlasLtPrefillOptions.ENABLED_PROPERTY,
                    BlasLtPrefillOptions.FP8_PROPERTY,
                    DeviceSplit.DEVICES_PROPERTY,
                    DeviceSplit.TRANSPORT_PROPERTY
                }) {
            previous.put(key, System.getProperty(key));
        }
        System.setProperty("use.tornadovm", "true");
        System.setProperty("jitllm.deviceSample", "false");
    }

    @After
    public void restoreProperties() {
        previous.forEach(
                (k, v) -> {
                    if (v == null) {
                        System.clearProperty(k);
                    } else {
                        System.setProperty(k, v);
                    }
                });
    }

    @Test
    public void q8_0Q5kAndIq4XsFp8DecodersMatchHostReferenceOnGpu() throws Exception {
        Random rng = new Random(1234L);
        int rows = 16;
        int cols = 256;
        int n = rows * cols;

        // Q8_0
        ByteArray q8Bytes = new ByteArray((n / 32) * 34);
        MemorySegment q8Seg = q8Bytes.getSegment();
        for (int b = 0; b < n / 32; b++) {
            q8Seg.set(
                    LE_SHORT,
                    b * 34L,
                    Float.floatToFloat16((float) (0.01 + rng.nextDouble() * 0.08)));
            for (int i = 0; i < 32; i++) {
                q8Seg.set(ValueLayout.JAVA_BYTE, b * 34L + 2 + i, (byte) (rng.nextInt(255) - 127));
            }
        }
        Q8_0TornadoTensor q8Dev = new Q8_0TornadoTensor(q8Bytes, Shape.of(cols, rows));
        Q8_0FloatTensor q8Host = new Q8_0FloatTensor(n, q8Seg);
        float invQ8 = Fp8QuantKernels.FP8_E4M3_MAX / WeightAmaxScanner.amax(q8Dev, false);

        // Q5_K
        ByteArray q5Bytes = new ByteArray((n / 256) * 176);
        MemorySegment q5Seg = q5Bytes.getSegment();
        for (int b = 0; b < n / 256; b++) {
            long off = b * 176L;
            q5Seg.set(
                    LE_SHORT, off, Float.floatToFloat16((float) (0.01 + rng.nextDouble() * 0.08)));
            q5Seg.set(
                    LE_SHORT,
                    off + 2,
                    Float.floatToFloat16((float) (0.01 + rng.nextDouble() * 0.06)));
            for (int i = 4; i < 176; i++) {
                q5Seg.set(ValueLayout.JAVA_BYTE, off + i, (byte) rng.nextInt(256));
            }
        }
        Q5_KTornadoTensor q5Dev = new Q5_KTornadoTensor(q5Bytes, Shape.of(cols, rows));
        Q5_KFloatTensor q5Host = new Q5_KFloatTensor(n, q5Seg);
        float invQ5 = Fp8QuantKernels.FP8_E4M3_MAX / WeightAmaxScanner.amax(q5Dev, false);

        // IQ4_XS
        ByteArray iq4Bytes = new ByteArray((n / 256) * 136);
        MemorySegment iq4Seg = iq4Bytes.getSegment();
        for (int b = 0; b < n / 256; b++) {
            long off = b * 136L;
            iq4Seg.set(
                    LE_SHORT, off, Float.floatToFloat16((float) (0.005 + rng.nextDouble() * 0.05)));
            iq4Seg.set(LE_SHORT, off + 2, (short) rng.nextInt(65536));
            for (int i = 4; i < 136; i++) {
                iq4Seg.set(ValueLayout.JAVA_BYTE, off + i, (byte) rng.nextInt(256));
            }
        }
        IQ4_XSTornadoTensor iq4Dev = new IQ4_XSTornadoTensor(iq4Bytes, Shape.of(cols, rows));
        IQ4_XSFloatTensor iq4Host = new IQ4_XSFloatTensor(n, iq4Seg);
        float invIq4 = Fp8QuantKernels.FP8_E4M3_MAX / WeightAmaxScanner.amax(iq4Dev, false);

        ByteArray outQ8 = new ByteArray(n);
        ByteArray outQ5 = new ByteArray(n);
        ByteArray outIq4 = new ByteArray(n);
        KernelContext ctx = new KernelContext();

        TaskGraph g =
                new TaskGraph("fp8dec")
                        .transferToDevice(
                                DataTransferMode.FIRST_EXECUTION, ctx, q8Bytes, q5Bytes, iq4Bytes)
                        .task(
                                "q8",
                                Fp8QuantKernels::dequantizeQ8_0ToFP8Packed,
                                ctx,
                                q8Bytes,
                                outQ8,
                                0,
                                n,
                                invQ8)
                        .task(
                                "q5",
                                Fp8QuantKernels::dequantizeQ5_KToFP8,
                                ctx,
                                q5Bytes,
                                outQ5,
                                0,
                                n,
                                invQ5)
                        .task(
                                "iq4",
                                Fp8QuantKernels::dequantizeIQ4_XSToFP8,
                                ctx,
                                iq4Bytes,
                                outIq4,
                                0,
                                n,
                                invIq4)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, outQ8, outQ5, outIq4);
        GridScheduler sched = new GridScheduler();
        sched.addWorkerGrid("fp8dec.q8", WorkerGridFactory.genericWorker(n / 4, 256));
        sched.addWorkerGrid("fp8dec.q5", WorkerGridFactory.genericWorker(n, 256));
        sched.addWorkerGrid("fp8dec.iq4", WorkerGridFactory.genericWorker(n / 2, 256));
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(g.snapshot())) {
            plan.withGridScheduler(sched).execute();
        }

        for (int i = 0; i < n; i++) {
            assertEquals(
                    "Q8_0 FP8 mismatch at " + i,
                    Fp8QuantKernels.floatToFp8E4M3(q8Host.getFloat(i) * invQ8),
                    outQ8.get(i));
            assertEquals(
                    "Q5_K FP8 mismatch at " + i,
                    Fp8QuantKernels.floatToFp8E4M3(q5Host.getFloat(i) * invQ5),
                    outQ5.get(i));
            assertEquals(
                    "IQ4_XS FP8 mismatch at " + i,
                    Fp8QuantKernels.floatToFp8E4M3(iq4Host.getFloat(i) * invIq4),
                    outIq4.get(i));
        }
        System.out.println(
                "[pr10] Q8_0 / Q5_K / IQ4_XS -> OCP FP8 E4M3FN GPU decode: exact bit match");
    }

    @Test
    public void singleProjectionBlasLtFp16AndFp8MatchFp32Reference() throws Exception {
        assumeTrue("cuBLASLt/hipBLASLt unavailable", NativePrefillSupport.blasLtAvailable());
        Random rng = new Random(99L);
        int rows = 128;
        int k = 256;
        int out = 256;
        FloatArray x = new FloatArray(rows * k);
        for (int i = 0; i < x.getSize(); i++) {
            x.set(i, (float) (rng.nextGaussian() * 1.5));
        }
        TornadoTensor w = q8Matrix(rng, out, k, 0.1f);
        Q8_0FloatTensor wHost = new Q8_0FloatTensor(out * k, w.asByteArray().getSegment());
        float[] ref = new float[rows * out];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < out; c++) {
                float sum = 0f;
                for (int j = 0; j < k; j++) {
                    sum += x.get(r * k + j) * wHost.getFloat(c * k + j);
                }
                ref[r * out + c] = sum;
            }
        }

        // FP16 BLASLt check
        float amaxW = Math.max(1e-6f, WeightAmaxScanner.amax(w, false));
        float alpha16 = WeightAmaxScanner.safeGemmAlpha(amaxW, k, false);
        float kBound = Math.max(1.0f, k / WeightAmaxScanner.FP16_SAFE_DOT_BOUND);
        HalfFloatArray act16 = new HalfFloatArray(rows * k);
        HalfFloatArray w16 = new HalfFloatArray(out * k);
        FloatArray rowScale = new FloatArray(rows);
        HalfFloatArray out16 = new HalfFloatArray(rows * out);
        FloatArray out32 = new FloatArray(rows * out);
        KernelContext ctx = new KernelContext();
        TaskGraph g16 =
                new TaskGraph("lt16")
                        .transferToDevice(
                                DataTransferMode.FIRST_EXECUTION,
                                ctx,
                                x,
                                w.asByteArray(),
                                act16,
                                w16,
                                rowScale,
                                out16)
                        .task(
                                "act",
                                Fp8QuantKernels::quantizeFP32ToFP16Scaled,
                                ctx,
                                x,
                                act16,
                                rowScale,
                                rows,
                                k)
                        .task(
                                "deq",
                                org.beehive.jitllm.backend.tornado.kernels
                                                .TransformerBatchPrefillKernels
                                        ::dequantizeQ8_0ToFP16,
                                ctx,
                                w.asByteArray(),
                                w16,
                                0,
                                out * k)
                        .libraryTask(
                                "gemm",
                                uk.ac.manchester.tornado.cublas.CuBlasLt::ltMatmulFP16,
                                1,
                                0,
                                out,
                                rows,
                                k,
                                alpha16,
                                w16,
                                k,
                                act16,
                                k,
                                0.0f,
                                out16,
                                out)
                        .task(
                                "widen",
                                Fp8QuantKernels::widenScaledFP16ToFP32,
                                ctx,
                                out16,
                                rowScale,
                                out32,
                                rows,
                                out,
                                amaxW * kBound)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, out32);
        GridScheduler s16 = new GridScheduler();
        s16.addWorkerGrid(
                "lt16.act",
                WorkerGridFactory.genericWorker(
                        rows * Fp8QuantKernels.LOCAL, Fp8QuantKernels.LOCAL));
        s16.addWorkerGrid("lt16.deq", WorkerGridFactory.genericWorker(out * k, 256));
        s16.addWorkerGrid("lt16.widen", WorkerGridFactory.genericWorker(rows * out, 256));
        try (TornadoExecutionPlan p16 = new TornadoExecutionPlan(g16.snapshot())) {
            p16.withGridScheduler(s16).execute();
        }
        double maxAbs16 = 0;
        double maxRef = 0;
        for (int i = 0; i < ref.length; i++) {
            maxAbs16 = Math.max(maxAbs16, Math.abs(out32.get(i) - ref[i]));
            maxRef = Math.max(maxRef, Math.abs(ref[i]));
        }
        double rel16 = maxAbs16 / maxRef;
        System.out.printf("[pr10] single-proj BLASLt-FP16 rel=%.6f maxAbs=%.6f%n", rel16, maxAbs16);
        assertTrue("single-proj BLASLt-FP16 rel=" + rel16, rel16 < 0.003);

        // FP8 BLASLt check (when supported)
        if (TornadoDevices.current().capabilities().supports(DeviceCapability.FP8_MATRIX_CORES)
                && NativePrefillSupport.fp8BlasLtAvailable()) {
            float alpha8 = WeightAmaxScanner.safeGemmAlpha(amaxW, k, true);
            float invW = Fp8QuantKernels.FP8_E4M3_MAX / amaxW;
            ByteArray act8 = new ByteArray(rows * k);
            ByteArray w8 = new ByteArray(out * k);
            FloatArray out32Fp8 = new FloatArray(rows * out);
            TaskGraph g8 =
                    new TaskGraph("lt8")
                            .transferToDevice(
                                    DataTransferMode.FIRST_EXECUTION,
                                    ctx,
                                    x,
                                    w.asByteArray(),
                                    act8,
                                    w8,
                                    rowScale,
                                    out16)
                            .task(
                                    "act",
                                    Fp8QuantKernels::quantizeFP32ToFP8Scaled,
                                    ctx,
                                    x,
                                    act8,
                                    rowScale,
                                    rows,
                                    k)
                            .task(
                                    "deq",
                                    Fp8QuantKernels::dequantizeQ8_0ToFP8Packed,
                                    ctx,
                                    w.asByteArray(),
                                    w8,
                                    0,
                                    out * k,
                                    invW)
                            .libraryTask(
                                    "gemm",
                                    uk.ac.manchester.tornado.cublas.CuBlasLt::ltMatmulFP8,
                                    1,
                                    0,
                                    out,
                                    rows,
                                    k,
                                    alpha8,
                                    w8,
                                    k,
                                    act8,
                                    k,
                                    0.0f,
                                    out16,
                                    out)
                            .task(
                                    "widen",
                                    Fp8QuantKernels::widenScaledFP16ToFP32,
                                    ctx,
                                    out16,
                                    rowScale,
                                    out32Fp8,
                                    rows,
                                    out,
                                    amaxW * Fp8QuantKernels.FP8_E4M3_MAX * kBound)
                            .transferToHost(DataTransferMode.EVERY_EXECUTION, out32Fp8);
            GridScheduler s8 = new GridScheduler();
            s8.addWorkerGrid(
                    "lt8.act",
                    WorkerGridFactory.genericWorker(
                            rows * Fp8QuantKernels.LOCAL, Fp8QuantKernels.LOCAL));
            s8.addWorkerGrid("lt8.deq", WorkerGridFactory.genericWorker(out * k / 4, 256));
            s8.addWorkerGrid("lt8.widen", WorkerGridFactory.genericWorker(rows * out, 256));
            try (TornadoExecutionPlan p8 = new TornadoExecutionPlan(g8.snapshot())) {
                p8.withGridScheduler(s8).execute();
            }
            double maxAbs8 = 0;
            for (int i = 0; i < ref.length; i++) {
                maxAbs8 = Math.max(maxAbs8, Math.abs(out32Fp8.get(i) - ref[i]));
            }
            double rel8 = maxAbs8 / maxRef;
            System.out.printf(
                    "[pr10] single-proj BLASLt-FP8 rel=%.6f maxAbs=%.6f%n", rel8, maxAbs8);
            assertTrue("single-proj BLASLt-FP8 rel=" + rel8, rel8 < 0.04);
        }
    }

    @Test
    public void qwen4ExpBlasLtFp16AndFp8MatchJitFragmentPrefillAndDecode() {
        assumeTrue("cuBLASLt/hipBLASLt unavailable", NativePrefillSupport.blasLtAvailable());
        Qwen4Exp model = buildSyntheticQwen4(777L);
        var unsupported = BatchPrefillSupport.unsupportedOnCurrentDevice(model);
        assumeTrue(
                "qwen4exp batch prefill unsupported: " + unsupported.orElse(""),
                unsupported.isEmpty());

        int batch = 256;
        int[] prompt = new int[288]; // 256 primary + 32 narrow
        for (int i = 0; i < prompt.length; i++) {
            prompt[i] = (i * 23 + 11) % 256;
        }
        int[] decodeTokens = {17, 53, 89, 131};

        RunResult jit = runQwen4(model, batch, prompt, decodeTokens, false, false);
        RunResult ltFp16 = runQwen4(model, batch, prompt, decodeTokens, true, false);
        if (!TensorCoreSupport.isInt8MmaCapable()) {
            assertTrue(
                    "expected BLASLt FP16 in projections: " + ltFp16.projections,
                    ltFp16.projections.contains("BLASLt FP16"));
        }
        assertMatches("qwen4exp BLASLt-FP16 vs JIT", jit.logits, ltFp16.logits, 0.05, 0.999);

        boolean canFp8 =
                TornadoDevices.current().capabilities().supports(DeviceCapability.FP8_MATRIX_CORES)
                        && NativePrefillSupport.fp8BlasLtAvailable();
        if (canFp8) {
            RunResult ltFp8 = runQwen4(model, batch, prompt, decodeTokens, true, true);
            assertTrue(
                    "expected BLASLt FP8 in projections: " + ltFp8.projections,
                    ltFp8.projections.contains("BLASLt FP8"));
            assertMatches("qwen4exp BLASLt-FP8 vs JIT", jit.logits, ltFp8.logits, 0.25, 0.97);
            System.out.printf(
                    "[pr10] qwen4exp prefill (288 tok, batch 256+128): JIT=%.1f tok/s | BLASLt-FP16=%.1f tok/s | BLASLt-FP8=%.1f tok/s%n",
                    jit.prefillTokPerSec, ltFp16.prefillTokPerSec, ltFp8.prefillTokPerSec);
        } else {
            System.out.printf(
                    "[pr10] qwen4exp prefill (288 tok, batch 256+128): JIT=%.1f tok/s | BLASLt-FP16=%.1f tok/s%n",
                    jit.prefillTokPerSec, ltFp16.prefillTokPerSec);
        }
    }

    @Test
    public void denseQwen35BlasLtFp16AndFp8MatchJitPrefill() throws Exception {
        assumeTrue("cuBLASLt/hipBLASLt unavailable", NativePrefillSupport.blasLtAvailable());
        try (Arena owned = Arena.ofShared()) {
            Qwen35Configuration cfg =
                    new Qwen35Configuration(
                            "Q8_0", 256, 512, 4, 0, 2, 1, 256, 256, 4, 4, 64, 4, 4, 256, 64, 256,
                            256, 256, 1e-6f, 10000f);
            Qwen35 model = buildSyntheticQwen35(owned, cfg, 505L);
            int batch = 128;
            int[] prompt = new int[128];
            for (int i = 0; i < prompt.length; i++) {
                prompt[i] = (i * 17 + 5) % 256;
            }
            int[] decodeTokens = {9, 37, 73};

            RunResult single = runQwen35SingleToken(model, prompt, decodeTokens);
            RunResult jit = runQwen35(model, batch, prompt, decodeTokens, false, false);
            RunResult ltFp16 = runQwen35(model, batch, prompt, decodeTokens, true, false);
            if (!TensorCoreSupport.isInt8MmaCapable()) {
                assertTrue(
                        "expected BLASLt FP16 in dense qwen35 projections: " + ltFp16.projections,
                        ltFp16.projections.contains("BLASLt FP16"));
            }
            printDiff("dense qwen35 JIT vs single-token FP32", single.logits, jit.logits);
            printDiff(
                    "dense qwen35 BLASLt-FP16 vs single-token FP32", single.logits, ltFp16.logits);
            assertMatches(
                    "dense qwen35 BLASLt-FP16 vs single-token FP32",
                    single.logits,
                    ltFp16.logits,
                    0.05,
                    0.999);
            assertMatches(
                    "dense qwen35 BLASLt-FP16 vs JIT", jit.logits, ltFp16.logits, 0.05, 0.999);

            boolean canFp8 =
                    TornadoDevices.current()
                                    .capabilities()
                                    .supports(DeviceCapability.FP8_MATRIX_CORES)
                            && NativePrefillSupport.fp8BlasLtAvailable();
            if (canFp8) {
                RunResult ltFp8 = runQwen35(model, batch, prompt, decodeTokens, true, true);
                assertTrue(
                        "expected BLASLt FP8 in dense qwen35 projections: " + ltFp8.projections,
                        ltFp8.projections.contains("BLASLt FP8"));
                assertMatches(
                        "dense qwen35 BLASLt-FP8 vs JIT", jit.logits, ltFp8.logits, 0.20, 0.985);
            }
        }
    }

    private record RunResult(float[][] logits, String projections, double prefillTokPerSec) {}

    private static RunResult runQwen4(
            Qwen4Exp model,
            int batch,
            int[] prompt,
            int[] decodeTokens,
            boolean blasLt,
            boolean fp8) {
        System.setProperty("jitllm.withPrefillDecode", "true");
        System.setProperty("jitllm.prefillBatchSize", String.valueOf(batch));
        System.setProperty("jitllm.prefill.native", "true");
        System.setProperty(BlasLtPrefillOptions.ENABLED_PROPERTY, String.valueOf(blasLt));
        System.setProperty(BlasLtPrefillOptions.FP8_PROPERTY, String.valueOf(fp8));
        System.clearProperty(DeviceSplit.DEVICES_PROPERTY);

        State state =
                State.withStorageOptions(
                        StorageOptions.fp16(),
                        () -> State.withPrefillBatchSize(batch, () -> model.createNewState(batch)));
        state.resolveExecutionPolicy(ExecutionPolicy.fromSystemProperties());
        TornadoVMMasterPlan plan = TornadoVMMasterPlan.initializeTornadoVMPlan(state, model);
        try {
            plan.forceCopyInReadOnlyData();
            BatchPrefillDecodePlan batched = (BatchPrefillDecodePlan) plan;
            // Warmup once, then measure timed prefill.
            plan.resetSequenceState();
            TornadoBatchPrefillPass.batchPrefillAll(
                    model, state, prompt, 0, prompt.length, batch, batched);
            plan.resetSequenceState();
            long t0 = System.nanoTime();
            TornadoBatchPrefillPass.batchPrefillAll(
                    model, state, prompt, 0, prompt.length, batch, batched);
            long t1 = System.nanoTime();
            double tokPerSec = prompt.length / ((t1 - t0) * 1e-9);
            float[][] out = new float[decodeTokens.length][];
            for (int s = 0; s < decodeTokens.length; s++) {
                Logits logits =
                        TornadoBatchPrefillPass.decode(
                                model, state, decodeTokens[s], prompt.length + s, batched);
                out[s] = new float[logits.size()];
                for (int i = 0; i < out[s].length; i++) {
                    out[s][i] = logits.get(i);
                }
            }
            return new RunResult(out, plan.executionInfo().prefillKernels(), tokPerSec);
        } finally {
            plan.freeTornadoExecutionPlan();
        }
    }

    private static RunResult runQwen35(
            Qwen35 model,
            int batch,
            int[] prompt,
            int[] decodeTokens,
            boolean blasLt,
            boolean fp8) {
        System.setProperty("jitllm.withPrefillDecode", "true");
        System.setProperty("jitllm.prefillBatchSize", String.valueOf(batch));
        System.setProperty("jitllm.prefill.native", "true");
        System.setProperty(BlasLtPrefillOptions.ENABLED_PROPERTY, String.valueOf(blasLt));
        System.setProperty(BlasLtPrefillOptions.FP8_PROPERTY, String.valueOf(fp8));
        System.clearProperty(DeviceSplit.DEVICES_PROPERTY);

        State state =
                State.withStorageOptions(
                        StorageOptions.fp16(),
                        () -> State.withPrefillBatchSize(batch, () -> model.createNewState(batch)));
        state.resolveExecutionPolicy(ExecutionPolicy.fromSystemProperties());
        TornadoVMMasterPlan plan = TornadoVMMasterPlan.initializeTornadoVMPlan(state, model);
        try {
            plan.forceCopyInReadOnlyData();
            BatchPrefillDecodePlan batched = (BatchPrefillDecodePlan) plan;
            plan.resetSequenceState();
            TornadoBatchPrefillPass.batchPrefillAll(
                    model, state, prompt, 0, prompt.length, batch, batched);
            float[][] out = new float[decodeTokens.length][];
            for (int s = 0; s < decodeTokens.length; s++) {
                Logits logits =
                        TornadoBatchPrefillPass.decode(
                                model, state, decodeTokens[s], prompt.length + s, batched);
                out[s] = new float[logits.size()];
                for (int i = 0; i < out[s].length; i++) {
                    out[s][i] = logits.get(i);
                }
            }
            return new RunResult(out, plan.executionInfo().prefillKernels(), 0.0);
        } finally {
            plan.freeTornadoExecutionPlan();
        }
    }

    private static RunResult runQwen35SingleToken(Qwen35 model, int[] prompt, int[] decodeTokens) {
        System.setProperty("jitllm.withPrefillDecode", "false");
        System.clearProperty("jitllm.prefillBatchSize");
        System.clearProperty(DeviceSplit.DEVICES_PROPERTY);
        State state =
                State.withStorageOptions(StorageOptions.fp16(), () -> model.createNewState(-1));
        state.resolveExecutionPolicy(ExecutionPolicy.fromSystemProperties());
        TornadoVMMasterPlan plan = TornadoVMMasterPlan.initializeTornadoVMPlan(state, model);
        try {
            plan.forceCopyInReadOnlyData();
            plan.resetSequenceState();
            for (int i = 0; i < prompt.length; i++) {
                TornadoForwardPass.forward(model, state, prompt[i], i, plan);
            }
            float[][] out = new float[decodeTokens.length][];
            for (int s = 0; s < decodeTokens.length; s++) {
                var logits =
                        TornadoForwardPass.forward(
                                model, state, decodeTokens[s], prompt.length + s, plan);
                out[s] = new float[logits.size()];
                for (int i = 0; i < out[s].length; i++) {
                    out[s][i] = logits.get(i);
                }
            }
            return new RunResult(out, "single-token", 0.0);
        } finally {
            plan.freeTornadoExecutionPlan();
        }
    }

    private static void printDiff(String label, float[][] ref, float[][] got) {
        for (int s = 0; s < ref.length; s++) {
            double maxAbs = 0;
            double maxRef = 0;
            for (int i = 0; i < ref[s].length; i++) {
                maxAbs = Math.max(maxAbs, Math.abs(ref[s][i] - got[s][i]));
                maxRef = Math.max(maxRef, Math.abs(ref[s][i]));
            }
            System.out.printf(
                    "[pr10-diag] %s step %d maxAbs=%.5f maxRef=%.5f rel=%.5f%n",
                    label, s, maxAbs, maxRef, maxAbs / Math.max(maxRef, 1e-6));
        }
    }

    private static void assertMatches(
            String label, float[][] ref, float[][] got, double maxRelTol, double minCosine) {
        for (int s = 0; s < ref.length; s++) {
            double maxAbs = 0;
            double maxRef = 0;
            double dot = 0;
            double nRef = 0;
            double nGot = 0;
            for (int i = 0; i < ref[s].length; i++) {
                assertTrue(label + " non-finite ref", Float.isFinite(ref[s][i]));
                assertTrue(label + " non-finite got", Float.isFinite(got[s][i]));
                maxAbs = Math.max(maxAbs, Math.abs(ref[s][i] - got[s][i]));
                maxRef = Math.max(maxRef, Math.abs(ref[s][i]));
                dot += (double) ref[s][i] * got[s][i];
                nRef += (double) ref[s][i] * ref[s][i];
                nGot += (double) got[s][i] * got[s][i];
            }
            double rel = maxAbs / Math.max(maxRef, 1e-6);
            double cos = dot / (Math.sqrt(nRef * nGot) + 1e-12);
            System.out.printf(
                    "[pr10] %s step %d maxAbs=%.5f rel=%.5f cos=%.6f%n",
                    label, s, maxAbs, rel, cos);
            assertTrue(label + " step " + s + " rel=" + rel, rel < maxRelTol);
            assertTrue(label + " step " + s + " cos=" + cos, cos >= minCosine);
        }
    }

    private static Qwen35 buildSyntheticQwen35(Arena owned, Qwen35Configuration cfg, long seed) {
        Random rng = new Random(seed);
        int l = cfg.numberOfLayers();
        int dim = cfg.dim();
        int hidden = cfg.hiddenDim();
        int qGate = cfg.queryGateDim();
        int kvDim = cfg.kvDim();
        int attnIn = cfg.attentionOutputInputDim();
        int convDim = cfg.deltaNetConvDim();
        int valDim = cfg.deltaNetValueDim();
        int vHeads = cfg.numberOfValueHeads();

        TornadoTensor[] attnNorm = new TornadoTensor[l];
        TornadoTensor[] ffnNorm = new TornadoTensor[l];
        TornadoTensor[] w1 = new TornadoTensor[l];
        TornadoTensor[] w2 = new TornadoTensor[l];
        TornadoTensor[] w3 = new TornadoTensor[l];
        TornadoTensor[] wq = new TornadoTensor[l];
        TornadoTensor[] wk = new TornadoTensor[l];
        TornadoTensor[] wv = new TornadoTensor[l];
        TornadoTensor[] wo = new TornadoTensor[l];
        TornadoTensor[] qNorm = new TornadoTensor[l];
        TornadoTensor[] kNorm = new TornadoTensor[l];
        TornadoTensor[] ssmQkv = new TornadoTensor[l];
        TornadoTensor[] ssmGate = new TornadoTensor[l];
        TornadoTensor[] ssmConv = new TornadoTensor[l];
        TornadoTensor[] ssmAlpha = new TornadoTensor[l];
        TornadoTensor[] ssmBeta = new TornadoTensor[l];
        TornadoTensor[] ssmDt = new TornadoTensor[l];
        TornadoTensor[] ssmA = new TornadoTensor[l];
        TornadoTensor[] ssmNorm = new TornadoTensor[l];
        TornadoTensor[] ssmOut = new TornadoTensor[l];

        for (int i = 0; i < l; i++) {
            attnNorm[i] = f32Ones(dim);
            ffnNorm[i] = f32Ones(dim);
            w1[i] = q8Matrix(rng, hidden, dim, 0.04f);
            w3[i] = q8Matrix(rng, hidden, dim, 0.04f);
            w2[i] = q8Matrix(rng, dim, hidden, 0.04f);
            if (cfg.isRecurrentLayer(i)) {
                ssmQkv[i] = q8Matrix(rng, convDim, dim, 0.04f);
                ssmGate[i] = q8Matrix(rng, valDim, dim, 0.04f);
                ssmConv[i] = f32Rand(rng, convDim * cfg.ssmConvKernel(), 0.05f);
                ssmAlpha[i] = f32Rand(rng, vHeads * dim, 0.04f);
                ssmBeta[i] = f32Rand(rng, vHeads * dim, 0.04f);
                ssmDt[i] = f32Rand(rng, vHeads, 0.1f);
                ssmA[i] = f32Neg(rng, vHeads, 0.2f);
                ssmNorm[i] = f32Ones(cfg.headValueDim());
                ssmOut[i] = q5kMatrix(rng, dim, valDim, 0.04f);
            } else {
                wq[i] = q8Matrix(rng, qGate, dim, 0.04f);
                wk[i] = q8Matrix(rng, kvDim, dim, 0.04f);
                wv[i] = q8Matrix(rng, kvDim, dim, 0.04f);
                wo[i] = q8Matrix(rng, dim, attnIn, 0.04f);
                qNorm[i] = f32Ones(cfg.headSize());
                kNorm[i] = f32Ones(cfg.headSize());
            }
        }
        int ropeHalf = cfg.ropeDimensionCount() / 2;
        FloatArray re = new FloatArray(cfg.contextLength() * ropeHalf);
        FloatArray im = new FloatArray(cfg.contextLength() * ropeHalf);
        for (int p = 0; p < cfg.contextLength(); p++) {
            for (int r = 0; r < ropeHalf; r++) {
                double theta = p * Math.pow(cfg.ropeTheta(), -2.0 * r / cfg.ropeDimensionCount());
                re.set(p * ropeHalf + r, (float) Math.cos(theta));
                im.set(p * ropeHalf + r, (float) Math.sin(theta));
            }
        }
        Qwen35TornadoWeights w =
                new Qwen35TornadoWeights(
                        l,
                        q8Matrix(rng, cfg.vocabularySize(), dim, 0.15f),
                        attnNorm,
                        ffnNorm,
                        w1,
                        w2,
                        w3,
                        f32Ones(dim),
                        q8Matrix(rng, cfg.vocabularySize(), dim, 0.08f),
                        new FP32TornadoTensor(re, Shape.of(ropeHalf, cfg.contextLength())),
                        new FP32TornadoTensor(im, Shape.of(ropeHalf, cfg.contextLength())),
                        wq,
                        wk,
                        wv,
                        wo,
                        qNorm,
                        kNorm,
                        ssmQkv,
                        ssmGate,
                        ssmConv,
                        ssmAlpha,
                        ssmBeta,
                        ssmDt,
                        ssmA,
                        ssmNorm,
                        ssmOut,
                        DataType.Q8_0);
        return new Qwen35(cfg, null, w, dummyFormat());
    }

    private static Qwen4Exp buildSyntheticQwen4(long seed) {
        int dim = 256;
        int hidden = 256;
        int shared = 256;
        int vocab = 256;
        int layers = 4;
        int fullInterval = 4;
        int heads = 2;
        int kvHeads = 1;
        int headDim = 256;
        int ropeDim = 64;
        int ssmConv = 4;
        int ssmState = 64;
        int ssmGroups = 4;
        int ssmRank = 4;
        int ssmInner = 256;
        int expertsCount = 64;
        int used = 4;
        int hc = 4;
        int lowRank = 64;
        int idxHeads = 4;
        int idxHeadDim = 64;
        int idxTopK = 384;
        int ratio = 4;
        int context = 384;

        Random rng = new Random(seed);
        Qwen35Configuration cfg =
                new Qwen35Configuration(
                                "Q8_0",
                                dim,
                                hidden,
                                layers,
                                0,
                                heads,
                                kvHeads,
                                headDim,
                                headDim,
                                fullInterval,
                                ssmConv,
                                ssmState,
                                ssmGroups,
                                ssmRank,
                                ssmInner,
                                ropeDim,
                                vocab,
                                context,
                                context,
                                1e-6f,
                                10000f)
                        .withDenseAttentionLimit(idxTopK);
        Qwen35Experts experts = new Qwen35Experts(expertsCount, used, hidden, shared);
        int[] ratios = new int[layers];
        for (int l = 0; l < layers; l++) {
            ratios[l] = (l + 1) % fullInterval == 0 ? ratio : 0;
        }
        int pleHeadDim = 32;
        Qwen4ExpHyperparameters hp =
                new Qwen4ExpHyperparameters(
                        hc,
                        lowRank,
                        idxHeads,
                        idxHeadDim,
                        idxTopK,
                        ratios,
                        1,
                        3,
                        2,
                        3,
                        0,
                        pleHeadDim,
                        new long[] {1, 3, 5, 7},
                        new long[] {0, 256, 512, 768},
                        new long[] {256, 256, 256, 256});

        int qGate = cfg.queryGateDim();
        int kvDim = cfg.kvDim();
        int attnIn = cfg.attentionOutputInputDim();
        int convDim = cfg.deltaNetConvDim();
        int valDim = cfg.deltaNetValueDim();
        int vHeads = cfg.numberOfValueHeads();
        int hcDim = hp.hcDim(dim);

        TornadoTensor[] wq = new TornadoTensor[layers];
        TornadoTensor[] wk = new TornadoTensor[layers];
        TornadoTensor[] wv = new TornadoTensor[layers];
        TornadoTensor[] wo = new TornadoTensor[layers];
        TornadoTensor[] qNorm = new TornadoTensor[layers];
        TornadoTensor[] kNorm = new TornadoTensor[layers];
        TornadoTensor[] ssmQkv = new TornadoTensor[layers];
        TornadoTensor[] ssmGate = new TornadoTensor[layers];
        TornadoTensor[] ssmConvW = new TornadoTensor[layers];
        TornadoTensor[] ssmAlpha = new TornadoTensor[layers];
        TornadoTensor[] ssmBeta = new TornadoTensor[layers];
        TornadoTensor[] ssmDt = new TornadoTensor[layers];
        TornadoTensor[] ssmA = new TornadoTensor[layers];
        TornadoTensor[] ssmNorm = new TornadoTensor[layers];
        TornadoTensor[] ssmOut = new TornadoTensor[layers];
        TornadoTensor[] router = new TornadoTensor[layers];
        TornadoTensor[] expGate = new TornadoTensor[layers];
        TornadoTensor[] expUp = new TornadoTensor[layers];
        TornadoTensor[] expDown = new TornadoTensor[layers];
        TornadoTensor[] shGate = new TornadoTensor[layers];
        TornadoTensor[] shUp = new TornadoTensor[layers];
        TornadoTensor[] shDown = new TornadoTensor[layers];
        TornadoTensor[] shRouter = new TornadoTensor[layers];
        Qwen4ExpTornadoWeights.HyperConnection[] hcAttn =
                new Qwen4ExpTornadoWeights.HyperConnection[layers];
        Qwen4ExpTornadoWeights.HyperConnection[] hcFfn =
                new Qwen4ExpTornadoWeights.HyperConnection[layers];
        Qwen4ExpTornadoWeights.Indexer[] indexer = new Qwen4ExpTornadoWeights.Indexer[layers];

        for (int l = 0; l < layers; l++) {
            if (cfg.isRecurrentLayer(l)) {
                ssmQkv[l] = q8Matrix(rng, convDim, dim, 0.04f);
                ssmGate[l] = q8Matrix(rng, valDim, dim, 0.04f);
                ssmConvW[l] = f32Rand(rng, convDim * ssmConv, 0.05f);
                ssmAlpha[l] = f32Rand(rng, vHeads * dim, 0.04f);
                ssmBeta[l] = f32Rand(rng, vHeads * dim, 0.04f);
                ssmDt[l] = f32Rand(rng, vHeads, 0.1f);
                ssmA[l] = f32Neg(rng, vHeads, 0.2f);
                ssmNorm[l] = f32Ones(cfg.headValueDim());
                ssmOut[l] = q5kMatrix(rng, dim, valDim, 0.04f);
            } else {
                wq[l] = q8Matrix(rng, qGate, dim, 0.04f);
                wk[l] = q8Matrix(rng, kvDim, dim, 0.04f);
                wv[l] = q8Matrix(rng, kvDim, dim, 0.04f);
                wo[l] = q8Matrix(rng, dim, attnIn, 0.04f);
                qNorm[l] = f32Ones(headDim);
                kNorm[l] = f32Ones(headDim);
                if (context > idxTopK) {
                    indexer[l] =
                            new Qwen4ExpTornadoWeights.Indexer(
                                    f32Rand(rng, idxHeads * idxHeadDim * dim, 0.05f),
                                    f32Rand(rng, idxHeadDim * dim, 0.05f),
                                    f32Ones(idxHeadDim),
                                    f32Ones(idxHeadDim));
                }
            }
            // Smooth distinct expert row scaling to avoid discrete top-4 router ties.
            FloatArray routerArr = new FloatArray(expertsCount * dim);
            for (int e = 0; e < expertsCount; e++) {
                float scale = 0.6f + 0.02f * e;
                for (int j = 0; j < dim; j++) {
                    routerArr.set(e * dim + j, (float) (rng.nextGaussian() * 0.02 + scale * 0.05));
                }
            }
            router[l] = new FP32TornadoTensor(routerArr, Shape.of(dim, expertsCount));
            expGate[l] = iq4XsCube(rng, expertsCount, hidden, dim);
            expUp[l] = iq4XsCube(rng, expertsCount, hidden, dim);
            expDown[l] = iq4XsCube(rng, expertsCount, dim, hidden);
            shGate[l] = q8Matrix(rng, shared, dim, 0.05f);
            shUp[l] = q8Matrix(rng, shared, dim, 0.05f);
            shDown[l] = q8Matrix(rng, dim, shared, 0.05f);
            shRouter[l] = f32Rand(rng, dim, 0.05f);
            hcAttn[l] =
                    new Qwen4ExpTornadoWeights.HyperConnection(
                            f32Ones(hcDim),
                            q8Matrix(rng, lowRank, hcDim, 0.05f),
                            q8Matrix(rng, hcDim, lowRank, 0.05f),
                            q8Matrix(rng, hc, hcDim, 0.05f));
            hcFfn[l] =
                    new Qwen4ExpTornadoWeights.HyperConnection(
                            f32Ones(hcDim),
                            q8Matrix(rng, lowRank, hcDim, 0.05f),
                            q8Matrix(rng, hcDim, lowRank, 0.05f),
                            q8Matrix(rng, hc, hcDim, 0.05f));
        }

        Qwen4ExpTornadoWeights.HyperConnection hcHead =
                new Qwen4ExpTornadoWeights.HyperConnection(
                        f32Ones(hcDim),
                        q8Matrix(rng, lowRank, hcDim, 0.05f),
                        q8Matrix(rng, hcDim, lowRank, 0.05f),
                        null);

        int pleRows = 1024;
        MemorySegment pleTableSeg =
                Arena.ofAuto().allocate((long) pleRows * pleHeadDim * Float.BYTES, 64);
        for (int i = 0; i < pleRows * pleHeadDim; i++) {
            pleTableSeg.setAtIndex(
                    ValueLayout.JAVA_FLOAT.withOrder(ByteOrder.LITTLE_ENDIAN),
                    i,
                    (float) (rng.nextGaussian() * 0.05));
        }
        Qwen4ExpTornadoWeights.Ple ple =
                new Qwen4ExpTornadoWeights.Ple(
                        q8Matrix(rng, hcDim, hp.pleEmbeddingDim(), 0.05f),
                        q8Matrix(rng, dim, hp.pleEmbeddingDim(), 0.05f),
                        f32Ones(hcDim),
                        f32Ones(hcDim),
                        f32Ones(hcDim),
                        f32Rand(rng, hp.pleConvKernel() * hcDim, 0.05f),
                        new LongIndexedTensor(pleTableSeg, DataType.F32),
                        1.0f);

        int ropeHalf = ropeDim / 2;
        FloatArray re = new FloatArray(context * ropeHalf);
        FloatArray im = new FloatArray(context * ropeHalf);
        for (int p = 0; p < context; p++) {
            for (int r = 0; r < ropeHalf; r++) {
                double theta = p * Math.pow(10000.0, -2.0 * r / ropeDim);
                re.set(p * ropeHalf + r, (float) Math.cos(theta));
                im.set(p * ropeHalf + r, (float) Math.sin(theta));
            }
        }
        Qwen35TornadoWeights base =
                new Qwen35TornadoWeights(
                        layers,
                        q8Matrix(rng, vocab, dim, 0.15f),
                        new TornadoTensor[layers],
                        new TornadoTensor[layers],
                        new TornadoTensor[layers],
                        new TornadoTensor[layers],
                        new TornadoTensor[layers],
                        f32Ones(dim),
                        q8Matrix(rng, vocab, dim, 0.08f),
                        new FP32TornadoTensor(re, Shape.of(ropeHalf, context)),
                        new FP32TornadoTensor(im, Shape.of(ropeHalf, context)),
                        wq,
                        wk,
                        wv,
                        wo,
                        qNorm,
                        kNorm,
                        ssmQkv,
                        ssmGate,
                        ssmConvW,
                        ssmAlpha,
                        ssmBeta,
                        ssmDt,
                        ssmA,
                        ssmNorm,
                        ssmOut,
                        DataType.Q8_0);
        Qwen35ExpertWeights<TornadoTensor> expW =
                new Qwen35ExpertWeights<>(
                        router, expGate, expUp, expDown, shGate, shUp, shDown, shRouter);
        Qwen35MoeTornadoWeights moeW = new Qwen35MoeTornadoWeights(base, expW);
        Qwen4ExpTornadoWeights q4W =
                new Qwen4ExpTornadoWeights(moeW, hcAttn, hcFfn, hcHead, indexer, ple, 0L);
        return new Qwen4Exp(cfg, experts, hp, null, q4W, dummyFormat());
    }

    private static ChatFormat dummyFormat() {
        return new ChatFormat() {
            @Override
            public List<Integer> encodeHeader(Message message) {
                return List.of();
            }

            @Override
            public List<Integer> encodeMessage(Message message) {
                return List.of();
            }

            @Override
            public int getBeginOfText() {
                return 1;
            }

            @Override
            public Set<Integer> getStopTokens() {
                return Set.of(2);
            }
        };
    }

    private static TornadoTensor f32Ones(int n) {
        FloatArray arr = new FloatArray(n);
        for (int i = 0; i < n; i++) {
            arr.set(i, 1.0f);
        }
        return new FP32TornadoTensor(arr, Shape.of(n));
    }

    private static TornadoTensor f32Rand(Random rng, int n, float scale) {
        FloatArray arr = new FloatArray(n);
        for (int i = 0; i < n; i++) {
            arr.set(i, (float) (rng.nextGaussian() * scale));
        }
        return new FP32TornadoTensor(arr, Shape.of(n));
    }

    private static TornadoTensor f32Neg(Random rng, int n, float scale) {
        FloatArray arr = new FloatArray(n);
        for (int i = 0; i < n; i++) {
            arr.set(i, -Math.abs((float) (rng.nextGaussian() * scale)) - 0.05f);
        }
        return new FP32TornadoTensor(arr, Shape.of(n));
    }

    private static TornadoTensor q8Matrix(Random rng, int rows, int cols, float scale) {
        int blocks = (rows * cols) / 32;
        ByteArray bytes = new ByteArray(blocks * 34);
        MemorySegment seg = bytes.getSegment();
        for (int b = 0; b < blocks; b++) {
            float[] vals = new float[32];
            float maxAbs = 0f;
            for (int i = 0; i < 32; i++) {
                vals[i] = (float) (rng.nextGaussian() * scale);
                maxAbs = Math.max(maxAbs, Math.abs(vals[i]));
            }
            float d = maxAbs / 127.0f;
            float inv = d > 0 ? 1.0f / d : 0f;
            seg.set(LE_SHORT, b * 34L, Float.floatToFloat16(d));
            for (int i = 0; i < 32; i++) {
                int q = Math.max(-127, Math.min(127, Math.round(vals[i] * inv)));
                seg.set(ValueLayout.JAVA_BYTE, b * 34L + 2 + i, (byte) q);
            }
        }
        return new Q8_0TornadoTensor(bytes, Shape.of(cols, rows));
    }

    private static TornadoTensor q5kMatrix(Random rng, int rows, int cols, float scale) {
        int blocks = (rows * cols) / 256;
        ByteArray bytes = new ByteArray(blocks * 176);
        MemorySegment seg = bytes.getSegment();
        for (int b = 0; b < blocks; b++) {
            long off = b * 176L;
            float d = scale / 128.0f;
            // Center around zero (q averages 15.5 -> d * sc * 15.5 ~= dmin * mn).
            float dmin = d * 15.5f;
            seg.set(LE_SHORT, off, Float.floatToFloat16(d));
            seg.set(LE_SHORT, off + 2, Float.floatToFloat16(dmin));
            for (int i = 4; i < 16; i++) {
                seg.set(ValueLayout.JAVA_BYTE, off + i, (byte) (rng.nextInt(8) + 4));
            }
            for (int i = 16; i < 176; i++) {
                seg.set(ValueLayout.JAVA_BYTE, off + i, (byte) rng.nextInt(256));
            }
        }
        return new Q5_KTornadoTensor(bytes, Shape.of(cols, rows));
    }

    private static TornadoTensor iq4XsCube(Random rng, int experts, int rows, int cols) {
        int blocksPerExpert = (rows * cols) / 256;
        int blocks = experts * blocksPerExpert;
        ByteArray bytes = new ByteArray(blocks * 136);
        MemorySegment seg = bytes.getSegment();
        byte[] baseQs = new byte[blocksPerExpert * 128];
        for (int i = 0; i < baseQs.length; i++) {
            baseQs[i] = (byte) rng.nextInt(256);
        }
        for (int e = 0; e < experts; e++) {
            for (int b = 0; b < blocksPerExpert; b++) {
                long off = (long) (e * blocksPerExpert + b) * 136L;
                seg.set(LE_SHORT, off, Float.floatToFloat16(0.0002f));
                seg.set(LE_SHORT, off + 2, (short) 0xAAAA);
                for (int i = 4; i < 8; i++) {
                    seg.set(ValueLayout.JAVA_BYTE, off + i, (byte) 0x22);
                }
                for (int i = 0; i < 128; i++) {
                    byte v = baseQs[b * 128 + i];
                    if ((i + e) % 32 == 0) {
                        v = (byte) rng.nextInt(256);
                    }
                    seg.set(ValueLayout.JAVA_BYTE, off + 8 + i, v);
                }
            }
        }
        return new IQ4_XSTornadoTensor(bytes, Shape.of(cols, rows, experts));
    }
}

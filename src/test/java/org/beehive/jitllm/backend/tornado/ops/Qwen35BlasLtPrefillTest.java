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
package org.beehive.jitllm.backend.tornado.ops;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Random;
import org.beehive.jitllm.backend.tornado.kernels.Fp8QuantKernels;
import org.beehive.jitllm.backend.tornado.layers.Qwen35BatchPrefillLayers;
import org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace;
import org.beehive.jitllm.backend.tornado.ops.jit.JitLayerProjections;
import org.beehive.jitllm.backend.tornado.ops.nativelib.nvidia.BlasLtDequantizingMatMul;
import org.beehive.jitllm.backend.tornado.ops.nativelib.nvidia.BlasLtLayerProjections;
import org.beehive.jitllm.backend.tornado.ops.nativelib.nvidia.BlasLtPrefillOptions;
import org.beehive.jitllm.backend.tornado.ops.nativelib.nvidia.CublasLayerProjections;
import org.beehive.jitllm.backend.tornado.plan.Qwen35MoePlanProvider;
import org.beehive.jitllm.backend.tornado.plan.Qwen35PlanProvider;
import org.beehive.jitllm.backend.tornado.plan.Qwen4ExpPlanProvider;
import org.beehive.jitllm.backend.tornado.plan.prepacking.WeightPrepacking;
import org.beehive.jitllm.backend.tornado.tensor.IQ4_XSTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q5_KTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q8_0TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.WeightAmaxScanner;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.program.op.MatMul;
import org.beehive.jitllm.program.op.OperandRef;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.backend.DeviceCapabilities;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.beehive.jitllm.runtime.tensor.TensorRole;
import org.beehive.jitllm.tensor.standard.IQ4_XSFloatTensor;
import org.beehive.jitllm.tensor.standard.Q5_KFloatTensor;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;

/**
 * Class A unit tests for PR 10: Q5_K & IQ4_XS amax scanning, extended FP8 dequantization admission
 * in {@link BlasLtDequantizingMatMul}, and {@link BlasLtLayerProjections} dispatch priority in
 * {@link WorkPlan}.
 */
public class Qwen35BlasLtPrefillTest {

    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private String prevLt;
    private String prevFp8;

    @Before
    public void saveProperties() {
        prevLt = System.getProperty(BlasLtPrefillOptions.ENABLED_PROPERTY);
        prevFp8 = System.getProperty(BlasLtPrefillOptions.FP8_PROPERTY);
    }

    @After
    public void restoreProperties() {
        restore(BlasLtPrefillOptions.ENABLED_PROPERTY, prevLt);
        restore(BlasLtPrefillOptions.FP8_PROPERTY, prevFp8);
    }

    private static void restore(String key, String value) {
        if (value == null) {
            System.clearProperty(key);
        } else {
            System.setProperty(key, value);
        }
    }

    @Test
    public void q5kAmaxUpperBoundsEveryDecodedElement() {
        Random rng = new Random(17L);
        int blocks = 8;
        int n = blocks * 256;
        ByteArray bytes = new ByteArray(blocks * 176);
        MemorySegment seg = bytes.getSegment();
        for (int b = 0; b < blocks; b++) {
            long off = b * 176L;
            float d = (float) (0.01 + rng.nextDouble() * 0.15);
            float dmin = (float) (0.01 + rng.nextDouble() * 0.12);
            seg.set(LE_SHORT, off, Float.floatToFloat16(d));
            seg.set(LE_SHORT, off + 2, Float.floatToFloat16(dmin));
            for (int i = 4; i < 176; i++) {
                seg.set(ValueLayout.JAVA_BYTE, off + i, (byte) rng.nextInt(256));
            }
        }
        Q5_KTornadoTensor device = new Q5_KTornadoTensor(bytes, Shape.of(256, blocks));
        Q5_KFloatTensor host = new Q5_KFloatTensor(n, seg);
        float bound = WeightAmaxScanner.amax(device, false);
        float actualMax = 0f;
        for (int i = 0; i < n; i++) {
            actualMax = Math.max(actualMax, Math.abs(host.getFloat(i)));
        }
        assertTrue("bound=" + bound + " actualMax=" + actualMax, bound >= actualMax - 1e-5f);
        assertTrue("bound should stay tight: " + bound + " vs " + actualMax, bound < actualMax * 3);
    }

    @Test
    public void iq4XsAmaxUpperBoundsEveryDecodedElement() {
        Random rng = new Random(31L);
        int blocks = 8;
        int n = blocks * 256;
        ByteArray bytes = new ByteArray(blocks * 136);
        MemorySegment seg = bytes.getSegment();
        for (int b = 0; b < blocks; b++) {
            long off = b * 136L;
            float d = (float) (0.005 + rng.nextDouble() * 0.08);
            seg.set(LE_SHORT, off, Float.floatToFloat16(d));
            seg.set(LE_SHORT, off + 2, (short) rng.nextInt(65536));
            for (int i = 4; i < 136; i++) {
                seg.set(ValueLayout.JAVA_BYTE, off + i, (byte) rng.nextInt(256));
            }
        }
        IQ4_XSTornadoTensor device = new IQ4_XSTornadoTensor(bytes, Shape.of(256, blocks));
        IQ4_XSFloatTensor host = new IQ4_XSFloatTensor(n, seg);
        float bound = WeightAmaxScanner.amax(device, false);
        float actualMax = 0f;
        for (int i = 0; i < n; i++) {
            actualMax = Math.max(actualMax, Math.abs(host.getFloat(i)));
        }
        assertTrue("bound=" + bound + " actualMax=" + actualMax, bound >= actualMax - 1e-5f);
        assertTrue("bound should stay tight: " + bound + " vs " + actualMax, bound < actualMax * 3);
    }

    @Test
    public void blasLtDequantizingMatMulAdmitsQ5kQ8_0AndIq4XsWithBlockAlignment() {
        BlasLtDequantizingMatMul impl = new BlasLtDequantizingMatMul();
        ExecutionPolicy noNative =
                ExecutionPolicy.builder()
                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(256)
                        .nativeLibraries(false)
                        .build();
        Target disabled =
                new Target(
                        noNative,
                        DeviceCapabilities.of(
                                DeviceCapability.TENSOR_CORE_MMA,
                                DeviceCapability.FP8_MATRIX_CORES));

        for (DataType dt : List.of(DataType.Q5_K, DataType.Q8_0, DataType.IQ4_XS)) {
            Step valid = singleStep(dt, 256, 512, 256);
            assertFalse("nativeLibraries=false must reject " + dt, impl.accepts(valid, disabled));
            // Verify misaligned K is rejected even when native libraries are enabled.
            Step misaligned = singleStep(dt, 256, 256, dt == DataType.Q8_0 ? 16 : 128);
            ExecutionPolicy nativeOn =
                    ExecutionPolicy.builder()
                            .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                            .prefillBatchSize(256)
                            .nativeLibraries(true)
                            .build();
            Target withNative =
                    new Target(
                            nativeOn,
                            DeviceCapabilities.of(
                                    DeviceCapability.TENSOR_CORE_MMA,
                                    DeviceCapability.FP8_MATRIX_CORES));
            System.setProperty(BlasLtPrefillOptions.FP8_PROPERTY, "true");
            assertFalse(
                    "misaligned K must be rejected for " + dt,
                    impl.accepts(misaligned, withNative));
        }
    }

    @Test
    public void blasLtLayerProjectionsFallsBackToJitWhenNativeLibrariesOff() {
        LayerProjections.Tasks tasks =
                new LayerProjections.Tasks() {
                    @Override
                    public boolean cublasForm(Step step) {
                        return true;
                    }

                    @Override
                    public boolean blasLtForm(Step step, boolean fp8) {
                        return true;
                    }

                    @Override
                    public void project(
                            TaskGraph graph, Step step, Operands operands, boolean cublas) {}
                };

        Region region =
                new Region(
                        0,
                        "attn_q_proj",
                        256,
                        List.of(
                                new MatMul(
                                        new OperandRef.Weight("attn_q", TensorRole.ATTENTION_QUERY),
                                        new OperandRef.Activation("normed"),
                                        new OperandRef.Activation("out"),
                                        2048,
                                        2048,
                                        256,
                                        DataType.Q8_0)));
        ExecutionPolicy noNative =
                ExecutionPolicy.builder()
                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(256)
                        .nativeLibraries(false)
                        .build();
        Target target =
                new Target(
                        noNative,
                        DeviceCapabilities.of(
                                DeviceCapability.TENSOR_CORE_MMA,
                                DeviceCapability.FP8_MATRIX_CORES));

        WorkPlan plan =
                WorkPlan.of(
                        null,
                        List.of(region),
                        List.of(
                                new BlasLtLayerProjections(tasks, true),
                                new BlasLtLayerProjections(tasks, false),
                                new CublasLayerProjections(tasks),
                                new JitLayerProjections(tasks)),
                        target,
                        new KernelContext(),
                        WeightPrepacking.NONE);
        assertFalse(plan.runs(region, BlasLtLayerProjections.LIBRARY_FP8));
        assertFalse(plan.runs(region, BlasLtLayerProjections.LIBRARY_FP16));
        assertFalse(plan.runs(region, "cuBLAS"));
        assertEquals("none", plan.libraries());
    }

    @Test
    public void q8_0AmaxMatchesHeaderBoundAndFp8EncodingRoundTrips() {
        ByteArray bytes = new ByteArray(34);
        MemorySegment seg = bytes.getSegment();
        float d = 0.05f;
        seg.set(LE_SHORT, 0, Float.floatToFloat16(d));
        for (int i = 0; i < 32; i++) {
            seg.set(ValueLayout.JAVA_BYTE, 2 + i, (byte) (i - 16));
        }
        Q8_0TornadoTensor t = new Q8_0TornadoTensor(bytes, Shape.of(32, 1));
        float amax = WeightAmaxScanner.amax(t, false);
        assertEquals(128.0f * Float.float16ToFloat(Float.floatToFloat16(d)), amax, 1e-5f);
        int packed = Fp8QuantKernels.pack4Fp8(0.0f, 1.0f, -2.0f, 448.0f);
        assertEquals(0x00, packed & 0xFF);
        assertEquals(Fp8QuantKernels.floatToFp8E4M3(1.0f) & 0xFF, (packed >>> 8) & 0xFF);
        assertEquals(Fp8QuantKernels.floatToFp8E4M3(-2.0f) & 0xFF, (packed >>> 16) & 0xFF);
        assertEquals(0x7E, (packed >>> 24) & 0xFF);
    }

    @Test
    public void nativeLibraryWeightsAndRuntimeAdmissionGateBlasLtOnlyTypes() {
        Qwen35PlanProvider provider = new Qwen35PlanProvider();
        // Static declaration is backend-only (no GPU probes): HIP exposes BLASLt types; CUDA
        // exposes Q8_0/F16 by default and BLASLt types when FP8 is enabled.
        System.clearProperty(BlasLtPrefillOptions.FP8_PROPERTY);
        assertTrue(provider.nativeLibraryWeights(BackendId.HIP).contains(DataType.Q4_K));
        assertTrue(provider.nativeLibraryWeights(BackendId.HIP).contains(DataType.IQ4_XS));
        assertFalse(provider.nativeLibraryWeights(BackendId.CUDA).contains(DataType.Q4_K));
        assertTrue(provider.nativeLibraryWeights(BackendId.CUDA).contains(DataType.Q8_0));
        assertTrue(provider.nativeLibraryWeights(BackendId.METAL).isEmpty());
        System.setProperty(BlasLtPrefillOptions.FP8_PROPERTY, "true");
        assertTrue(provider.nativeLibraryWeights(BackendId.CUDA).contains(DataType.Q4_K));

        // Runtime admission: Ampere (CUDA, INT8 MMA, no FP8 cores) with fp8=true refuses Q4_K,
        // while admitting Q8_0 and F16 via cuBLAS fallback.
        assertTrue(
                Qwen35PlanProvider.nativeLibraryRuntimeUnsupportedFor(
                                BackendId.CUDA,
                                DataType.Q4_K,
                                256,
                                true,
                                true,
                                true,
                                false,
                                true,
                                false,
                                true)
                        .isPresent());
        assertTrue(
                Qwen35PlanProvider.nativeLibraryRuntimeUnsupportedFor(
                                BackendId.CUDA,
                                DataType.Q8_0,
                                256,
                                true,
                                true,
                                true,
                                false,
                                true,
                                false,
                                true)
                        .isEmpty());

        // Ada/Hopper (CUDA, INT8 MMA, FP8 cores + fp8BlasLt) admits Q4_K / IQ4_XS at batch % 16,
        // and refuses non-multiple-of-16 batch widths or disabled tensor cores.
        assertTrue(
                Qwen35PlanProvider.nativeLibraryRuntimeUnsupportedFor(
                                BackendId.CUDA,
                                DataType.Q4_K,
                                256,
                                true,
                                true,
                                true,
                                true,
                                true,
                                true,
                                true)
                        .isEmpty());
        assertTrue(
                Qwen35PlanProvider.nativeLibraryRuntimeUnsupportedFor(
                                BackendId.CUDA,
                                DataType.IQ4_XS,
                                10,
                                true,
                                true,
                                true,
                                true,
                                true,
                                true,
                                true)
                        .isPresent());
        assertTrue(
                Qwen35PlanProvider.nativeLibraryRuntimeUnsupportedFor(
                                BackendId.CUDA,
                                DataType.Q4_K,
                                256,
                                false,
                                true,
                                true,
                                true,
                                true,
                                true,
                                true)
                        .isPresent());

        // HIP without hipBLASLt (or with blasLt=false) refuses Q4_K and admits Q8_0 via hipBLAS.
        assertTrue(
                Qwen35PlanProvider.nativeLibraryRuntimeUnsupportedFor(
                                BackendId.HIP,
                                DataType.Q4_K,
                                256,
                                true,
                                false,
                                false,
                                true,
                                true,
                                true,
                                false)
                        .isPresent());
        assertTrue(
                Qwen35PlanProvider.nativeLibraryRuntimeUnsupportedFor(
                                BackendId.HIP,
                                DataType.Q8_0,
                                256,
                                true,
                                false,
                                false,
                                true,
                                true,
                                true,
                                false)
                        .isEmpty());

        // HIP with hipBLASLt FP16 admits Q4_K / IQ4_XS at dequantGemmWidth (128/256) and refuses
        // non-dequantGemmWidth (64) when FP8 is off.
        assertTrue(
                Qwen35PlanProvider.nativeLibraryRuntimeUnsupportedFor(
                                BackendId.HIP,
                                DataType.IQ4_XS,
                                128,
                                true,
                                true,
                                false,
                                false,
                                true,
                                false,
                                false)
                        .isEmpty());
        assertTrue(
                Qwen35PlanProvider.nativeLibraryRuntimeUnsupportedFor(
                                BackendId.HIP,
                                DataType.Q4_K,
                                64,
                                true,
                                true,
                                false,
                                false,
                                true,
                                false,
                                false)
                        .isPresent());
    }

    @Test
    public void blasLtPrefillWorkspaceAccountsForDenseAndMoeScratchWithoutResidentCopies() {
        Qwen35Configuration cfg =
                new Qwen35Configuration(
                        "Q8_0", 2048, 8192, 4, 0, 16, 2, 256, 256, 4, 4, 128, 16, 32, 4096, 64,
                        248320, 4096, 4096, 1e-6f, 10000000f);
        BatchPrefillWorkspace denseFp16 =
                Qwen35PlanProvider.blasLtPrefillWorkspace(cfg, 256, true, false, false);
        BatchPrefillWorkspace denseF16InPlace =
                Qwen35PlanProvider.blasLtPrefillWorkspace(cfg, 256, true, false, true);
        BatchPrefillWorkspace denseFp8 =
                Qwen35PlanProvider.blasLtPrefillWorkspace(cfg, 256, true, true, false);
        BatchPrefillWorkspace denseFp8FromF16 =
                Qwen35PlanProvider.blasLtPrefillWorkspace(cfg, 256, true, true, true);
        BatchPrefillWorkspace moeFp16 =
                Qwen35PlanProvider.blasLtPrefillWorkspace(cfg, 256, false, false, false);

        assertEquals(
                "BLASLt displaces resident FP16 projection copies",
                denseFp16.bytes(false),
                denseFp16.bytes(true));
        assertEquals(moeFp16.bytes(false), moeFp16.bytes(true));
        assertTrue(
                "FP16 scratch must exceed 32 MiB library workspace",
                denseFp16.bytes(true) > (32L << 20));
        assertTrue(
                "FP16 BLASLt reading F16 weights in place omits weight decode buffer",
                denseF16InPlace.bytes(true) < denseFp16.bytes(true));
        assertEquals(
                "FP8 BLASLt always quantizes weights into FP8 scratch even for F16 weights",
                denseFp8.bytes(true),
                denseFp8FromF16.bytes(true));
        assertTrue(
                "FP8 scratch must be strictly smaller than quantized FP16 scratch",
                denseFp8.bytes(true) < denseFp16.bytes(true));
        assertTrue(
                "Dense FFN widest weight/activation must be >= MoE trunk",
                denseFp16.bytes(true) >= moeFp16.bytes(true));
        assertTrue(
                "MoE trunk Q8 fragment fallback excludes dense FFN matrices",
                Qwen35MoePlanProvider.trunkQ8FragmentWeights(cfg) < cfg.projectionWeights());

        // Q8_0 cuBLAS/hipBLAS fallback accounts for wrapDequantScratchF32 on HIP (widest trunk
        // projection) and CUDA (untiled ssm_alpha/beta at 128-aligned widths, widest trunk at 64).
        Qwen35Configuration wideDenseCfg =
                new Qwen35Configuration(
                        "Q8_0", 2048, 16384, 4, 0, 16, 2, 256, 256, 4, 4, 128, 16, 32, 4096, 64,
                        248320, 4096, 4096, 1e-6f, 10000000f);
        long hipDenseF32 =
                Qwen35PlanProvider.q8CublasFallbackScratchBytes(wideDenseCfg, 64, true, false);
        long hipMoeF32 =
                Qwen35PlanProvider.q8CublasFallbackScratchBytes(wideDenseCfg, 64, false, false);
        long cudaTiledF32 =
                Qwen35PlanProvider.q8CublasFallbackScratchBytes(wideDenseCfg, 128, true, true);
        assertEquals(
                (long) wideDenseCfg.hiddenDim() * wideDenseCfg.dim() * Float.BYTES, hipDenseF32);
        assertTrue(hipMoeF32 > 0L && hipMoeF32 < hipDenseF32);
        assertEquals(
                (long) wideDenseCfg.numberOfValueHeads() * wideDenseCfg.dim() * Float.BYTES,
                cudaTiledF32);

        // Provider nativeLibraryWeights are intersected with each provider's supportedDataTypes().
        Qwen35MoePlanProvider moeProvider = new Qwen35MoePlanProvider();
        assertEquals(
                java.util.Set.of(DataType.Q8_0), moeProvider.nativeLibraryWeights(BackendId.HIP));
        Qwen4ExpPlanProvider q4Provider = new Qwen4ExpPlanProvider();
        assertFalse(q4Provider.nativeLibraryWeights(BackendId.HIP).contains(DataType.F16));
        assertFalse(q4Provider.nativeLibraryWeights(BackendId.HIP).contains(DataType.Q4_0));
        assertTrue(q4Provider.nativeLibraryWeights(BackendId.HIP).contains(DataType.Q8_0));
        assertTrue(q4Provider.nativeLibraryWeights(BackendId.HIP).contains(DataType.IQ4_XS));

        // F16 cuBLAS/hipBLAS fallback refuses when tensorCores=false.
        assertTrue(
                Qwen35PlanProvider.nativeLibraryRuntimeUnsupportedFor(
                                BackendId.HIP,
                                DataType.F16,
                                256,
                                false,
                                true,
                                false,
                                false,
                                true,
                                false,
                                false)
                        .isPresent());

        // HIP diagnostics translate cuBLAS/cuBLASLt names to hipBLAS/hipBLASLt.
        assertEquals(
                "hipBLASLt-FP8, hipBLASLt-FP16",
                Qwen35BatchPrefillLayers.displayNativeLibraries(
                        "cuBLASLt-FP8, cuBLASLt-FP16", true));
        assertEquals("hipBLAS", Qwen35BatchPrefillLayers.displayNativeLibraries("cuBLAS", true));
        assertEquals(
                "cuBLASLt-FP8",
                Qwen35BatchPrefillLayers.displayNativeLibraries("cuBLASLt-FP8", false));
    }

    private static Step singleStep(DataType dt, int batch, int rows, int cols) {
        MatMul m =
                new MatMul(
                        new OperandRef.Weight("w", TensorRole.ATTENTION_QUERY),
                        new OperandRef.Activation("x"),
                        new OperandRef.Activation("y"),
                        rows,
                        cols,
                        batch,
                        dt);
        return new Step(0, batch, LayerProjections.PROJECTION, List.of(m));
    }
}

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
import org.beehive.jitllm.backend.tornado.kernels.Fp8QuantKernels;
import org.beehive.jitllm.backend.tornado.ops.nativelib.nvidia.BlasLtDequantizingMatMul;
import org.beehive.jitllm.backend.tornado.ops.nativelib.nvidia.BlasLtPrefillOptions;
import org.beehive.jitllm.backend.tornado.tensor.FP16TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q4_0TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q4_1TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q4_KTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q6_KTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q8_0TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.WeightAmaxScanner;
import org.beehive.jitllm.program.op.MatMul;
import org.beehive.jitllm.program.op.OperandRef;
import org.beehive.jitllm.runtime.backend.DeviceCapabilities;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.beehive.jitllm.runtime.tensor.TensorRole;
import org.junit.Test;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/**
 * Class A tests for the generalized cuBLASLt/hipBLASLt FP8 prefill stack in {@code
 * backend.tornado.ops}: {@link DeviceCapability#FP8_MATRIX_CORES} gating, {@link
 * BlasLtPrefillOptions} precedence, {@link BlasLtDequantizingMatMul} step admission and workspace
 * sizing, {@link Fp8QuantKernels} IEEE ties-to-even encoding, and {@link WeightAmaxScanner} across
 * quantized weight types.
 */
public class BlasLtOpsTest {

    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    @Test
    public void blasLtPrefillOptionsPreferNeutralPropertiesAndFallBackToLegacy() {
        String prevNeutral = System.getProperty(BlasLtPrefillOptions.ENABLED_PROPERTY);
        String prevLegacy = System.getProperty(BlasLtPrefillOptions.LEGACY_MUSE_ENABLED_PROPERTY);
        String prevFp8 = System.getProperty(BlasLtPrefillOptions.FP8_PROPERTY);
        String prevLegacyFp8 = System.getProperty(BlasLtPrefillOptions.LEGACY_MUSE_FP8_PROPERTY);
        try {
            System.clearProperty(BlasLtPrefillOptions.ENABLED_PROPERTY);
            System.clearProperty(BlasLtPrefillOptions.LEGACY_MUSE_ENABLED_PROPERTY);
            System.clearProperty(BlasLtPrefillOptions.FP8_PROPERTY);
            System.clearProperty(BlasLtPrefillOptions.LEGACY_MUSE_FP8_PROPERTY);
            assertTrue(BlasLtPrefillOptions.enabled());
            assertFalse(BlasLtPrefillOptions.fp8Enabled());

            // Legacy alias works when neutral property is unset.
            System.setProperty(BlasLtPrefillOptions.LEGACY_MUSE_ENABLED_PROPERTY, "false");
            System.setProperty(BlasLtPrefillOptions.LEGACY_MUSE_FP8_PROPERTY, "true");
            assertFalse(BlasLtPrefillOptions.enabled());
            assertTrue(BlasLtPrefillOptions.fp8Enabled());

            // Neutral property takes precedence over legacy alias.
            System.setProperty(BlasLtPrefillOptions.ENABLED_PROPERTY, "true");
            System.setProperty(BlasLtPrefillOptions.FP8_PROPERTY, "false");
            assertTrue(BlasLtPrefillOptions.enabled());
            assertFalse(BlasLtPrefillOptions.fp8Enabled());
        } finally {
            restore(BlasLtPrefillOptions.ENABLED_PROPERTY, prevNeutral);
            restore(BlasLtPrefillOptions.LEGACY_MUSE_ENABLED_PROPERTY, prevLegacy);
            restore(BlasLtPrefillOptions.FP8_PROPERTY, prevFp8);
            restore(BlasLtPrefillOptions.LEGACY_MUSE_FP8_PROPERTY, prevLegacyFp8);
        }
    }

    @Test
    public void fp8CapabilityGateRejectsDevicesWithoutFp8MatrixCores() {
        String prevFp8 = System.getProperty(BlasLtPrefillOptions.FP8_PROPERTY);
        try {
            System.setProperty(BlasLtPrefillOptions.FP8_PROPERTY, "true");
            ExecutionPolicy nativePolicy =
                    ExecutionPolicy.builder()
                            .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                            .prefillBatchSize(256)
                            .nativeLibraries(true)
                            .build();
            // Ampere / RDNA3 / CDNA3: tensor cores present, FP8_MATRIX_CORES absent.
            Target noFp8 =
                    new Target(
                            nativePolicy, DeviceCapabilities.of(DeviceCapability.TENSOR_CORE_MMA));
            assertFalse(noFp8.fp8BlasLt());

            BlasLtDequantizingMatMul impl = new BlasLtDequantizingMatMul();
            MatMul proj =
                    new MatMul(
                            new OperandRef.Weight("wq", TensorRole.ATTENTION_QUERY),
                            new OperandRef.Activation("x"),
                            new OperandRef.Activation("q"),
                            1024,
                            1024,
                            256,
                            DataType.Q4_K);
            Step step = new Step(0, 256, TensorCoreSteps.PROJECTION, List.of(proj));
            assertFalse(
                    "must reject FP8 BLASLt when FP8_MATRIX_CORES is absent",
                    impl.accepts(step, noFp8));
        } finally {
            restore(BlasLtPrefillOptions.FP8_PROPERTY, prevFp8);
        }
    }

    @Test
    public void blasLtDequantizingMatMulWorkspaceSizesFp8ScratchCorrectly() {
        BlasLtDequantizingMatMul impl = new BlasLtDequantizingMatMul();
        MatMul q =
                new MatMul(
                        new OperandRef.Weight("wq", TensorRole.ATTENTION_QUERY),
                        new OperandRef.Activation("x"),
                        new OperandRef.Activation("qkv"),
                        2048,
                        1024,
                        256,
                        DataType.Q4_K);
        MatMul k =
                new MatMul(
                        new OperandRef.Weight("wk", TensorRole.ATTENTION_KEY),
                        new OperandRef.Activation("x"),
                        new OperandRef.Activation("qkv"),
                        512,
                        1024,
                        256,
                        DataType.Q4_K);
        MatMul v =
                new MatMul(
                        new OperandRef.Weight("wv", TensorRole.ATTENTION_VALUE),
                        new OperandRef.Activation("x"),
                        new OperandRef.Activation("qkv"),
                        512,
                        1024,
                        256,
                        DataType.Q4_K);
        Step qkvStep = new Step(0, 256, TensorCoreSteps.QKV, List.of(q, k, v));
        Target target =
                new Target(
                        ExecutionPolicy.builder().nativeLibraries(true).build(),
                        DeviceCapabilities.of(
                                DeviceCapability.TENSOR_CORE_MMA,
                                DeviceCapability.FP8_MATRIX_CORES));

        long bytes = impl.needs(List.of(qkvStep), target).bytes(false);
        long expectedWeights = 3072L * 1024L; // 1 byte/element FP8
        long expectedAct = 256L * 1024L; // 1 byte/element FP8
        long expectedRowScale = 256L * Float.BYTES;
        long expectedOut16 = 256L * 3072L * Short.BYTES;
        long expectedWorkspace = 32L << 20;
        assertEquals(
                expectedWeights
                        + expectedAct
                        + expectedRowScale
                        + expectedOut16
                        + expectedWorkspace,
                bytes);
    }

    @Test
    public void weightAmaxScannerComputesTightBoundsAcrossQuantTypes() {
        // Q4_0: 1 block (18 bytes), d = 0.5 -> bound = 8 * 0.5 = 4.0.
        ByteArray q40 = new ByteArray(18);
        q40.getSegment().set(LE_SHORT, 0L, Float.floatToFloat16(0.5f));
        assertEquals(
                4.0f,
                WeightAmaxScanner.amax(new Q4_0TornadoTensor(q40, Shape.of(32)), false),
                1e-5f);

        // Q4_1: 1 block (20 bytes), d = 0.25, m = -1.0 -> max(|-1.0|, |15*0.25 - 1.0|) = 2.75.
        ByteArray q41 = new ByteArray(20);
        q41.getSegment().set(LE_SHORT, 0L, Float.floatToFloat16(0.25f));
        q41.getSegment().set(LE_SHORT, 2L, Float.floatToFloat16(-1.0f));
        assertEquals(
                2.75f,
                WeightAmaxScanner.amax(new Q4_1TornadoTensor(q41, Shape.of(32)), false),
                1e-5f);

        // Q6_K: 1 block (210 bytes), d = 0.125, max(|scale|) = 10 -> bound = 32 * 0.125 * 10 =
        // 40.0.
        ByteArray q6k = new ByteArray(210);
        MemorySegment q6Seg = q6k.getSegment();
        q6Seg.set(LE_SHORT, 208L, Float.floatToFloat16(0.125f));
        q6Seg.set(ValueLayout.JAVA_BYTE, 195L, (byte) -10);
        assertEquals(
                40.0f,
                WeightAmaxScanner.amax(new Q6_KTornadoTensor(q6k, Shape.of(256)), false),
                1e-4f);

        // Q8_0: 1 block (34 bytes), d = 0.0625 -> bound = 128 * 0.0625 = 8.0.
        ByteArray q80 = new ByteArray(34);
        q80.getSegment().set(LE_SHORT, 0L, Float.floatToFloat16(0.0625f));
        assertEquals(
                8.0f,
                WeightAmaxScanner.amax(new Q8_0TornadoTensor(q80, Shape.of(32)), false),
                1e-5f);

        // F16: exact max(|w|).
        HalfFloatArray f16Arr = new HalfFloatArray(3);
        f16Arr.set(0, new HalfFloat(-3.5f));
        f16Arr.set(1, new HalfFloat(1.25f));
        f16Arr.set(2, new HalfFloat(2.0f));
        var f16 = new FP16TornadoTensor(f16Arr, Shape.of(3));
        assertEquals(3.5f, WeightAmaxScanner.amax(f16, false), 1e-3f);

        // Q4_K zero block -> 0.0f.
        assertEquals(
                0.0f,
                WeightAmaxScanner.amax(
                        new Q4_KTornadoTensor(new ByteArray(144), Shape.of(256)), false),
                0.0f);
    }

    @Test
    public void fp8QuantKernelsRoundTiesToEvenAndClampOverflow() {
        assertEquals((byte) 0x7E, Fp8QuantKernels.floatToFp8E4M3(Float.POSITIVE_INFINITY));
        assertEquals((byte) 0xFE, Fp8QuantKernels.floatToFp8E4M3(Float.NEGATIVE_INFINITY));
        assertEquals((byte) 0x7E, Fp8QuantKernels.floatToFp8E4M3(500.0f));
        assertEquals((byte) 0x00, Fp8QuantKernels.floatToFp8E4M3(0.5f / 512.0f));
        assertEquals((byte) 0x02, Fp8QuantKernels.floatToFp8E4M3(1.5f / 512.0f));
        assertEquals((byte) 0x02, Fp8QuantKernels.floatToFp8E4M3(2.5f / 512.0f));
        assertEquals((byte) 0x08, Fp8QuantKernels.floatToFp8E4M3(7.5f / 512.0f));
    }

    private static void restore(String key, String value) {
        if (value == null) {
            System.clearProperty(key);
        } else {
            System.setProperty(key, value);
        }
    }
}

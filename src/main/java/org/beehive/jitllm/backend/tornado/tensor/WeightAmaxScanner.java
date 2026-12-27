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
package org.beehive.jitllm.backend.tornado.tensor;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import org.beehive.jitllm.backend.tornado.kernels.Fp8QuantKernels;

/**
 * Computes tight, guaranteed upper bounds on {@code max(|w|)} for quantized and FP16 device weight
 * tensors without materializing full FP32 weights, plus the overflow-safe GEMM {@code alpha} factor
 * that guarantees every FP16 BLASLt output element stays strictly below the FP16 maximum (65,504).
 */
public final class WeightAmaxScanner {

    /** Upper bound on every FP16 GEMM output element (strictly below FP16 max 65,504). */
    public static final float FP16_SAFE_DOT_BOUND = 32768.0f;

    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfInt LE_INT =
            ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private WeightAmaxScanner() {}

    /**
     * GEMM {@code alpha} that guarantees every FP16 output element satisfies {@code |out| <=
     * FP16_SAFE_DOT_BOUND} (32,768 < 65,504).
     *
     * <p>For FP16 activations bounded in {@code [-1, 1]} and weights bounded by {@code amaxW}, the
     * dot product of length {@code k} is bounded by {@code k * amaxW}. For OCP FP8 E4M3FN
     * activations and weights each scaled into {@code [-448, 448]}, the dot product is bounded by
     * {@code 448^2 * k}.
     */
    public static float safeGemmAlpha(float amaxW, int k, boolean fp8) {
        float kBound = Math.max(1.0f, k / FP16_SAFE_DOT_BOUND);
        if (fp8) {
            return 1.0f / (Fp8QuantKernels.FP8_E4M3_MAX * Fp8QuantKernels.FP8_E4M3_MAX * kBound);
        }
        return 1.0f / (Math.max(amaxW, 1e-6f) * kBound);
    }

    /** Tight upper bound on {@code max(|w|)} across supported quantized and FP16 tensor layouts. */
    public static float amax(TornadoTensor tensor, boolean prepacked) {
        if (prepacked) {
            return q4_0PackedAmax(tensor);
        }
        return switch (tensor.dataType()) {
            case Q4_K -> q4kAmax(tensor);
            case Q5_K -> q5kAmax(tensor);
            case Q4_0 -> q4_0Amax(tensor);
            case Q4_1 -> q4_1Amax(tensor);
            case Q6_K -> q6kAmax(tensor);
            case Q8_0 -> q8_0Amax(tensor);
            case IQ4_XS -> iq4XsAmax(tensor);
            case F16 -> f16Amax(tensor);
            default ->
                    throw new UnsupportedOperationException(
                            "WeightAmaxScanner does not support " + tensor.dataType());
        };
    }

    /** Tight header-only upper bound on {@code max(|w|)} of a Q4_K tensor. */
    public static float q4kAmax(TornadoTensor tensor) {
        MemorySegment seg = tensor.asByteArray().getSegment();
        long blocks = seg.byteSize() / 144L;
        float maxAbs = 0.0f;
        for (long b = 0; b < blocks; b++) {
            long off = b * 144L;
            float d = Float.float16ToFloat(seg.get(LE_SHORT, off));
            float dmin = Float.float16ToFloat(seg.get(LE_SHORT, off + 2));
            int a = seg.get(LE_INT, off + 4);
            int bv = seg.get(LE_INT, off + 8);
            int c = seg.get(LE_INT, off + 12);
            for (int j = 0; j < 4; j++) {
                int sh = j * 8;
                int sc = (a >>> sh) & 63;
                int mn = (bv >>> sh) & 63;
                float o = dmin * mn;
                float hi = Math.abs(15.0f * d * sc - o);
                maxAbs = Math.max(maxAbs, Math.max(Math.abs(o), hi));
            }
            for (int j = 0; j < 4; j++) {
                int sh = j * 8;
                int lo = (c >>> sh) & 0xFF;
                int sc = (lo & 0xF) | ((((a >>> sh) & 0xFF) >>> 6) << 4);
                int mn = (lo >>> 4) | ((((bv >>> sh) & 0xFF) >>> 6) << 4);
                float o = dmin * mn;
                float hi = Math.abs(15.0f * d * sc - o);
                maxAbs = Math.max(maxAbs, Math.max(Math.abs(o), hi));
            }
        }
        return maxAbs;
    }

    /** Header-only upper bound on {@code max(|w|)} of a Q4_0 tensor ({@code |q - 8| <= 8}). */
    public static float q4_0Amax(TornadoTensor tensor) {
        MemorySegment seg = tensor.asByteArray().getSegment();
        long blocks = seg.byteSize() / 18L;
        float maxAbs = 0.0f;
        for (long b = 0; b < blocks; b++) {
            float d = Math.abs(Float.float16ToFloat(seg.get(LE_SHORT, b * 18L)));
            maxAbs = Math.max(maxAbs, 8.0f * d);
        }
        return maxAbs;
    }

    /** Header-only upper bound on {@code max(|w|)} of a prepacked Q4_0 tiled tensor. */
    public static float q4_0PackedAmax(TornadoTensor tensor) {
        MemorySegment seg = tensor.asByteArray().getSegment();
        long tiles = seg.byteSize() / 4608L;
        float maxAbs = 0.0f;
        for (long t = 0; t < tiles; t++) {
            long scalesBase = t * 4608L + 4096L;
            for (int i = 0; i < 256; i++) {
                float d = Math.abs(Float.float16ToFloat(seg.get(LE_SHORT, scalesBase + i * 2L)));
                maxAbs = Math.max(maxAbs, 8.0f * d);
            }
        }
        return maxAbs;
    }

    /**
     * Header-only upper bound on {@code max(|w|)} of a Q4_1 tensor ({@code d * q + m}, q in 0..15).
     */
    public static float q4_1Amax(TornadoTensor tensor) {
        MemorySegment seg = tensor.asByteArray().getSegment();
        long blocks = seg.byteSize() / 20L;
        float maxAbs = 0.0f;
        for (long b = 0; b < blocks; b++) {
            long off = b * 20L;
            float d = Float.float16ToFloat(seg.get(LE_SHORT, off));
            float m = Float.float16ToFloat(seg.get(LE_SHORT, off + 2));
            maxAbs = Math.max(maxAbs, Math.max(Math.abs(m), Math.abs(15.0f * d + m)));
        }
        return maxAbs;
    }

    /** Header-only upper bound on {@code max(|w|)} of a Q6_K tensor ({@code |q - 32| <= 32}). */
    public static float q6kAmax(TornadoTensor tensor) {
        MemorySegment seg = tensor.asByteArray().getSegment();
        long blocks = seg.byteSize() / 210L;
        float maxAbs = 0.0f;
        for (long b = 0; b < blocks; b++) {
            long off = b * 210L;
            float d = Math.abs(Float.float16ToFloat(seg.get(LE_SHORT, off + 208L)));
            int maxScale = 0;
            for (int s = 0; s < 16; s++) {
                int sc = Math.abs((int) seg.get(ValueLayout.JAVA_BYTE, off + 192L + s));
                if (sc > maxScale) {
                    maxScale = sc;
                }
            }
            maxAbs = Math.max(maxAbs, 32.0f * d * maxScale);
        }
        return maxAbs;
    }

    /** Tight header-only upper bound on {@code max(|w|)} of a Q5_K tensor ({@code q in 0..31}). */
    public static float q5kAmax(TornadoTensor tensor) {
        MemorySegment seg = tensor.asByteArray().getSegment();
        long blocks = seg.byteSize() / 176L;
        float maxAbs = 0.0f;
        for (long b = 0; b < blocks; b++) {
            long off = b * 176L;
            float d = Float.float16ToFloat(seg.get(LE_SHORT, off));
            float dmin = Float.float16ToFloat(seg.get(LE_SHORT, off + 2));
            int a = seg.get(LE_INT, off + 4);
            int bv = seg.get(LE_INT, off + 8);
            int c = seg.get(LE_INT, off + 12);
            for (int j = 0; j < 4; j++) {
                int sh = j * 8;
                int sc = (a >>> sh) & 63;
                int mn = (bv >>> sh) & 63;
                float o = dmin * mn;
                float hi = Math.abs(31.0f * d * sc - o);
                maxAbs = Math.max(maxAbs, Math.max(Math.abs(o), hi));
            }
            for (int j = 0; j < 4; j++) {
                int sh = j * 8;
                int lo = (c >>> sh) & 0xFF;
                int sc = (lo & 0xF) | ((((a >>> sh) & 0xFF) >>> 6) << 4);
                int mn = (lo >>> 4) | ((((bv >>> sh) & 0xFF) >>> 6) << 4);
                float o = dmin * mn;
                float hi = Math.abs(31.0f * d * sc - o);
                maxAbs = Math.max(maxAbs, Math.max(Math.abs(o), hi));
            }
        }
        return maxAbs;
    }

    /**
     * Tight header-only upper bound on {@code max(|w|)} of an IQ4_XS tensor ({@code |kvalue| <=
     * 127}).
     */
    public static float iq4XsAmax(TornadoTensor tensor) {
        MemorySegment seg = tensor.asByteArray().getSegment();
        long blocks = seg.byteSize() / 136L;
        float maxAbs = 0.0f;
        for (long b = 0; b < blocks; b++) {
            long off = b * 136L;
            float d = Math.abs(Float.float16ToFloat(seg.get(LE_SHORT, off)));
            int scalesH = seg.get(LE_SHORT, off + 2) & 0xFFFF;
            int maxScale = 0;
            for (int g = 0; g < 8; g++) {
                int low = seg.get(ValueLayout.JAVA_BYTE, off + 4 + (g >>> 1)) & 0xFF;
                int ls = ((low >>> ((g & 1) << 2)) & 0xF) | (((scalesH >>> (g << 1)) & 3) << 4);
                int mag = Math.abs(ls - 32);
                if (mag > maxScale) {
                    maxScale = mag;
                }
            }
            maxAbs = Math.max(maxAbs, 127.0f * d * maxScale);
        }
        return maxAbs;
    }

    /** Header-only upper bound on {@code max(|w|)} of a Q8_0 tensor ({@code |q| <= 128}). */
    public static float q8_0Amax(TornadoTensor tensor) {
        MemorySegment seg = tensor.asByteArray().getSegment();
        long blocks = seg.byteSize() / 34L;
        float maxAbs = 0.0f;
        for (long b = 0; b < blocks; b++) {
            float d = Math.abs(Float.float16ToFloat(seg.get(LE_SHORT, b * 34L)));
            maxAbs = Math.max(maxAbs, 128.0f * d);
        }
        return maxAbs;
    }

    /** Exact {@code max(|w|)} of an FP16 tensor. */
    public static float f16Amax(TornadoTensor tensor) {
        var arr = tensor.asHalfFloatArray();
        int n = arr.getSize();
        float maxAbs = 0.0f;
        for (int i = 0; i < n; i++) {
            float v = Math.abs(arr.get(i).getFloat32());
            if (v > maxAbs) {
                maxAbs = v;
            }
        }
        return maxAbs;
    }
}

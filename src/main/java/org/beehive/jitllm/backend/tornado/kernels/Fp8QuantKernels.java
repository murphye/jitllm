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
package org.beehive.jitllm.backend.tornado.kernels;

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/**
 * Architecture-neutral OCP FP8 E4M3FN quantization, quantized-weight dequantization, and scaled
 * output widening kernels for hardware FP8 {@code cuBLASLt} / {@code hipBLASLt} prefill across all
 * model families on CUDA ({@code sm_89+}) and HIP ({@code gfx12xx}).
 *
 * <p>Uses portable shared-memory reductions (no backend-specific wave-size assumptions) so every
 * kernel compiles and runs identically across NVIDIA CUDA and AMD HIP devices.
 */
public final class Fp8QuantKernels {

    public static final int LOCAL = 256;
    public static final float FP8_E4M3_MAX = 448.0f;

    private static final int QK_32 = 32;
    private static final int QK_K = 256;
    private static final int Q4_0_BLOCK_BYTES = 18;
    private static final int Q4_1_BLOCK_BYTES = 20;
    private static final int Q8_0_BLOCK_BYTES = 34;
    private static final int Q4_K_BLOCK_BYTES = 144;
    private static final int Q5_K_BLOCK_BYTES = 176;
    private static final int Q5_K_SCALES_OFFSET = 4;
    private static final int Q5_K_QH_OFFSET = 16;
    private static final int Q5_K_QS_OFFSET = 48;
    private static final int Q6_K_BLOCK_BYTES = 210;
    private static final int Q6_K_QH_OFFSET = 128;
    private static final int Q6_K_SCALES_OFFSET = 192;
    private static final int Q6_K_D_OFFSET = 208;
    private static final int IQ4_XS_BLOCK_BYTES = 136;
    private static final int IQ4_XS_QS_OFFSET = 8;

    private Fp8QuantKernels() {}

    /**
     * Converts FP32 to OCP FP8 E4M3FN (sign 1, exp 4 bias 7, mant 3, max +/-448.0, no inf) using
     * IEEE round-to-nearest-even across both normal and subnormal ranges, matching CUDA {@code
     * CUDA_R_8F_E4M3} and ROCm RDNA4 {@code HIP_R_8F_E4M3} hardware encoding.
     */
    public static byte floatToFp8E4M3(float x) {
        int bits = Float.floatToRawIntBits(x);
        int sign = (bits >>> 24) & 0x80;
        int absBits = bits & 0x7FFFFFFF;
        if (absBits >= 0x43E00000) {
            return (byte) (sign | 0x7E);
        }
        if (absBits >= 0x3C800000) {
            int rebiased = absBits - (120 << 23);
            int lsb = (rebiased >>> 20) & 1;
            int rounded = rebiased + 0x7FFFF + lsb;
            return (byte) (sign | (rounded >>> 20));
        }
        if (absBits > 0x3A800000) {
            // Exact IEEE 754 round-to-nearest-even of |x| * 512 onto integers 0..8 (8 == 0x08).
            int m =
                    Float.floatToRawIntBits(Float.intBitsToFloat(absBits) * 512.0f + 12582912.0f)
                            - 0x4B400000;
            return (byte) (sign | m);
        }
        return (byte) sign;
    }

    /**
     * Packs four FP32 values into four little-endian OCP FP8 E4M3FN bytes inside one 32-bit int.
     */
    public static int pack4Fp8(float v0, float v1, float v2, float v3) {
        int b0 = floatToFp8E4M3(v0) & 0xFF;
        int b1 = floatToFp8E4M3(v1) & 0xFF;
        int b2 = floatToFp8E4M3(v2) & 0xFF;
        int b3 = floatToFp8E4M3(v3) & 0xFF;
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    private static int scaleAndMinimum(int a, int b, int c, int low) {
        if (low != 0) {
            return (a & 63) | ((b & 63) << 8);
        }
        int s = (c & 15) | ((a & 192) >>> 2);
        int m = ((c >>> 4) & 15) | ((b & 192) >>> 2);
        return s | (m << 8);
    }

    /**
     * Dequantizes Q4_K weights directly to OCP FP8 E4M3FN scaled by {@code invWeightScale}, using
     * coalesced 32-bit packed writes (8 weights per thread, 2 {@code setInt} stores per thread).
     */
    public static void dequantizeQ4_KToFP8Packed(
            KernelContext context,
            ByteArray w,
            ByteArray out,
            int destOffset,
            int n,
            float invWeightScale) {
        int gid = context.globalIdx;
        if (gid < n >>> 3) {
            int word = gid & 31;
            int pair = word >>> 3;
            int base = (gid >>> 5) * Q4_K_BLOCK_BYTES;
            int shift = 16 * (pair & 1);
            int low = pair < 2 ? 1 : 0;
            float d = w.getHalfFloat(base).getFloat32() * invWeightScale;
            float dmin = w.getHalfFloat(base + 2).getFloat32() * invWeightScale;
            int a = w.getInt(base + 4) >>> shift;
            int b = w.getInt(base + 8) >>> shift;
            int c = w.getInt(base + 12) >>> shift;
            int q = w.getInt(base + 16 + 4 * word);
            int h0 = scaleAndMinimum(a, b, c, low);
            int h1 = scaleAndMinimum(a >>> 8, b >>> 8, c >>> 8, low);
            float s0 = d * (h0 & 0xFF);
            float s1 = d * (h1 & 0xFF);
            float o0 = dmin * (h0 >>> 8);
            float o1 = dmin * (h1 >>> 8);
            int at = destOffset + (gid >>> 5) * QK_K + 64 * pair + 4 * (word & 7);
            int p0 =
                    pack4Fp8(
                            s0 * (q & 0xF) - o0,
                            s0 * ((q >>> 8) & 0xF) - o0,
                            s0 * ((q >>> 16) & 0xF) - o0,
                            s0 * ((q >>> 24) & 0xF) - o0);
            int p1 =
                    pack4Fp8(
                            s1 * ((q >>> 4) & 0xF) - o1,
                            s1 * ((q >>> 12) & 0xF) - o1,
                            s1 * ((q >>> 20) & 0xF) - o1,
                            s1 * ((q >>> 28) & 0xF) - o1);
            out.setInt(at, p0);
            out.setInt(at + 32, p1);
        }
    }

    /** Dequantizes Q4_0 weights directly to OCP FP8 E4M3FN scaled by {@code invWeightScale}. */
    public static void dequantizeQ4_0ToFP8(
            KernelContext context,
            ByteArray w,
            ByteArray out,
            int destOffset,
            int n,
            float invWeightScale) {
        int gid = context.globalIdx;
        if (gid < n) {
            int block = gid / QK_32;
            int blockByteOffset = block * Q4_0_BLOCK_BYTES;
            int withinBlock = gid - block * QK_32;
            int half = withinBlock / 16;
            int packed = w.get(blockByteOffset + 2 + withinBlock - half * 16) & 0xFF;
            int q = (packed >>> (half * 4)) & 0xF;
            float val = w.getHalfFloat(blockByteOffset).getFloat32() * (q - 8) * invWeightScale;
            out.set(destOffset + gid, floatToFp8E4M3(val));
        }
    }

    /**
     * Dequantizes prepacked Q4_0 tiled weights directly to row-major OCP FP8 E4M3FN scaled by
     * {@code invWeightScale}.
     */
    public static void dequantizeQ4_0PackedToFP8(
            KernelContext context,
            ByteArray w,
            ByteArray out,
            int destOffset,
            int n,
            int cols,
            float invWeightScale) {
        int gid = context.globalIdx;
        if (gid < n) {
            int r = gid / cols;
            int c = gid - r * cols;
            int rLocal = r & 127;
            int round = c >>> 6;
            int kk = c & 63;
            int b = kk >>> 5;
            int q = kk & 31;
            int tileBase = ((r >>> 7) * (cols >>> 6) + round) * 4608;
            int t = (((rLocal & 63) >>> 1) << 4) | (q >>> 1);
            int s = (b << 1) | (rLocal >>> 6);
            int packed = w.get(tileBase + (t << 3) + (s << 1) + (rLocal & 1)) & 0xFF;
            int nibble = (packed >>> ((q & 1) << 2)) & 0xF;
            float d = w.getHalfFloat(tileBase + 4096 + (((b << 7) + rLocal) << 1)).getFloat32();
            out.set(destOffset + gid, floatToFp8E4M3(d * (nibble - 8) * invWeightScale));
        }
    }

    /** Dequantizes Q4_1 weights directly to OCP FP8 E4M3FN scaled by {@code invWeightScale}. */
    public static void dequantizeQ4_1ToFP8(
            KernelContext context,
            ByteArray w,
            ByteArray out,
            int destOffset,
            int n,
            float invWeightScale) {
        int gid = context.globalIdx;
        if (gid < n) {
            int block = gid / QK_32;
            int blockByteOffset = block * Q4_1_BLOCK_BYTES;
            int withinBlock = gid - block * QK_32;
            int half = withinBlock / 16;
            int packed = w.get(blockByteOffset + 4 + withinBlock - half * 16) & 0xFF;
            int q = (packed >>> (half * 4)) & 0xF;
            float d = w.getHalfFloat(blockByteOffset).getFloat32();
            float m = w.getHalfFloat(blockByteOffset + 2).getFloat32();
            out.set(destOffset + gid, floatToFp8E4M3((d * q + m) * invWeightScale));
        }
    }

    /** Dequantizes Q6_K weights directly to OCP FP8 E4M3FN scaled by {@code invWeightScale}. */
    public static void dequantizeQ6_KToFP8(
            KernelContext context,
            ByteArray w,
            ByteArray out,
            int destOffset,
            int n,
            float invWeightScale) {
        int gid = context.globalIdx;
        if (gid < n) {
            int block = gid / QK_K;
            int blockByteOffset = block * Q6_K_BLOCK_BYTES;
            int withinBlock = gid - block * QK_K;
            float d = w.getHalfFloat(blockByteOffset + Q6_K_D_OFFSET).getFloat32();
            int halfIndex = withinBlock / 128;
            int posInHalf = withinBlock - halfIndex * 128;
            int groupInHalf = posInHalf / 32;
            int posInGroup = posInHalf - groupInHalf * 32;
            int qlBase = blockByteOffset + halfIndex * 64;
            int qhBase = blockByteOffset + Q6_K_QH_OFFSET + halfIndex * 32;
            int scBase = blockByteOffset + Q6_K_SCALES_OFFSET + halfIndex * 8;
            int is = posInGroup / 16;
            int qh = w.get(qhBase + posInGroup) & 0xFF;
            int ql = w.get(qlBase + (groupInHalf & 1) * 32 + posInGroup) & 0xFF;
            int lowBits = (ql >>> ((groupInHalf >>> 1) * 4)) & 0xF;
            int highPair = (qh >>> (groupInHalf * 2)) & 3;
            int qValue = (lowBits | (highPair << 4)) - 32;
            int scale = w.get(scBase + is + groupInHalf * 2);
            out.set(destOffset + gid, floatToFp8E4M3(d * scale * qValue * invWeightScale));
        }
    }

    /**
     * Dequantizes Q5_K weights directly to OCP FP8 E4M3FN scaled by {@code invWeightScale}. Launch
     * {@code n} threads.
     */
    public static void dequantizeQ5_KToFP8(
            KernelContext context,
            ByteArray w,
            ByteArray out,
            int destOffset,
            int n,
            float invWeightScale) {
        int gid = context.globalIdx;
        if (gid < n) {
            int block = gid / QK_K;
            int blockByteOffset = block * Q5_K_BLOCK_BYTES;
            int withinBlock = gid - block * QK_K;
            float d = w.getHalfFloat(blockByteOffset).getFloat32() * invWeightScale;
            float dmin = w.getHalfFloat(blockByteOffset + 2).getFloat32() * invWeightScale;
            int pairIndex = withinBlock / 64;
            int posInPair = withinBlock - pairIndex * 64;
            int highNibble = posInPair / 32;
            int posInHalf = posInPair - highNibble * 32;
            int subBlock = pairIndex * 2 + highNibble;
            int qsByte =
                    w.get(blockByteOffset + Q5_K_QS_OFFSET + pairIndex * 32 + posInHalf) & 0xFF;
            int qhByte = w.get(blockByteOffset + Q5_K_QH_OFFSET + posInHalf) & 0xFF;
            int q = ((qsByte >>> (highNibble * 4)) & 0xF) | (((qhByte >>> subBlock) & 1) << 4);
            int scalesBase = blockByteOffset + Q5_K_SCALES_OFFSET;
            int a = w.get(scalesBase + subBlock) & 0xFF;
            int b = w.get(scalesBase + subBlock + 4) & 0xFF;
            int c = w.get(scalesBase + subBlock - 4) & 0xFF;
            int low = subBlock < 4 ? 1 : 0;
            int sc = low * (a & 63) + (1 - low) * ((b & 0xF) | ((c >>> 6) << 4));
            int m = low * (b & 63) + (1 - low) * (((b >>> 4) & 0xF) | ((a >>> 6) << 4));
            out.set(destOffset + gid, floatToFp8E4M3(d * sc * q - dmin * m));
        }
    }

    /**
     * Dequantizes Q8_0 weights directly to OCP FP8 E4M3FN scaled by {@code invWeightScale}, using
     * coalesced 32-bit packed writes (4 weights per thread, 1 {@code setInt} store per thread).
     * Launch {@code n / 4} threads ({@code n} must be a multiple of 32).
     */
    public static void dequantizeQ8_0ToFP8Packed(
            KernelContext context,
            ByteArray w,
            ByteArray out,
            int destOffset,
            int n,
            float invWeightScale) {
        int gid = context.globalIdx;
        if (gid < (n >>> 2)) {
            int elemBase = gid << 2;
            int block = elemBase >>> 5;
            int withinBlock = elemBase & 31;
            int off = block * Q8_0_BLOCK_BYTES;
            float d = w.getHalfFloat(off).getFloat32() * invWeightScale;
            int qOff = off + 2 + withinBlock;
            int packed =
                    pack4Fp8(
                            d * w.get(qOff),
                            d * w.get(qOff + 1),
                            d * w.get(qOff + 2),
                            d * w.get(qOff + 3));
            out.setInt(destOffset + elemBase, packed);
        }
    }

    /**
     * Dequantizes IQ4_XS weights directly to OCP FP8 E4M3FN scaled by {@code invWeightScale} (2
     * weights per thread). Launch {@code n / 2} threads ({@code n} must be a multiple of 256).
     */
    public static void dequantizeIQ4_XSToFP8(
            KernelContext context,
            ByteArray w,
            ByteArray out,
            int destOffset,
            int n,
            float invWeightScale) {
        int gid = context.globalIdx;
        if (gid < (n >>> 1)) {
            int block = gid >>> 7;
            int b = gid & 127;
            int g = b >>> 4;
            int j = b & 15;
            int off = block * IQ4_XS_BLOCK_BYTES;
            float d = w.getHalfFloat(off).getFloat32() * invWeightScale;
            int scalesH = w.getHalfFloat(off + 2).getHalfFloatValue() & 0xFFFF;
            int low = w.get(off + 4 + (g >>> 1)) & 0xFF;
            int ls = ((low >>> ((g & 1) << 2)) & 0xF) | (((scalesH >>> (g << 1)) & 3) << 4);
            float scale = d * (ls - 32);
            int packed = w.get(off + IQ4_XS_QS_OFFSET + b) & 0xFF;
            int first = destOffset + block * QK_K + (g << 5) + j;
            int qLo = packed & 0xF;
            int qHi = packed >>> 4;
            int wLo =
                    qLo < 8
                            ? (qLo < 4 ? 0xBFAD9881 : 0xF6EADDCF)
                            : (qLo < 12 ? 0x26190D01 : 0x71594535);
            int kLo = (wLo << (24 - ((qLo & 3) << 3))) >> 24;
            int wHi =
                    qHi < 8
                            ? (qHi < 4 ? 0xBFAD9881 : 0xF6EADDCF)
                            : (qHi < 12 ? 0x26190D01 : 0x71594535);
            int kHi = (wHi << (24 - ((qHi & 3) << 3))) >> 24;
            out.set(first, floatToFp8E4M3(scale * kLo));
            out.set(first + 16, floatToFp8E4M3(scale * kHi));
        }
    }

    /**
     * Quantizes FP16 weights directly to OCP FP8 E4M3FN scaled by {@code invWeightScale}. Launch
     * {@code n} threads.
     */
    public static void quantizeFP16WeightsToFP8(
            KernelContext context,
            HalfFloatArray w,
            ByteArray out,
            int destOffset,
            int n,
            float invWeightScale) {
        int gid = context.globalIdx;
        if (gid < n) {
            out.set(destOffset + gid, floatToFp8E4M3(w.get(gid).getFloat32() * invWeightScale));
        }
    }

    /**
     * Dynamically row-scales FP32 activations {@code in[rows x cols]} directly into OCP FP8 E4M3FN
     * {@code out8[rows x cols]}, recording {@code rowScale[r] = maxAbs(row r) / 448.0f}.
     *
     * <p>Worker: {@code rows} workgroups of {@link #LOCAL} threads.
     */
    public static void quantizeFP32ToFP8Scaled(
            KernelContext ctx,
            FloatArray in,
            ByteArray out8,
            FloatArray rowScale,
            int rows,
            int cols) {
        int r = ctx.groupIdx;
        int tid = ctx.localIdx;
        if (r >= rows) {
            return;
        }
        int base = r * cols;
        float[] sharedMax = ctx.allocateFloatLocalArray(LOCAL);
        float localMax = 0.0f;
        for (int j = tid; j < cols; j += LOCAL) {
            float v = TornadoMath.abs(in.get(base + j));
            localMax = TornadoMath.max(localMax, v);
        }
        sharedMax[tid] = localMax;
        ctx.localBarrier();
        for (int stride = LOCAL >>> 1; stride > 0; stride >>>= 1) {
            if (tid < stride) {
                sharedMax[tid] = TornadoMath.max(sharedMax[tid], sharedMax[tid + stride]);
            }
            ctx.localBarrier();
        }
        float maxAbs = sharedMax[0];
        float invScale = maxAbs > 0.0f ? (FP8_E4M3_MAX / maxAbs) : 0.0f;
        if (tid == 0) {
            rowScale.set(r, maxAbs > 0.0f ? (maxAbs / FP8_E4M3_MAX) : 0.0f);
        }
        for (int j = tid; j < cols; j += LOCAL) {
            out8.set(base + j, floatToFp8E4M3(in.get(base + j) * invScale));
        }
    }

    /**
     * Dynamically row-scales FP32 activations {@code in[rows x cols]} into {@code [-1, 1]} FP16
     * {@code out16[rows x cols]}, recording {@code rowScale[r] = maxAbs(row r)}. Guarantees {@code
     * |out16| <= 1.0} so FP16 BLASLt outputs stay strictly below FP16 overflow when paired with
     * {@link org.beehive.jitllm.backend.tornado.tensor.WeightAmaxScanner#safeGemmAlpha}.
     *
     * <p>Worker: {@code rows} workgroups of {@link #LOCAL} threads.
     */
    public static void quantizeFP32ToFP16Scaled(
            KernelContext ctx,
            FloatArray in,
            HalfFloatArray out16,
            FloatArray rowScale,
            int rows,
            int cols) {
        int r = ctx.groupIdx;
        int tid = ctx.localIdx;
        if (r >= rows) {
            return;
        }
        int base = r * cols;
        float[] sharedMax = ctx.allocateFloatLocalArray(LOCAL);
        float localMax = 0.0f;
        for (int j = tid; j < cols; j += LOCAL) {
            float v = TornadoMath.abs(in.get(base + j));
            localMax = TornadoMath.max(localMax, v);
        }
        sharedMax[tid] = localMax;
        ctx.localBarrier();
        for (int stride = LOCAL >>> 1; stride > 0; stride >>>= 1) {
            if (tid < stride) {
                sharedMax[tid] = TornadoMath.max(sharedMax[tid], sharedMax[tid + stride]);
            }
            ctx.localBarrier();
        }
        float maxAbs = sharedMax[0];
        float invScale = maxAbs > 0.0f ? (1.0f / maxAbs) : 0.0f;
        if (tid == 0) {
            rowScale.set(r, maxAbs);
        }
        for (int j = tid; j < cols; j += LOCAL) {
            out16.set(base + j, new HalfFloat(in.get(base + j) * invScale));
        }
    }

    /**
     * Dynamically row-scales FP16 activations {@code in[rows x cols]} into OCP FP8 E4M3FN {@code
     * out8[rows x cols]}, recording {@code rowScale[r] = maxAbs(row r) / 448.0f}.
     *
     * <p>Worker: {@code rows} workgroups of {@link #LOCAL} threads.
     */
    public static void quantizeFP16ToFP8Scaled(
            KernelContext ctx,
            HalfFloatArray in,
            ByteArray out8,
            FloatArray rowScale,
            int rows,
            int cols) {
        int r = ctx.groupIdx;
        int tid = ctx.localIdx;
        if (r >= rows) {
            return;
        }
        int base = r * cols;
        float[] sharedMax = ctx.allocateFloatLocalArray(LOCAL);
        float localMax = 0.0f;
        for (int j = tid; j < cols; j += LOCAL) {
            float v = TornadoMath.abs(in.get(base + j).getFloat32());
            localMax = TornadoMath.max(localMax, v);
        }
        sharedMax[tid] = localMax;
        ctx.localBarrier();
        for (int stride = LOCAL >>> 1; stride > 0; stride >>>= 1) {
            if (tid < stride) {
                sharedMax[tid] = TornadoMath.max(sharedMax[tid], sharedMax[tid + stride]);
            }
            ctx.localBarrier();
        }
        float maxAbs = sharedMax[0];
        float invScale = maxAbs > 0.0f ? (FP8_E4M3_MAX / maxAbs) : 0.0f;
        if (tid == 0) {
            rowScale.set(r, maxAbs > 0.0f ? (maxAbs / FP8_E4M3_MAX) : 0.0f);
        }
        for (int j = tid; j < cols; j += LOCAL) {
            float v = in.get(base + j).getFloat32() * invScale;
            out8.set(base + j, floatToFp8E4M3(v));
        }
    }

    /**
     * Widens an overflow-bounded FP16 GEMM output {@code in16[rows x cols]} to FP32 {@code
     * out32[rows x cols]}, restoring the dynamic per-row activation scale and static matrix scale:
     * {@code out32[r, c] = in16[r, c] * rowScale[r] * matrixScale}.
     */
    public static void widenScaledFP16ToFP32(
            KernelContext ctx,
            HalfFloatArray in16,
            FloatArray rowScale,
            FloatArray out32,
            int rows,
            int cols,
            float matrixScale) {
        int gid = ctx.globalIdx;
        int total = rows * cols;
        if (gid < total) {
            int r = gid / cols;
            float scale = rowScale.get(r) * matrixScale;
            out32.set(gid, in16.get(gid).getFloat32() * scale);
        }
    }

    /**
     * Widens an overflow-bounded FP16 GEMM output {@code in16[rows x cols]} and accumulates into
     * FP32 residual {@code out32[rows x cols]}: {@code out32[r, c] += in16[r, c] * rowScale[r] *
     * matrixScale}.
     */
    public static void widenScaledFP16ToFP32Residual(
            KernelContext ctx,
            HalfFloatArray in16,
            FloatArray rowScale,
            FloatArray out32,
            int rows,
            int cols,
            float matrixScale) {
        int gid = ctx.globalIdx;
        int total = rows * cols;
        if (gid < total) {
            int r = gid / cols;
            float scale = rowScale.get(r) * matrixScale;
            out32.set(gid, out32.get(gid) + in16.get(gid).getFloat32() * scale);
        }
    }
}

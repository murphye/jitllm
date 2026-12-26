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
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.vectors.Half2;

/**
 * Fused HIP prefill kernels for Meta Muse Glimmer paired with {@code hipBLASLt} FP16→FP16 or FP8
 * E4M3→FP16 GEMMs.
 *
 * <p>Eliminates five redundant full-tensor global memory passes per layer compared to the generic
 * FP32-output prefill pipeline while applying dynamic per-row activation scaling (paired with
 * bounded GEMM output scaling) so neither FP16 activations nor FP16 GEMM outputs can overflow on
 * large activations or hidden widths:
 *
 * <ol>
 *   <li>Single-pass embedding/attention RMSNorm into row-scaled FP16 or OCP FP8 E4M3
 *   <li>Fused Q/K RMSNorm + RoPE + direct FP16 {@code queries} emission + paged KV write (deletes
 *       {@code attn_q16})
 *   <li>Fused attention split combine + output sigmoid gate into row-scaled FP16/FP8 (deletes
 *       {@code batch_attn_gated})
 *   <li>Fused post-attention RMSNorm + residual add + FFN pre-RMSNorm into row-scaled FP16/FP8
 *       (deletes two separate passes)
 *   <li>Half-bandwidth FP16 SwiGLU (into row-scaled FP16/FP8) and fused post-FFN RMSNorm +
 *       residual add
 * </ol>
 */
public final class MuseGlimmerPrefillKernels {

    public static final int LOCAL = 256;
    public static final int HEAD_LOCAL = 64;
    public static final float FP8_E4M3_MAX = 448.0f;
    private static final int QK_K = 256;
    private static final int Q4_K_BLOCK_BYTES = 144;

    private MuseGlimmerPrefillKernels() {}

    /**
     * Converts FP32 to OCP FP8 E4M3FN (sign 1, exp 4 bias 7, mant 3, max +/-448.0, no inf) using
     * IEEE round-to-nearest-even across both normal and subnormal ranges, matching AMD RDNA 4
     * ({@code gfx1201}) {@code HIP_R_8F_E4M3} hardware encoding.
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

    private static int pack4Fp8(float v0, float v1, float v2, float v3) {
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

    private static float reduceSum256(KernelContext ctx, float[] warpBuf, int base, float val) {
        int tid = ctx.localIdx;
        int lane = tid & 31;
        int warp = tid >>> 5;
        val += ctx.simdShuffleDown(val, 16);
        val += ctx.simdShuffleDown(val, 8);
        val += ctx.simdShuffleDown(val, 4);
        val += ctx.simdShuffleDown(val, 2);
        val += ctx.simdShuffleDown(val, 1);
        if (lane == 0) {
            warpBuf[base + warp] = val;
        }
        ctx.localBarrier();
        return warpBuf[base]
                + warpBuf[base + 1]
                + warpBuf[base + 2]
                + warpBuf[base + 3]
                + warpBuf[base + 4]
                + warpBuf[base + 5]
                + warpBuf[base + 6]
                + warpBuf[base + 7];
    }

    private static float reduceMax256(KernelContext ctx, float[] warpBuf, int base, float val) {
        int tid = ctx.localIdx;
        int lane = tid & 31;
        int warp = tid >>> 5;
        val = TornadoMath.max(val, ctx.simdShuffleDown(val, 16));
        val = TornadoMath.max(val, ctx.simdShuffleDown(val, 8));
        val = TornadoMath.max(val, ctx.simdShuffleDown(val, 4));
        val = TornadoMath.max(val, ctx.simdShuffleDown(val, 2));
        val = TornadoMath.max(val, ctx.simdShuffleDown(val, 1));
        if (lane == 0) {
            warpBuf[base + warp] = val;
        }
        ctx.localBarrier();
        float m0 = TornadoMath.max(warpBuf[base], warpBuf[base + 1]);
        float m1 = TornadoMath.max(warpBuf[base + 2], warpBuf[base + 3]);
        float m2 = TornadoMath.max(warpBuf[base + 4], warpBuf[base + 5]);
        float m3 = TornadoMath.max(warpBuf[base + 6], warpBuf[base + 7]);
        return TornadoMath.max(TornadoMath.max(m0, m1), TornadoMath.max(m2, m3));
    }

    private static float reduceSum64(KernelContext ctx, float[] warpBuf, float val) {
        int tid = ctx.localIdx;
        int lane = tid & 31;
        int warp = tid >>> 5;
        val += ctx.simdShuffleDown(val, 16);
        val += ctx.simdShuffleDown(val, 8);
        val += ctx.simdShuffleDown(val, 4);
        val += ctx.simdShuffleDown(val, 2);
        val += ctx.simdShuffleDown(val, 1);
        if (lane == 0) {
            warpBuf[warp] = val;
        }
        ctx.localBarrier();
        return warpBuf[0] + warpBuf[1];
    }

    private static float sigmoid(float v) {
        return 1.0f / (1.0f + TornadoMath.exp(-v));
    }

    /**
     * Overflow-safe inverse RMS multiplier for {@code branch * bScale} where {@code |branch| <=
     * 32768}. When {@code bScale > 1}, shifts {@code bScale} into {@code eps / bScale^2} so {@code
     * b^2} never overflows FP32 regardless of {@code bScale}'s magnitude.
     */
    public static float safeScaledInvRms(float meanSqScaled, float scale, float effEps) {
        float denom = meanSqScaled + effEps;
        return denom > 0.0f ? (1.0f / TornadoMath.sqrt(denom)) * scale : 0.0f;
    }

    /**
     * Dequantizes Q4_K weights directly to OCP FP8 E4M3 scaled by {@code invWeightScale}, using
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

    /**
     * Layer 0 entry (FP16): unweighted embedding RMSNorm in-place on {@code x} followed by
     * weighted attention RMSNorm into dynamically row-scaled FP16 {@code outFP16} ({@code |out| <=
     * 1}) + {@code rowScale}. Worker: {@code paddedRows} workgroups of {@link #LOCAL}.
     */
    public static void normalizeEmbeddingThenRmsFP16(
            KernelContext ctx,
            IntArray batchInfo,
            FloatArray x,
            FloatArray rmsWeight,
            HalfFloatArray outFP16,
            FloatArray rowScale,
            int dim,
            float eps) {
        int r = ctx.groupIdx;
        int tid = ctx.localIdx;
        int tokens = batchInfo.get(1);
        int base = r * dim;
        float[] warp = ctx.allocateFloatLocalArray(24);

        float ss0 = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float v = x.get(base + j);
                ss0 += v * v;
            }
        }
        float tot0 = reduceSum256(ctx, warp, 0, ss0);
        float embScale = 1.0f / TornadoMath.sqrt(tot0 / dim + eps);

        float ss1 = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float v = x.get(base + j) * embScale;
                x.set(base + j, v);
                ss1 += v * v;
            }
        }
        float tot1 = reduceSum256(ctx, warp, 8, ss1);
        float rmsScale = 1.0f / TornadoMath.sqrt(tot1 / dim + eps);

        float tMax = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float v = TornadoMath.abs(x.get(base + j) * rmsScale * rmsWeight.get(j));
                tMax = TornadoMath.max(tMax, v);
            }
        }
        float amax = reduceMax256(ctx, warp, 16, tMax);
        if (tid == 0) {
            rowScale.set(r, r < tokens ? amax : 0.0f);
        }
        float invScale = amax > 0.0f ? rmsScale / amax : 0.0f;
        for (int j = tid; j < dim; j += LOCAL) {
            float v =
                    (r < tokens && amax > 0.0f) ? x.get(base + j) * rmsWeight.get(j) * invScale : 0.0f;
            outFP16.set(base + j, new HalfFloat(v));
        }
    }

    /**
     * Layer 0 entry (FP8): unweighted embedding RMSNorm in-place on {@code x}, weighted attention
     * RMSNorm, and dynamic per-row OCP FP8 E4M3 quantization into {@code outFP8} + {@code
     * rowScale}. Worker: {@code paddedRows} workgroups of {@link #LOCAL}.
     */
    public static void normalizeEmbeddingThenRmsFP8(
            KernelContext ctx,
            IntArray batchInfo,
            FloatArray x,
            FloatArray rmsWeight,
            ByteArray outFP8,
            FloatArray rowScale,
            int dim,
            float eps) {
        int r = ctx.groupIdx;
        int tid = ctx.localIdx;
        int tokens = batchInfo.get(1);
        int base = r * dim;
        float[] warp = ctx.allocateFloatLocalArray(24);

        float ss0 = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float v = x.get(base + j);
                ss0 += v * v;
            }
        }
        float tot0 = reduceSum256(ctx, warp, 0, ss0);
        float embScale = 1.0f / TornadoMath.sqrt(tot0 / dim + eps);

        float ss1 = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float v = x.get(base + j) * embScale;
                x.set(base + j, v);
                ss1 += v * v;
            }
        }
        float tot1 = reduceSum256(ctx, warp, 8, ss1);
        float rmsScale = 1.0f / TornadoMath.sqrt(tot1 / dim + eps);

        float tMax = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float v = TornadoMath.abs(x.get(base + j) * rmsScale * rmsWeight.get(j));
                tMax = TornadoMath.max(tMax, v);
            }
        }
        float amax = reduceMax256(ctx, warp, 16, tMax);
        if (tid == 0) {
            rowScale.set(r, r < tokens ? amax : 0.0f);
        }
        float invScale = amax > 0.0f ? (FP8_E4M3_MAX / amax) * rmsScale : 0.0f;
        for (int j = tid * 4; j < dim; j += LOCAL * 4) {
            int p = 0;
            if (r < tokens && amax > 0.0f) {
                p =
                        pack4Fp8(
                                x.get(base + j) * rmsWeight.get(j) * invScale,
                                x.get(base + j + 1) * rmsWeight.get(j + 1) * invScale,
                                x.get(base + j + 2) * rmsWeight.get(j + 2) * invScale,
                                x.get(base + j + 3) * rmsWeight.get(j + 3) * invScale);
            }
            outFP8.setInt(base + j, p);
        }
    }

    /**
     * Single-pass weighted RMSNorm into dynamically row-scaled FP16 {@code outFP16} ({@code |out|
     * <= 1}) + {@code rowScale}, zeroing padding rows. Worker: {@code paddedRows} workgroups of
     * {@link #LOCAL}.
     */
    public static void rmsNormToFP16(
            KernelContext ctx,
            IntArray batchInfo,
            FloatArray x,
            FloatArray rmsWeight,
            HalfFloatArray outFP16,
            FloatArray rowScale,
            int dim,
            float eps) {
        int r = ctx.groupIdx;
        int tid = ctx.localIdx;
        int tokens = batchInfo.get(1);
        int base = r * dim;
        float[] warp = ctx.allocateFloatLocalArray(16);

        float ss = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float v = x.get(base + j);
                ss += v * v;
            }
        }
        float tot = reduceSum256(ctx, warp, 0, ss);
        float rmsScale = 1.0f / TornadoMath.sqrt(tot / dim + eps);

        float tMax = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float v = TornadoMath.abs(x.get(base + j) * rmsScale * rmsWeight.get(j));
                tMax = TornadoMath.max(tMax, v);
            }
        }
        float amax = reduceMax256(ctx, warp, 8, tMax);
        if (tid == 0) {
            rowScale.set(r, r < tokens ? amax : 0.0f);
        }
        float invScale = amax > 0.0f ? rmsScale / amax : 0.0f;
        for (int j = tid; j < dim; j += LOCAL) {
            float v =
                    (r < tokens && amax > 0.0f) ? x.get(base + j) * rmsWeight.get(j) * invScale : 0.0f;
            outFP16.set(base + j, new HalfFloat(v));
        }
    }

    /**
     * Single-pass weighted RMSNorm into dynamically row-scaled OCP FP8 E4M3 {@code outFP8} +
     * {@code rowScale}, zeroing padding rows. Worker: {@code paddedRows} workgroups of {@link
     * #LOCAL}.
     */
    public static void rmsNormToFP8(
            KernelContext ctx,
            IntArray batchInfo,
            FloatArray x,
            FloatArray rmsWeight,
            ByteArray outFP8,
            FloatArray rowScale,
            int dim,
            float eps) {
        int r = ctx.groupIdx;
        int tid = ctx.localIdx;
        int tokens = batchInfo.get(1);
        int base = r * dim;
        float[] warp = ctx.allocateFloatLocalArray(16);

        float ss = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float v = x.get(base + j);
                ss += v * v;
            }
        }
        float tot = reduceSum256(ctx, warp, 0, ss);
        float rmsScale = 1.0f / TornadoMath.sqrt(tot / dim + eps);

        float tMax = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float v = TornadoMath.abs(x.get(base + j) * rmsScale * rmsWeight.get(j));
                tMax = TornadoMath.max(tMax, v);
            }
        }
        float amax = reduceMax256(ctx, warp, 8, tMax);
        if (tid == 0) {
            rowScale.set(r, r < tokens ? amax : 0.0f);
        }
        float invScale = amax > 0.0f ? (FP8_E4M3_MAX / amax) * rmsScale : 0.0f;
        for (int j = tid * 4; j < dim; j += LOCAL * 4) {
            int p = 0;
            if (r < tokens && amax > 0.0f) {
                p =
                        pack4Fp8(
                                x.get(base + j) * rmsWeight.get(j) * invScale,
                                x.get(base + j + 1) * rmsWeight.get(j + 1) * invScale,
                                x.get(base + j + 2) * rmsWeight.get(j + 2) * invScale,
                                x.get(base + j + 3) * rmsWeight.get(j + 3) * invScale);
            }
            outFP8.setInt(base + j, p);
        }
    }

    /**
     * Fused Q/K RMSNorm + optional RoPE + direct FP16 {@code queriesOut} emission + paged FP16 KV
     * cache write over packed FP16 {@code [q | k | v | gate]} rows. Replaces both {@code
     * batch_rope_kv} and {@code attn_q16}. Rescales FP16 GEMM outputs by {@code rowScale[row] *
     * outScale} in FP32 before RMSNorm and value-cache emission.
     *
     * <p>Worker: {@code paddedRows * (heads + kvHeads)} workgroups of {@link #HEAD_LOCAL}.
     */
    public static void normRotateCacheRowsFP16(
            KernelContext ctx,
            IntArray batchInfo,
            HalfFloatArray qkvGate,
            FloatArray rowScale,
            float outScale,
            HalfFloatArray queriesOut,
            FloatArray queryNorm,
            FloatArray keyNorm,
            FloatArray invFreq,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            int headCounts,
            int headSize,
            int qkvGateStride,
            float eps,
            int rotate,
            int layer,
            IntArray blockTable,
            int blockCfg,
            int blockStride) {
        int heads = headCounts & 0xFFFF;
        int kvHeads = headCounts >>> 16;
        int perRow = heads + kvHeads;
        int row = ctx.groupIdx / perRow;
        int g = ctx.groupIdx % perRow;
        int lane = ctx.localIdx;
        int tokens = batchInfo.get(1);
        float[] warp = ctx.allocateFloatLocalArray(2);

        int kvDim = kvHeads * headSize;
        int qDim = heads * headSize;
        int d = 2 * lane;
        boolean query = g < heads;
        int at = (query ? g : g - heads) * headSize + d;

        float a = 0.0f;
        float b = 0.0f;
        float rScale = 0.0f;
        float normScale = 1.0f;
        float effEps = eps;
        if (row < tokens) {
            rScale = rowScale.get(row) * outScale;
            normScale = rScale > 1.0f ? 1.0f : rScale;
            effEps = rScale > 1.0f ? eps / (rScale * rScale) : eps;
            int inAt = row * qkvGateStride + (query ? at : qDim + at);
            Half2 pair = qkvGate.getHalf2(inAt);
            a = Half2.lowFloat(pair);
            b = Half2.highFloat(pair);
        }
        float aScaled = a * normScale;
        float bScaled = b * normScale;
        float ss = reduceSum64(ctx, warp, aScaled * aScaled + bScaled * bScaled);

        if (row < tokens) {
            float scale = safeScaledInvRms(ss / headSize, normScale, effEps);
            a = a * scale * (query ? queryNorm.get(d) : keyNorm.get(d));
            b = b * scale * (query ? queryNorm.get(d + 1) : keyNorm.get(d + 1));
            int pos = batchInfo.get(0) + row;
            float c = 1.0f;
            float s = 0.0f;
            if (rotate == 1) {
                float angle = pos * invFreq.get(lane);
                c = TornadoMath.cos(angle);
                s = TornadoMath.sin(angle);
            }
            float ra = a * c - b * s;
            float rb = a * s + b * c;
            if (query) {
                queriesOut.setHalf2(row * qDim + at, Half2.fromFloats(ra, rb));
            } else {
                int entry =
                        KvBlockAddress.offset(
                                blockTable,
                                batchInfo.get(2),
                                pos,
                                KvBlockAddress.layerOffset(layer, kvDim, blockCfg),
                                kvDim,
                                blockCfg,
                                blockStride);
                int vAt = row * qkvGateStride + qDim + kvDim + at;
                Half2 vPair = qkvGate.getHalf2(vAt);
                keyCache.setHalf2(entry + at, Half2.fromFloats(ra, rb));
                valueCache.setHalf2(
                        entry + at,
                        Half2.fromFloats(
                                Half2.lowFloat(vPair) * rScale, Half2.highFloat(vPair) * rScale));
            }
        } else if (query) {
            queriesOut.setHalf2(row * qDim + at, Half2.fromFloats(0.0f, 0.0f));
        }
    }

    /**
     * Fused attention split combine + scaled sigmoid output gate + dynamic per-row FP16 scaling
     * ({@code |out| <= 1}) into {@code outFP16} + {@code outRowScale}. Requires {@code qDim <=
     * 4096}. Replaces both {@code attn_combine} and {@code batch_attn_gated}. Worker: {@code
     * paddedRows} workgroups of {@link #LOCAL}.
     */
    public static void combineGatedFP16(
            KernelContext ctx,
            IntArray batchInfo,
            FloatArray partialO,
            FloatArray partialML,
            HalfFloatArray qkvGate,
            FloatArray gateRowScale,
            float gateOutScale,
            HalfFloatArray outFP16,
            FloatArray outRowScale,
            int heads,
            int qDim,
            int qkvGateStride,
            int gateOffset,
            int rows,
            int splits,
            int headSize) {
        int r = ctx.groupIdx;
        int tid = ctx.localIdx;
        int tokens = batchInfo.get(1);
        float[] buf = ctx.allocateFloatLocalArray(4096);
        float[] warp = ctx.allocateFloatLocalArray(8);

        float tMax = 0.0f;
        if (r < tokens) {
            float gScale = gateRowScale.get(r) * gateOutScale;
            for (int c = tid; c < qDim; c += LOCAL) {
                int h = c / headSize;
                float max = -1.0e30f;
                for (int s = 0; s < splits; s++) {
                    max = Math.max(max, partialML.get(((s * rows + r) * heads + h) * 2));
                }
                float num = 0.0f;
                float den = 0.0f;
                for (int s = 0; s < splits; s++) {
                    int ml = ((s * rows + r) * heads + h) * 2;
                    float l = partialML.get(ml + 1);
                    if (l > 0.0f) {
                        float wgt = TornadoMath.exp(partialML.get(ml) - max);
                        num += wgt * partialO.get((s * rows + r) * qDim + c);
                        den += wgt * l;
                    }
                }
                float attn = den > 0.0f ? num / den : 0.0f;
                float gate = qkvGate.get(r * qkvGateStride + gateOffset + c).getFloat32() * gScale;
                float val = attn * sigmoid(gate);
                buf[c] = val;
                tMax = TornadoMath.max(tMax, TornadoMath.abs(val));
            }
        }
        // reduceMax256 executes ctx.localBarrier(), making buf[0..qDim-1] visible to all lanes.
        float amax = reduceMax256(ctx, warp, 0, tMax);
        if (tid == 0) {
            outRowScale.set(r, r < tokens ? amax : 0.0f);
        }
        float invScale = amax > 0.0f ? 1.0f / amax : 0.0f;
        int outBase = r * qDim;
        for (int c = tid; c < qDim; c += LOCAL) {
            float v = (r < tokens && amax > 0.0f) ? buf[c] * invScale : 0.0f;
            outFP16.set(outBase + c, new HalfFloat(v));
        }
    }

    /**
     * Fused attention split combine + scaled sigmoid output gate + dynamic per-row FP8 E4M3
     * quantization into {@code outFP8} + {@code outRowScale}. Requires {@code qDim <= 4096} and
     * {@code qDim % 4 == 0}. Worker: {@code paddedRows} workgroups of {@link #LOCAL}.
     */
    public static void combineGatedFP8(
            KernelContext ctx,
            IntArray batchInfo,
            FloatArray partialO,
            FloatArray partialML,
            HalfFloatArray qkvGate,
            FloatArray gateRowScale,
            float gateOutScale,
            ByteArray outFP8,
            FloatArray outRowScale,
            int heads,
            int qDim,
            int qkvGateStride,
            int gateOffset,
            int rows,
            int splits,
            int headSize) {
        int r = ctx.groupIdx;
        int tid = ctx.localIdx;
        int tokens = batchInfo.get(1);
        float[] buf = ctx.allocateFloatLocalArray(4096);
        float[] warp = ctx.allocateFloatLocalArray(8);

        float tMax = 0.0f;
        if (r < tokens) {
            float gScale = gateRowScale.get(r) * gateOutScale;
            for (int c = tid; c < qDim; c += LOCAL) {
                int h = c / headSize;
                float max = -1.0e30f;
                for (int s = 0; s < splits; s++) {
                    max = Math.max(max, partialML.get(((s * rows + r) * heads + h) * 2));
                }
                float num = 0.0f;
                float den = 0.0f;
                for (int s = 0; s < splits; s++) {
                    int ml = ((s * rows + r) * heads + h) * 2;
                    float l = partialML.get(ml + 1);
                    if (l > 0.0f) {
                        float wgt = TornadoMath.exp(partialML.get(ml) - max);
                        num += wgt * partialO.get((s * rows + r) * qDim + c);
                        den += wgt * l;
                    }
                }
                float attn = den > 0.0f ? num / den : 0.0f;
                float gate = qkvGate.get(r * qkvGateStride + gateOffset + c).getFloat32() * gScale;
                float val = attn * sigmoid(gate);
                buf[c] = val;
                tMax = TornadoMath.max(tMax, TornadoMath.abs(val));
            }
        }
        // reduceMax256 executes ctx.localBarrier(), making buf[0..qDim-1] visible to all lanes.
        float amax = reduceMax256(ctx, warp, 0, tMax);
        if (tid == 0) {
            outRowScale.set(r, r < tokens ? amax : 0.0f);
        }
        float invScale = amax > 0.0f ? FP8_E4M3_MAX / amax : 0.0f;
        int outBase = r * qDim;
        for (int c = tid * 4; c < qDim; c += LOCAL * 4) {
            int p = 0;
            if (r < tokens && amax > 0.0f) {
                p =
                        pack4Fp8(
                                buf[c] * invScale,
                                buf[c + 1] * invScale,
                                buf[c + 2] * invScale,
                                buf[c + 3] * invScale);
            }
            outFP8.setInt(outBase + c, p);
        }
    }

    /**
     * Fused post-attention RMSNorm of row-scaled FP16 {@code branch16} + residual add into {@code
     * x} + weighted FFN RMSNorm + dynamic per-row FP16 scaling ({@code |out| <= 1}) into {@code
     * outFP16} + {@code rowScale}. Replaces three kernels ({@code batch_attn_post_norm} + {@code
     * batch_ffn_rms} + {@code batch_ffn_rms_apply}). Worker: {@code paddedRows} workgroups of
     * {@link #LOCAL}.
     */
    public static void addNormalizedThenRmsFP16(
            KernelContext ctx,
            IntArray batchInfo,
            HalfFloatArray branch16,
            float branchOutScale,
            FloatArray x,
            FloatArray postNormW,
            FloatArray nextRmsW,
            HalfFloatArray outFP16,
            FloatArray rowScale,
            int dim,
            float postEps,
            float rmsEps) {
        int r = ctx.groupIdx;
        int tid = ctx.localIdx;
        int tokens = batchInfo.get(1);
        int base = r * dim;
        float[] warp = ctx.allocateFloatLocalArray(24);

        // Read branch row scale before overwriting rowScale with next GEMM's input scale.
        float bScale = r < tokens ? rowScale.get(r) * branchOutScale : 0.0f;
        float normScale = bScale > 1.0f ? 1.0f : bScale;
        float effEps = bScale > 1.0f ? postEps / (bScale * bScale) : postEps;

        float ssB = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float b = branch16.get(base + j).getFloat32() * normScale;
                ssB += b * b;
            }
        }
        float totB = reduceSum256(ctx, warp, 0, ssB);
        float invRmsB = safeScaledInvRms(totB / dim, normScale, effEps);

        float ssX = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float b = branch16.get(base + j).getFloat32();
                float xv = x.get(base + j) + postNormW.get(j) * (invRmsB * b);
                x.set(base + j, xv);
                ssX += xv * xv;
            }
        }
        float totX = reduceSum256(ctx, warp, 8, ssX);
        float invRmsX = 1.0f / TornadoMath.sqrt(totX / dim + rmsEps);

        float tMax = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float v = TornadoMath.abs(x.get(base + j) * invRmsX * nextRmsW.get(j));
                tMax = TornadoMath.max(tMax, v);
            }
        }
        float amax = reduceMax256(ctx, warp, 16, tMax);
        if (tid == 0) {
            rowScale.set(r, r < tokens ? amax : 0.0f);
        }
        float invScale = amax > 0.0f ? invRmsX / amax : 0.0f;
        for (int j = tid; j < dim; j += LOCAL) {
            float v =
                    (r < tokens && amax > 0.0f) ? x.get(base + j) * nextRmsW.get(j) * invScale : 0.0f;
            outFP16.set(base + j, new HalfFloat(v));
        }
    }

    /**
     * Fused post-attention RMSNorm of row-scaled FP16 {@code branch16} + residual add into {@code
     * x} + weighted FFN RMSNorm + dynamic per-row FP8 E4M3 quantization into {@code outFP8} +
     * {@code rowScale}. Worker: {@code paddedRows} workgroups of {@link #LOCAL}.
     */
    public static void addNormalizedThenRmsFP8(
            KernelContext ctx,
            IntArray batchInfo,
            HalfFloatArray branch16,
            float branchOutScale,
            FloatArray x,
            FloatArray postNormW,
            FloatArray nextRmsW,
            ByteArray outFP8,
            FloatArray rowScale,
            int dim,
            float postEps,
            float rmsEps) {
        int r = ctx.groupIdx;
        int tid = ctx.localIdx;
        int tokens = batchInfo.get(1);
        int base = r * dim;
        float[] warp = ctx.allocateFloatLocalArray(24);

        // Read branch row scale before overwriting rowScale with next GEMM's input scale.
        float bScale = r < tokens ? rowScale.get(r) * branchOutScale : 0.0f;
        float normScale = bScale > 1.0f ? 1.0f : bScale;
        float effEps = bScale > 1.0f ? postEps / (bScale * bScale) : postEps;

        float ssB = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float b = branch16.get(base + j).getFloat32() * normScale;
                ssB += b * b;
            }
        }
        float totB = reduceSum256(ctx, warp, 0, ssB);
        float invRmsB = safeScaledInvRms(totB / dim, normScale, effEps);

        float ssX = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float b = branch16.get(base + j).getFloat32();
                float xv = x.get(base + j) + postNormW.get(j) * (invRmsB * b);
                x.set(base + j, xv);
                ssX += xv * xv;
            }
        }
        float totX = reduceSum256(ctx, warp, 8, ssX);
        float invRmsX = 1.0f / TornadoMath.sqrt(totX / dim + rmsEps);

        float tMax = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float v = TornadoMath.abs(x.get(base + j) * invRmsX * nextRmsW.get(j));
                tMax = TornadoMath.max(tMax, v);
            }
        }
        float amax = reduceMax256(ctx, warp, 16, tMax);
        if (tid == 0) {
            rowScale.set(r, r < tokens ? amax : 0.0f);
        }
        float invScale = amax > 0.0f ? (FP8_E4M3_MAX / amax) * invRmsX : 0.0f;
        for (int j = tid * 4; j < dim; j += LOCAL * 4) {
            int p = 0;
            if (r < tokens && amax > 0.0f) {
                p =
                        pack4Fp8(
                                x.get(base + j) * nextRmsW.get(j) * invScale,
                                x.get(base + j + 1) * nextRmsW.get(j + 1) * invScale,
                                x.get(base + j + 2) * nextRmsW.get(j + 2) * invScale,
                                x.get(base + j + 3) * nextRmsW.get(j + 3) * invScale);
            }
            outFP8.setInt(base + j, p);
        }
    }

    /**
     * Row-scaled SwiGLU over packed FP16 {@code [gate | up]} rows with dynamic per-row FP16
     * scaling ({@code |out| <= 1}) into {@code outFP16} + {@code rowScale}, preventing FP16
     * overflow in both SwiGLU activations and the following down-projection. Worker: {@code
     * paddedRows} workgroups of {@link #LOCAL}.
     */
    public static void swigluFP16(
            KernelContext ctx,
            IntArray batchInfo,
            HalfFloatArray gateUp16,
            float inOutScale,
            HalfFloatArray outFP16,
            FloatArray rowScale,
            int hidden) {
        int r = ctx.groupIdx;
        int tid = ctx.localIdx;
        int tokens = batchInfo.get(1);
        float[] warp = ctx.allocateFloatLocalArray(8);
        float inScale = r < tokens ? rowScale.get(r) * inOutScale : 0.0f;
        int rowBase = r * (hidden << 1);

        float tMax = 0.0f;
        if (r < tokens) {
            for (int c = tid; c < hidden; c += LOCAL) {
                float g = gateUp16.get(rowBase + c).getFloat32() * inScale;
                float u = gateUp16.get(rowBase + hidden + c).getFloat32() * inScale;
                float v = (g * sigmoid(g)) * u;
                tMax = TornadoMath.max(tMax, TornadoMath.abs(v));
            }
        }
        // reduceMax256 executes ctx.localBarrier(), so inScale has been read by all lanes.
        float amax = reduceMax256(ctx, warp, 0, tMax);
        if (tid == 0) {
            rowScale.set(r, r < tokens ? amax : 0.0f);
        }
        float invScale = amax > 0.0f ? 1.0f / amax : 0.0f;
        int outBase = r * hidden;
        for (int c = tid; c < hidden; c += LOCAL) {
            float v = 0.0f;
            if (r < tokens && amax > 0.0f) {
                float g = gateUp16.get(rowBase + c).getFloat32() * inScale;
                float u = gateUp16.get(rowBase + hidden + c).getFloat32() * inScale;
                v = (g * sigmoid(g)) * u * invScale;
            }
            outFP16.set(outBase + c, new HalfFloat(v));
        }
    }

    /**
     * Row-scaled SwiGLU over packed FP16 {@code [gate | up]} rows with dynamic per-row FP8 E4M3
     * quantization into {@code outFP8} + {@code rowScale}. Worker: {@code paddedRows} workgroups
     * of {@link #LOCAL}.
     */
    public static void swigluFP8(
            KernelContext ctx,
            IntArray batchInfo,
            HalfFloatArray gateUp16,
            float inOutScale,
            ByteArray outFP8,
            FloatArray rowScale,
            int hidden) {
        int r = ctx.groupIdx;
        int tid = ctx.localIdx;
        int tokens = batchInfo.get(1);
        float[] warp = ctx.allocateFloatLocalArray(8);
        float inScale = r < tokens ? rowScale.get(r) * inOutScale : 0.0f;
        int rowBase = r * (hidden << 1);

        float tMax = 0.0f;
        if (r < tokens) {
            for (int c = tid; c < hidden; c += LOCAL) {
                float g = gateUp16.get(rowBase + c).getFloat32() * inScale;
                float u = gateUp16.get(rowBase + hidden + c).getFloat32() * inScale;
                float v = (g * sigmoid(g)) * u;
                tMax = TornadoMath.max(tMax, TornadoMath.abs(v));
            }
        }
        // reduceMax256 executes ctx.localBarrier(), so inScale has been read by all lanes.
        float amax = reduceMax256(ctx, warp, 0, tMax);
        if (tid == 0) {
            rowScale.set(r, r < tokens ? amax : 0.0f);
        }
        float invScale = amax > 0.0f ? FP8_E4M3_MAX / amax : 0.0f;
        int outBase = r * hidden;
        for (int c = tid * 4; c < hidden; c += LOCAL * 4) {
            int p = 0;
            if (r < tokens && amax > 0.0f) {
                float g0 = gateUp16.get(rowBase + c).getFloat32() * inScale;
                float u0 = gateUp16.get(rowBase + hidden + c).getFloat32() * inScale;
                float g1 = gateUp16.get(rowBase + c + 1).getFloat32() * inScale;
                float u1 = gateUp16.get(rowBase + hidden + c + 1).getFloat32() * inScale;
                float g2 = gateUp16.get(rowBase + c + 2).getFloat32() * inScale;
                float u2 = gateUp16.get(rowBase + hidden + c + 2).getFloat32() * inScale;
                float g3 = gateUp16.get(rowBase + c + 3).getFloat32() * inScale;
                float u3 = gateUp16.get(rowBase + hidden + c + 3).getFloat32() * inScale;
                p =
                        pack4Fp8(
                                (g0 * sigmoid(g0)) * u0 * invScale,
                                (g1 * sigmoid(g1)) * u1 * invScale,
                                (g2 * sigmoid(g2)) * u2 * invScale,
                                (g3 * sigmoid(g3)) * u3 * invScale);
            }
            outFP8.setInt(outBase + c, p);
        }
    }

    /**
     * Fused post-FFN RMSNorm of row-scaled FP16 {@code branch16} + residual add into {@code x}.
     * Replaces both {@code batch_ffn_post_norm} and {@code w2Resid}. Worker: {@code paddedRows}
     * workgroups of {@link #LOCAL}.
     */
    public static void addNormalizedFP16(
            KernelContext ctx,
            IntArray batchInfo,
            HalfFloatArray branch16,
            FloatArray rowScale,
            float branchOutScale,
            FloatArray x,
            FloatArray postNormW,
            int dim,
            float postEps) {
        int r = ctx.groupIdx;
        int tid = ctx.localIdx;
        int tokens = batchInfo.get(1);
        int base = r * dim;
        float[] warp = ctx.allocateFloatLocalArray(8);
        float bScale = r < tokens ? rowScale.get(r) * branchOutScale : 0.0f;
        float normScale = bScale > 1.0f ? 1.0f : bScale;
        float effEps = bScale > 1.0f ? postEps / (bScale * bScale) : postEps;

        float ssB = 0.0f;
        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float b = branch16.get(base + j).getFloat32() * normScale;
                ssB += b * b;
            }
        }
        float totB = reduceSum256(ctx, warp, 0, ssB);
        float invRmsB = safeScaledInvRms(totB / dim, normScale, effEps);

        if (r < tokens) {
            for (int j = tid; j < dim; j += LOCAL) {
                float b = branch16.get(base + j).getFloat32();
                x.set(base + j, x.get(base + j) + postNormW.get(j) * (invRmsB * b));
            }
        }
    }
}

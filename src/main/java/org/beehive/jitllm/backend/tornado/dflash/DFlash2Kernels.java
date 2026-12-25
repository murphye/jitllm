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
package org.beehive.jitllm.backend.tornado.dflash;

import org.beehive.jitllm.backend.tornado.kernels.KvBlockAddress;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.vectors.Half2;

/**
 * Device kernels specific to DFlash2 block-diffusion speculative decoding and Muse Glimmer
 * multi-token parallel verification:
 *
 * <ul>
 *   <li>Target layer residual feature tap capture ({@link #copyLayerFeatures})
 *   <li>Row-wise RMSNorm and residual add
 *   <li>DFlash2 dynamic grouped causal depthwise convolution ({@link #dflash2Conv})
 *   <li>Draft NeoX split-half QK-norm + RoPE (for KV injection and block diffusion)
 *   <li>Draft non-causal attention over {@code [sliding context KV union block KV]}
 *   <li>Target parallel causal split-KV attention + gated split combine ({@code B <= 16})
 *   <li>GPU multi-row argmax (for lossless greedy verification) and two-stage tiled top-k (for
 *       DFlash2 selector candidates)
 * </ul>
 */
public final class DFlash2Kernels {

    public static final int NORM_LOCAL = 256;
    public static final int HEAD_LOCAL = 64;
    public static final int ATTN_LOCAL = 128;
    public static final int TOPK_LOCAL = 256;
    public static final int TOPK_TILES = 32;
    public static final int VERIFY_SPLITS = 4;

    private static final int HEAD_DIM = 128;
    private static final int ATTN_WARPS = ATTN_LOCAL / 32; // 4

    private DFlash2Kernels() {}

    private static void sumLocal(KernelContext ctx, float[] local, int lane, int size) {
        for (int stride = size / 2; stride > 0; stride >>= 1) {
            if (lane < stride) {
                local[lane] = local[lane] + local[lane + stride];
            }
            ctx.localBarrier();
        }
    }

    private static float sigmoid(float v) {
        return 1.0f / (1.0f + TornadoMath.exp(-v));
    }

    /**
     * Captures the target residual stream {@code x} ({@code activeRows * dim}) into slot {@code
     * tapSlot} of the concatenated feature tensor {@code featuresOut} ({@code [row, nTaps, dim]}).
     *
     * <p>Worker: {@code maxRows * dim} global, {@code 256} local.
     */
    public static void copyLayerFeatures(
            KernelContext ctx,
            FloatArray x,
            FloatArray featuresOut,
            IntArray batchInfo,
            int dim,
            int nTaps,
            int tapSlot) {
        int idx = ctx.globalIdx;
        int total = batchInfo.get(1) * dim;
        if (idx < total) {
            int row = idx / dim;
            int col = idx - row * dim;
            featuresOut.set((row * nTaps + tapSlot) * dim + col, x.get(idx));
        }
    }

    /**
     * Unweighted RMSNorm in place over {@code batchInfo[1]} rows (Muse Glimmer's embedding norm).
     *
     * <p>Worker: {@code maxRows * NORM_LOCAL} global, {@code NORM_LOCAL} local.
     */
    public static void normalizeEmbeddingRows(
            KernelContext ctx, FloatArray x, IntArray batchInfo, int dim, float eps) {
        int row = ctx.groupIdx;
        int lane = ctx.localIdx;
        int size = ctx.localGroupSizeX;
        float[] local = ctx.allocateFloatLocalArray(NORM_LOCAL);
        if (row < batchInfo.get(1)) {
            int base = row * dim;
            float partial = 0.0f;
            for (int j = lane; j < dim; j += size) {
                float v = x.get(base + j);
                partial += v * v;
            }
            local[lane] = partial;
            ctx.localBarrier();
            sumLocal(ctx, local, lane, size);
            float scale = 1.0f / TornadoMath.sqrt(local[0] / dim + eps);
            for (int j = lane; j < dim; j += size) {
                x.set(base + j, scale * x.get(base + j));
            }
        }
    }

    /**
     * Weighted RMSNorm over {@code batchInfo[1]} rows: {@code out[r] = weight * rms(x[r])}. Works
     * both out-of-place and in-place ({@code out == x}).
     *
     * <p>Worker: {@code maxRows * NORM_LOCAL} global, {@code NORM_LOCAL} local.
     */
    public static void rmsNormRows(
            KernelContext ctx,
            FloatArray out,
            FloatArray x,
            FloatArray weight,
            IntArray batchInfo,
            int dim,
            float eps) {
        int row = ctx.groupIdx;
        int lane = ctx.localIdx;
        int size = ctx.localGroupSizeX;
        float[] local = ctx.allocateFloatLocalArray(NORM_LOCAL);
        if (row < batchInfo.get(1)) {
            int base = row * dim;
            float partial = 0.0f;
            for (int j = lane; j < dim; j += size) {
                float v = x.get(base + j);
                partial += v * v;
            }
            local[lane] = partial;
            ctx.localBarrier();
            sumLocal(ctx, local, lane, size);
            float scale = 1.0f / TornadoMath.sqrt(local[0] / dim + eps);
            for (int j = lane; j < dim; j += size) {
                out.set(base + j, weight.get(j) * (scale * x.get(base + j)));
            }
        }
    }

    /**
     * Elementwise residual add {@code dst += add} across {@code batchInfo[1] * dim} elements.
     *
     * <p>Worker: {@code maxRows * dim} global, {@code 256} local.
     */
    public static void residualAddRows(
            KernelContext ctx, FloatArray dst, FloatArray add, IntArray batchInfo, int dim) {
        int idx = ctx.globalIdx;
        if (idx < batchInfo.get(1) * dim) {
            dst.set(idx, dst.get(idx) + add.get(idx));
        }
    }

    /**
     * DFlash2 dynamic grouped causal depthwise convolution ({@code side = 0} pre, {@code side = 1}
     * post). {@code out} must not alias {@code hidden}.
     *
     * <p>Worker: {@code maxBlock * dim} global, {@code 256} local.
     */
    public static void dflash2Conv(
            KernelContext ctx,
            FloatArray hidden,
            FloatArray dyn,
            FloatArray base,
            FloatArray out,
            IntArray batchInfo,
            int dim,
            int kernelSize,
            int groupSize,
            int side) {
        int idx = ctx.globalIdx;
        int activeRows = batchInfo.get(1);
        if (idx < activeRows * dim) {
            int t = idx / dim;
            int c = idx - t * dim;
            int g = c / groupSize;
            int nGroups = dim / groupSize;
            float acc = 0.0f;
            for (int tap = 0; tap < kernelSize; tap++) {
                if (t >= tap) {
                    float w =
                            base.get((side * kernelSize + tap) * dim + c)
                                    + dyn.get(((t * 2 + side) * kernelSize + tap) * nGroups + g);
                    acc += w * hidden.get((t - tap) * dim + c);
                }
            }
            out.set(idx, acc);
        }
    }

    /**
     * Per-head RMSNorm + GPT-NeoX split-half RoPE on injected draft keys, storing FP16 K and V
     * into the flat sliding-window ring cache {@code [layer, pos % kvCapacity, kvDim]}.
     *
     * <p>Worker: {@code maxRows * kvHeads * HEAD_LOCAL} global, {@code HEAD_LOCAL} (64) local;
     * {@code headSize == 128}.
     */
    public static void draftInjectNormRopeKv(
            KernelContext ctx,
            IntArray injectInfo,
            FloatArray k,
            FloatArray v,
            FloatArray kNorm,
            FloatArray invFreq,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            int kvHeads,
            int headSize,
            float eps,
            int layer,
            int kvCapacity) {
        int g = ctx.groupIdx;
        int row = g / kvHeads;
        int h = g - row * kvHeads;
        int lane = ctx.localIdx;
        float[] local = ctx.allocateFloatLocalArray(HEAD_LOCAL);
        float[] rot = ctx.allocateFloatLocalArray(HEAD_DIM);

        if (row < injectInfo.get(1)) {
            int half = headSize >> 1;
            int kvDim = kvHeads * headSize;
            int base = row * kvDim + h * headSize;

            float a = k.get(base + lane);
            float b = k.get(base + lane + half);
            local[lane] = a * a + b * b;
            ctx.localBarrier();
            sumLocal(ctx, local, lane, HEAD_LOCAL);
            float scale = 1.0f / TornadoMath.sqrt(local[0] / headSize + eps);
            a = a * scale * kNorm.get(lane);
            b = b * scale * kNorm.get(lane + half);

            int pos = injectInfo.get(0) + row;
            float angle = pos * invFreq.get(lane);
            float c = TornadoMath.cos(angle);
            float s = TornadoMath.sin(angle);
            rot[lane] = a * c - b * s;
            rot[lane + half] = a * s + b * c;
            ctx.localBarrier();

            int slot = pos % kvCapacity;
            int dst = (layer * kvCapacity + slot) * kvDim + h * headSize + 2 * lane;
            keyCache.setHalf2(dst, Half2.fromFloats(rot[2 * lane], rot[2 * lane + 1]));
            valueCache.setHalf2(
                    dst, Half2.fromFloats(v.get(base + 2 * lane), v.get(base + 2 * lane + 1)));
        }
    }

    /**
     * Per-head RMSNorm + GPT-NeoX split-half RoPE in place on draft block {@code Q} and {@code K}.
     * Does not touch the persistent draft KV cache.
     *
     * <p>Worker: {@code maxBlock * (heads + kvHeads) * HEAD_LOCAL} global, {@code HEAD_LOCAL} (64)
     * local.
     */
    public static void draftBlockNormRopeNeox(
            KernelContext ctx,
            IntArray draftInfo,
            FloatArray q,
            FloatArray k,
            FloatArray qNorm,
            FloatArray kNorm,
            FloatArray invFreq,
            int headCounts,
            int headSize,
            float eps) {
        int heads = headCounts & 0xFFFF;
        int kvHeads = headCounts >>> 16;
        int perRow = heads + kvHeads;
        int row = ctx.groupIdx / perRow;
        int g = ctx.groupIdx - row * perRow;
        int lane = ctx.localIdx;
        float[] local = ctx.allocateFloatLocalArray(HEAD_LOCAL);

        if (row < draftInfo.get(1)) {
            int half = headSize >> 1;
            boolean isQ = g < heads;
            int h = isQ ? g : g - heads;
            int stride = (isQ ? heads : kvHeads) * headSize;
            int base = row * stride + h * headSize;

            float a = isQ ? q.get(base + lane) : k.get(base + lane);
            float b = isQ ? q.get(base + lane + half) : k.get(base + lane + half);
            local[lane] = a * a + b * b;
            ctx.localBarrier();
            sumLocal(ctx, local, lane, HEAD_LOCAL);
            float scale = 1.0f / TornadoMath.sqrt(local[0] / headSize + eps);
            float wa = isQ ? qNorm.get(lane) : kNorm.get(lane);
            float wb = isQ ? qNorm.get(lane + half) : kNorm.get(lane + half);
            a = a * scale * wa;
            b = b * scale * wb;

            int pos = draftInfo.get(0) + row;
            float angle = pos * invFreq.get(lane);
            float c = TornadoMath.cos(angle);
            float s = TornadoMath.sin(angle);
            float ra = a * c - b * s;
            float rb = a * s + b * c;
            if (isQ) {
                q.set(base + lane, ra);
                q.set(base + lane + half, rb);
            } else {
                k.set(base + lane, ra);
                k.set(base + lane + half, rb);
            }
        }
    }

    /**
     * DFlash2 non-causal sliding-window GQA attention over {@code [ctxStart .. pos0 - 1]} in the
     * flat FP16 draft ring cache union all {@code blockLen} bidirectional block tokens in {@code
     * kBlk} / {@code vBlk}.
     *
     * <p>{@code draftInfo}: {@code [0]=pos0, [1]=blockLen, [2]=validFrom}. Worker: {@code maxBlock
     * * nHeads * ATTN_LOCAL} global, {@code ATTN_LOCAL} (128) local.
     */
    public static void draftNonCausalAttention(
            KernelContext ctx,
            IntArray draftInfo,
            FloatArray q,
            FloatArray kBlk,
            FloatArray vBlk,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            FloatArray attnOut,
            int nHeads,
            int headSize,
            int kvDim,
            int kvMul,
            int layer,
            int kvCapacity,
            int window) {
        int tid = ctx.localIdx;
        int lane = tid & 31;
        int warp = tid >> 5;
        int g = ctx.groupIdx;
        int qRow = g / nHeads;
        int h = g - qRow * nHeads;

        float[] partial = ctx.allocateFloatLocalArray(ATTN_WARPS * HEAD_DIM);
        float[] mShared = ctx.allocateFloatLocalArray(ATTN_WARPS);
        float[] lShared = ctx.allocateFloatLocalArray(ATTN_WARPS);

        int blockLen = draftInfo.get(1);
        if (qRow < blockLen && h < nHeads) {
            int pos0 = draftInfo.get(0);
            int validFrom = draftInfo.get(2);
            int qPos = pos0 + qRow;
            int ctxStart = window > 0 ? Math.max(validFrom, qPos - window + 1) : validFrom;
            int ctxLen = pos0 > ctxStart ? pos0 - ctxStart : 0;
            int totalKeys = ctxLen + blockLen;

            int kvHead = h / kvMul;
            int qDim = nHeads * headSize;
            float invSqrt = 1.0f / TornadoMath.sqrt(headSize);

            int dA = lane * 2;
            int dB = 64 + lane * 2;
            int qBase = qRow * qDim + h * headSize;
            float q0 = q.get(qBase + dA);
            float q1 = q.get(qBase + dA + 1);
            float q2 = q.get(qBase + dB);
            float q3 = q.get(qBase + dB + 1);

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            float m = Float.NEGATIVE_INFINITY;
            float l = 0.0f;

            int layerCacheBase = layer * kvCapacity * kvDim;

            for (int ki = warp; ki < totalKeys; ki += ATTN_WARPS) {
                float k0;
                float k1;
                float k2;
                float k3;
                float v0;
                float v1;
                float v2;
                float v3;
                if (ki < ctxLen) {
                    int p = ctxStart + ki;
                    int slot = p % kvCapacity;
                    int base = layerCacheBase + slot * kvDim + kvHead * headSize;
                    Half2 kA = keyCache.getHalf2(base + dA);
                    Half2 kB = keyCache.getHalf2(base + dB);
                    k0 = Half2.lowFloat(kA);
                    k1 = Half2.highFloat(kA);
                    k2 = Half2.lowFloat(kB);
                    k3 = Half2.highFloat(kB);
                    Half2 vA = valueCache.getHalf2(base + dA);
                    Half2 vB = valueCache.getHalf2(base + dB);
                    v0 = Half2.lowFloat(vA);
                    v1 = Half2.highFloat(vA);
                    v2 = Half2.lowFloat(vB);
                    v3 = Half2.highFloat(vB);
                } else {
                    int bt = ki - ctxLen;
                    int base = bt * kvDim + kvHead * headSize;
                    k0 = kBlk.get(base + dA);
                    k1 = kBlk.get(base + dA + 1);
                    k2 = kBlk.get(base + dB);
                    k3 = kBlk.get(base + dB + 1);
                    v0 = vBlk.get(base + dA);
                    v1 = vBlk.get(base + dA + 1);
                    v2 = vBlk.get(base + dB);
                    v3 = vBlk.get(base + dB + 1);
                }

                float part = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
                part += ctx.simdShuffleDown(part, 16);
                part += ctx.simdShuffleDown(part, 8);
                part += ctx.simdShuffleDown(part, 4);
                part += ctx.simdShuffleDown(part, 2);
                part += ctx.simdShuffleDown(part, 1);
                float score = ctx.simdBroadcastFirst(part) * invSqrt;

                float newM = Math.max(m, score);
                float corr = m == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(m - newM);
                float e = TornadoMath.exp(score - newM);
                acc0 = acc0 * corr + e * v0;
                acc1 = acc1 * corr + e * v1;
                acc2 = acc2 * corr + e * v2;
                acc3 = acc3 * corr + e * v3;
                l = l * corr + e;
                m = newM;
            }

            int warpBase = warp * HEAD_DIM;
            partial[warpBase + dA] = acc0;
            partial[warpBase + dA + 1] = acc1;
            partial[warpBase + dB] = acc2;
            partial[warpBase + dB + 1] = acc3;
            if (lane == 0) {
                mShared[warp] = m;
                lShared[warp] = l;
            }
            ctx.localBarrier();

            float blockMax = Float.NEGATIVE_INFINITY;
            for (int w = 0; w < ATTN_WARPS; w++) {
                float mw = mShared[w];
                if (mw > blockMax) {
                    blockMax = mw;
                }
            }
            float denom = 0.0f;
            for (int w = 0; w < ATTN_WARPS; w++) {
                float mw = mShared[w];
                float f = mw == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(mw - blockMax);
                denom += f * lShared[w];
            }
            float invDenom = denom > 0.0f ? 1.0f / denom : 0.0f;
            float sum = 0.0f;
            for (int w = 0; w < ATTN_WARPS; w++) {
                float mw = mShared[w];
                float f = mw == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(mw - blockMax);
                sum += f * partial[w * HEAD_DIM + tid];
            }
            attnOut.set(qBase + tid, sum * invDenom);
        }
    }

    /**
     * Multi-token causal split-KV attention for Muse Glimmer target verification over its paged
     * FP16 KV caches (both sliding-window and full-context global layers).
     *
     * <p>{@code verifyInfo}: {@code [0]=pos0, [1]=activeRows, [2]=kvSlot}. Worker: {@code maxBlock
     * * nHeads * nSplits * ATTN_LOCAL} global, {@code ATTN_LOCAL} (128) local.
     */
    public static void verifyAttentionSplitHead128Window(
            KernelContext ctx,
            IntArray verifyInfo,
            FloatArray q,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            FloatArray attSplit,
            int nHeads,
            int headSize,
            int kvDim,
            int kvMul,
            int layer,
            IntArray blockTable,
            int blockCfg,
            int blockStride,
            int nSplits,
            int window) {
        int tid = ctx.localIdx;
        int lane = tid & 31;
        int warp = tid >> 5;

        int g = ctx.groupIdx;
        int headsSplits = nHeads * nSplits;
        int qRow = g / headsSplits;
        int rem = g - qRow * headsSplits;
        int h = rem / nSplits;
        int s = rem - h * nSplits;

        float[] partial = ctx.allocateFloatLocalArray(ATTN_WARPS * HEAD_DIM);
        float[] mShared = ctx.allocateFloatLocalArray(ATTN_WARPS);
        float[] lShared = ctx.allocateFloatLocalArray(ATTN_WARPS);

        if (qRow < verifyInfo.get(1) && h < nHeads) {
            int qPos = verifyInfo.get(0) + qRow;
            int slot = verifyInfo.get(2);
            int oldest = Math.max(0, qPos + 1 - window);
            int seqLen = qPos + 1 - oldest;
            int chunk = (seqLen + nSplits - 1) / nSplits;
            if (chunk < 1) {
                chunk = 1;
            }
            int startPos = oldest + s * chunk;
            int endPos = Math.min(startPos + chunk, qPos + 1);

            int layerOff = KvBlockAddress.layerOffset(layer, kvDim, blockCfg);
            int kvHead = h / kvMul;
            int qDim = nHeads * headSize;
            float invSqrt = 1.0f / TornadoMath.sqrt(headSize);

            int dA = lane * 2;
            int dB = 64 + lane * 2;
            int qBase = qRow * qDim + h * headSize;
            float q0 = q.get(qBase + dA);
            float q1 = q.get(qBase + dA + 1);
            float q2 = q.get(qBase + dB);
            float q3 = q.get(qBase + dB + 1);

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            float m = Float.NEGATIVE_INFINITY;
            float l = 0.0f;

            for (int p = startPos + warp; p < endPos; p += ATTN_WARPS) {
                int base =
                        KvBlockAddress.offset(
                                        blockTable, slot, p, layerOff, kvDim, blockCfg, blockStride)
                                + kvHead * headSize;
                Half2 kA = keyCache.getHalf2(base + dA);
                Half2 kB = keyCache.getHalf2(base + dB);
                float part =
                        q0 * Half2.lowFloat(kA)
                                + q1 * Half2.highFloat(kA)
                                + q2 * Half2.lowFloat(kB)
                                + q3 * Half2.highFloat(kB);
                part += ctx.simdShuffleDown(part, 16);
                part += ctx.simdShuffleDown(part, 8);
                part += ctx.simdShuffleDown(part, 4);
                part += ctx.simdShuffleDown(part, 2);
                part += ctx.simdShuffleDown(part, 1);
                float score = ctx.simdBroadcastFirst(part) * invSqrt;

                float newM = Math.max(m, score);
                float corr = m == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(m - newM);
                float e = TornadoMath.exp(score - newM);

                Half2 vA = valueCache.getHalf2(base + dA);
                Half2 vB = valueCache.getHalf2(base + dB);
                acc0 = acc0 * corr + e * Half2.lowFloat(vA);
                acc1 = acc1 * corr + e * Half2.highFloat(vA);
                acc2 = acc2 * corr + e * Half2.lowFloat(vB);
                acc3 = acc3 * corr + e * Half2.highFloat(vB);
                l = l * corr + e;
                m = newM;
            }

            int warpBase = warp * HEAD_DIM;
            partial[warpBase + dA] = acc0;
            partial[warpBase + dA + 1] = acc1;
            partial[warpBase + dB] = acc2;
            partial[warpBase + dB + 1] = acc3;
            if (lane == 0) {
                mShared[warp] = m;
                lShared[warp] = l;
            }
            ctx.localBarrier();

            int headBase = (qRow * nHeads + h) * nSplits * (headSize + 2);
            int outBase = headBase + s * headSize;
            int mBase = headBase + nSplits * headSize;
            int lBase = mBase + nSplits;

            float blockMax = Float.NEGATIVE_INFINITY;
            for (int w = 0; w < ATTN_WARPS; w++) {
                float mw = mShared[w];
                if (mw > blockMax) {
                    blockMax = mw;
                }
            }
            float denom = 0.0f;
            for (int w = 0; w < ATTN_WARPS; w++) {
                float mw = mShared[w];
                float f = mw == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(mw - blockMax);
                denom += f * lShared[w];
            }
            float sum = 0.0f;
            for (int w = 0; w < ATTN_WARPS; w++) {
                float mw = mShared[w];
                float f = mw == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(mw - blockMax);
                sum += f * partial[w * HEAD_DIM + tid];
            }
            attSplit.set(outBase + tid, sum);
            if (tid == 0) {
                attSplit.set(mBase + s, blockMax);
                attSplit.set(lBase + s, denom);
            }
        }
    }

    /**
     * Merges the {@code nSplits} partials from {@link #verifyAttentionSplitHead128Window} and
     * applies Muse Glimmer's {@code sigmoid(gate)} output gate in one launch.
     *
     * <p>Worker: {@code maxBlock * nHeads * ATTN_LOCAL} global, {@code ATTN_LOCAL} (128) local.
     */
    public static void verifyCombineSplitsGated(
            KernelContext ctx,
            IntArray verifyInfo,
            FloatArray partials,
            FloatArray gate,
            FloatArray out,
            int nHeads,
            int headSize,
            int nSplits) {
        int tid = ctx.localIdx;
        int g = ctx.groupIdx;
        int qRow = g / nHeads;
        int h = g - qRow * nHeads;

        float[] factor = ctx.allocateFloatLocalArray(16);
        float[] invShared = ctx.allocateFloatLocalArray(1);

        if (qRow < verifyInfo.get(1) && h < nHeads) {
            int base = (qRow * nHeads + h) * nSplits * (headSize + 2);
            int maxima = base + nSplits * headSize;
            int sums = maxima + nSplits;
            if (tid == 0) {
                float top = Float.NEGATIVE_INFINITY;
                for (int s = 0; s < nSplits; s++) {
                    float m = partials.get(maxima + s);
                    if (m > top) {
                        top = m;
                    }
                }
                float total = 0.0f;
                for (int s = 0; s < nSplits; s++) {
                    float m = partials.get(maxima + s);
                    float f = m == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(m - top);
                    factor[s] = f;
                    total += f * partials.get(sums + s);
                }
                invShared[0] = total > 0.0f ? 1.0f / total : 0.0f;
            }
            ctx.localBarrier();
            float inv = invShared[0];
            float acc = 0.0f;
            for (int s = 0; s < nSplits; s++) {
                acc += factor[s] * partials.get(base + s * headSize + tid);
            }
            int at = qRow * (nHeads * headSize) + h * headSize + tid;
            out.set(at, acc * inv * sigmoid(gate.get(at)));
        }
    }

    /**
     * Scales and tanh-softcaps {@code batchInfo[1] * vocabSize} target verify logits in place.
     *
     * <p>Worker: {@code maxBlock * vocabSize} global (rounded up to 256), {@code 256} local.
     */
    public static void scaleAndCapLogitsRows(
            KernelContext ctx,
            FloatArray logits,
            IntArray batchInfo,
            float scale,
            float cap,
            int vocabSize) {
        int i = ctx.globalIdx;
        if (i < batchInfo.get(1) * vocabSize) {
            float v = logits.get(i) * scale;
            logits.set(i, cap > 0.0f ? cap * TornadoMath.tanh(v / cap) : v);
        }
    }

    /**
     * Computes exact greedy argmax (tie-breaking by smaller token id) for each active row of {@code
     * logits}.
     *
     * <p>Worker: {@code maxBlock * NORM_LOCAL} global, {@code NORM_LOCAL} (256) local.
     */
    public static void argmaxRows(
            KernelContext ctx,
            FloatArray logits,
            IntArray outArgmax,
            IntArray batchInfo,
            int vocabSize) {
        int row = ctx.groupIdx;
        int lane = ctx.localIdx;
        int size = ctx.localGroupSizeX;
        float[] bestVals = ctx.allocateFloatLocalArray(NORM_LOCAL);
        int[] bestIds = ctx.allocateIntLocalArray(NORM_LOCAL);

        if (row < batchInfo.get(1)) {
            int base = row * vocabSize;
            float myVal = Float.NEGATIVE_INFINITY;
            int myId = vocabSize;
            for (int v = lane; v < vocabSize; v += size) {
                float s = logits.get(base + v);
                if (s > myVal || (s == myVal && v < myId)) {
                    myVal = s;
                    myId = v;
                }
            }
            bestVals[lane] = myVal;
            bestIds[lane] = myId;
            ctx.localBarrier();

            for (int stride = size / 2; stride > 0; stride >>= 1) {
                if (lane < stride) {
                    float ov = bestVals[lane + stride];
                    int oi = bestIds[lane + stride];
                    float cv = bestVals[lane];
                    int ci = bestIds[lane];
                    if (ov > cv || (ov == cv && oi < ci)) {
                        bestVals[lane] = ov;
                        bestIds[lane] = oi;
                    }
                }
                ctx.localBarrier();
            }
            if (lane == 0) {
                outArgmax.set(row, bestIds[0]);
            }
        }
    }

    /**
     * Stage 1 of exact GPU tiled top-{@code k} per draft row (descending value, ascending token id
     * on ties). Each tile extracts its top-{@code k} winners into {@code tileVals}/{@code tileIds}.
     *
     * <p>Worker: {@code maxDraft * nTiles * TOPK_LOCAL} global, {@code TOPK_LOCAL} (256) local.
     */
    public static void topKTileStage1(
            KernelContext ctx,
            FloatArray logits,
            FloatArray tileVals,
            IntArray tileIds,
            IntArray draftInfo,
            int vocabSize,
            int nTiles,
            int k) {
        int g = ctx.groupIdx;
        int row = g / nTiles;
        int tile = g - row * nTiles;
        int lane = ctx.localIdx;
        int size = ctx.localGroupSizeX;

        float[] smVal = ctx.allocateFloatLocalArray(TOPK_LOCAL);
        int[] smId = ctx.allocateIntLocalArray(TOPK_LOCAL);

        int nDraft = draftInfo.get(1);
        if (row < nDraft) {
            int tileSpan = (vocabSize + nTiles - 1) / nTiles;
            int start = tile * tileSpan;
            int end = Math.min(start + tileSpan, vocabSize);
            int rowBase = row * vocabSize;
            int outBase = (row * nTiles + tile) * k;

            float upperVal = Float.POSITIVE_INFINITY;
            int upperId = -1;

            for (int j = 0; j < k; j++) {
                float myVal = Float.NEGATIVE_INFINITY;
                int myId = vocabSize;
                for (int col = start + lane; col < end; col += size) {
                    float v = logits.get(rowBase + col);
                    boolean belowUpper =
                            j == 0 || v < upperVal || (v == upperVal && col > upperId);
                    if (belowUpper && (v > myVal || (v == myVal && col < myId))) {
                        myVal = v;
                        myId = col;
                    }
                }
                smVal[lane] = myVal;
                smId[lane] = myId;
                ctx.localBarrier();

                for (int stride = size / 2; stride > 0; stride >>= 1) {
                    if (lane < stride) {
                        float ov = smVal[lane + stride];
                        int oi = smId[lane + stride];
                        float cv = smVal[lane];
                        int ci = smId[lane];
                        if (ov > cv || (ov == cv && oi < ci)) {
                            smVal[lane] = ov;
                            smId[lane] = oi;
                        }
                    }
                    ctx.localBarrier();
                }

                float winVal = smVal[0];
                int winId = smId[0];
                if (lane == 0) {
                    tileVals.set(outBase + j, winVal);
                    tileIds.set(outBase + j, winId);
                }
                upperVal = winVal;
                upperId = winId;
                ctx.localBarrier();
            }
        }
    }

    /**
     * Stage 2 of exact GPU tiled top-{@code k}: merges the {@code nCand = nTiles * k} tile winners
     * per row into the global top-{@code k} ({@code outVals}, {@code outIds}).
     *
     * <p>Worker: {@code maxDraft * TOPK_LOCAL} global, {@code TOPK_LOCAL} (256) local.
     */
    public static void topKReduceStage2(
            KernelContext ctx,
            FloatArray tileVals,
            IntArray tileIds,
            FloatArray outVals,
            IntArray outIds,
            IntArray draftInfo,
            int nCand,
            int k) {
        int row = ctx.groupIdx;
        int lane = ctx.localIdx;
        int size = ctx.localGroupSizeX;

        float[] smVal = ctx.allocateFloatLocalArray(TOPK_LOCAL);
        int[] smId = ctx.allocateIntLocalArray(TOPK_LOCAL);

        int nDraft = draftInfo.get(1);
        if (row < nDraft) {
            int inBase = row * nCand;
            int outBase = row * k;

            float upperVal = Float.POSITIVE_INFINITY;
            int upperId = -1;

            for (int j = 0; j < k; j++) {
                float myVal = Float.NEGATIVE_INFINITY;
                int myId = Integer.MAX_VALUE;
                for (int idx = lane; idx < nCand; idx += size) {
                    float v = tileVals.get(inBase + idx);
                    int id = tileIds.get(inBase + idx);
                    boolean belowUpper =
                            j == 0 || v < upperVal || (v == upperVal && id > upperId);
                    if (belowUpper && (v > myVal || (v == myVal && id < myId))) {
                        myVal = v;
                        myId = id;
                    }
                }
                smVal[lane] = myVal;
                smId[lane] = myId;
                ctx.localBarrier();

                for (int stride = size / 2; stride > 0; stride >>= 1) {
                    if (lane < stride) {
                        float ov = smVal[lane + stride];
                        int oi = smId[lane + stride];
                        float cv = smVal[lane];
                        int ci = smId[lane];
                        if (ov > cv || (ov == cv && oi < ci)) {
                            smVal[lane] = ov;
                            smId[lane] = oi;
                        }
                    }
                    ctx.localBarrier();
                }

                float winVal = smVal[0];
                int winId = smId[0];
                if (lane == 0) {
                    outVals.set(outBase + j, winVal);
                    outIds.set(outBase + j, winId);
                }
                upperVal = winVal;
                upperId = winId;
                ctx.localBarrier();
            }
        }
    }
}

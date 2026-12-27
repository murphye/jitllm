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
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * Q8_0 block-quantized paged key/value cache kernels for {@code qwen35}, {@code qwen35moe}, and
 * {@code qwen4exp} (34 bytes per 32 elements: a 2-byte FP16 scale followed by 32 signed int8
 * quants).
 *
 * <p>Addresses use the same element-indexed paged block layout as the FP16 and FP32 kernels ({@link
 * KvBlockAddress#offset} and {@link Qwen4ExpIndexerKernels#select}); each 32-element block maps
 * directly to byte offset {@code (elemBase >>> 5) * 34}. Every kernel runs 32-lane warps where lane
 * {@code l} owns offset {@code l} inside each 32-element Q8_0 block, keeping every byte read and
 * write coalesced with zero warp-divergent shuffles.
 */
// @formatter:on
public final class Qwen35Q8KvKernels {

    /** Elements per Q8_0 block and lanes per warp. */
    public static final int WARP = 32;

    /** Bytes per 32-element Q8_0 block (2-byte FP16 scale + 32 int8 quants). */
    public static final int BLOCK_BYTES = 34;

    private Qwen35Q8KvKernels() {}

    /** Quantizes one 32-element slice across a warp and writes its 34-byte Q8_0 block. */
    private static void quantizeBlock(
            KernelContext context, float val, ByteArray dst, int blockByte, int lane) {
        float amax = TornadoMath.abs(val);
        amax = TornadoMath.max(amax, context.simdShuffleDown(amax, 16));
        amax = TornadoMath.max(amax, context.simdShuffleDown(amax, 8));
        amax = TornadoMath.max(amax, context.simdShuffleDown(amax, 4));
        amax = TornadoMath.max(amax, context.simdShuffleDown(amax, 2));
        amax = TornadoMath.max(amax, context.simdShuffleDown(amax, 1));
        amax = context.simdBroadcastFirst(amax);
        float d = amax / 127.0f;
        float invD = amax > 0.0f ? 127.0f / amax : 0.0f;
        if (lane == 0) {
            short bits = new HalfFloat(d).getHalfFloatValue();
            dst.set(blockByte, (byte) (bits & 0xFF));
            dst.set(blockByte + 1, (byte) ((bits >>> 8) & 0xFF));
        }
        float scaled = val * invD;
        int q = (int) TornadoMath.floor(TornadoMath.abs(scaled) + 0.5f);
        if (scaled < 0.0f) {
            q = -q;
        }
        q = TornadoMath.max(-127, TornadoMath.min(127, q));
        dst.set(blockByte + 2 + lane, (byte) q);
    }

    /**
     * Quantizes one token's K and V vectors into paged Q8_0 key/value caches. Launch with {@code
     * (kvDim / 32) * 32} threads and local size {@link #WARP}.
     */
    public static void appendKeyValueQ8_0Paged(
            KernelContext context,
            IntArray positionHolder,
            FloatArray k,
            FloatArray v,
            ByteArray keyCacheQ8,
            ByteArray valueCacheQ8,
            IntArray blockTable,
            int kvDim,
            int layer,
            int blockCfg,
            int blockStride) {
        int lane = context.localIdx;
        int blk = context.groupIdx;
        int blocksPerToken = kvDim >>> 5;
        if (blk >= blocksPerToken) {
            return;
        }
        int pos = positionHolder.get(0);
        int slot = positionHolder.get(1);
        int layerOff = KvBlockAddress.layerOffset(layer, kvDim, blockCfg);
        int elemBase =
                KvBlockAddress.offset(blockTable, slot, pos, layerOff, kvDim, blockCfg, blockStride)
                        + (blk << 5);
        int byteOff = (elemBase >>> 5) * BLOCK_BYTES;
        int srcIdx = (blk << 5) + lane;
        quantizeBlock(context, k.get(srcIdx), keyCacheQ8, byteOff, lane);
        quantizeBlock(context, v.get(srcIdx), valueCacheQ8, byteOff, lane);
    }

    /**
     * Quantizes a batch of K and V rows into paged Q8_0 key/value caches. Launch with {@code
     * batchSize * (kvDim / 32) * 32} threads and local size {@link #WARP}.
     */
    public static void appendKeyValueBatchQ8_0Paged(
            KernelContext context,
            IntArray batchInfo,
            FloatArray kBatch,
            FloatArray vBatch,
            ByteArray keyCacheQ8,
            ByteArray valueCacheQ8,
            IntArray blockTable,
            int kvDim,
            int layer,
            int blockCfg,
            int blockStride) {
        int lane = context.localIdx;
        int g = context.groupIdx;
        int blocksPerToken = kvDim >>> 5;
        int row = g / blocksPerToken;
        int blk = g - row * blocksPerToken;
        if (row >= batchInfo.get(1)) {
            return;
        }
        int startPos = batchInfo.get(0);
        int slot = batchInfo.get(2);
        int layerOff = KvBlockAddress.layerOffset(layer, kvDim, blockCfg);
        int elemBase =
                KvBlockAddress.offset(
                                blockTable,
                                slot,
                                startPos + row,
                                layerOff,
                                kvDim,
                                blockCfg,
                                blockStride)
                        + (blk << 5);
        int byteOff = (elemBase >>> 5) * BLOCK_BYTES;
        int srcIdx = row * kvDim + (blk << 5) + lane;
        quantizeBlock(context, kBatch.get(srcIdx), keyCacheQ8, byteOff, lane);
        quantizeBlock(context, vBatch.get(srcIdx), valueCacheQ8, byteOff, lane);
    }

    /**
     * Split-KV online-softmax decode attention over Q8_0 paged KV caches, emitting partials in the
     * exact layout consumed by {@link TransformerComputeKernelsLayered#combineSplitKVAttention}.
     * Supports any {@code headSize} divisible by 32 up to 256 (8 Q8_0 blocks per head). Launch with
     * {@code nHeads * nSplits * 32} threads and local size {@link #WARP}.
     */
    public static void attentionDecodeSplitKVQ8_0PagedWarp(
            KernelContext context,
            FloatArray q,
            ByteArray keyCacheQ8,
            ByteArray valueCacheQ8,
            FloatArray attSplit,
            int nHeads,
            int headSize,
            int kvDim,
            int kvMul,
            IntArray positionHolder,
            int layer,
            IntArray blockTable,
            int blockCfg,
            int blockStride,
            int nSplits) {
        int lane = context.localIdx;
        int g = context.groupIdx;
        int h = g / nSplits;
        int s = g - h * nSplits;
        if (h >= nHeads) {
            return;
        }
        int pos = positionHolder.get(0);
        int slot = positionHolder.get(1);
        int seqLen = pos + 1;
        int chunk = (seqLen + nSplits - 1) / nSplits;
        int startPos = s * chunk;
        int endPos = Math.min(startPos + chunk, seqLen);

        int layerOff = KvBlockAddress.layerOffset(layer, kvDim, blockCfg);
        int kvHeadElem = (h / kvMul) * headSize;
        int nBlocks = headSize >>> 5;
        float invSqrt = 1.0f / TornadoMath.sqrt(headSize);

        int headBase = h * nSplits * (headSize + 2);
        int outBase = headBase + s * headSize;
        int mBase = headBase + nSplits * headSize;
        int lBase = mBase + nSplits;

        int qBase = h * headSize + lane;
        float q0 = q.get(qBase);
        float q1 = nBlocks > 1 ? q.get(qBase + 32) : 0.0f;
        float q2 = nBlocks > 2 ? q.get(qBase + 64) : 0.0f;
        float q3 = nBlocks > 3 ? q.get(qBase + 96) : 0.0f;
        float q4 = nBlocks > 4 ? q.get(qBase + 128) : 0.0f;
        float q5 = nBlocks > 5 ? q.get(qBase + 160) : 0.0f;
        float q6 = nBlocks > 6 ? q.get(qBase + 192) : 0.0f;
        float q7 = nBlocks > 7 ? q.get(qBase + 224) : 0.0f;

        float m = Float.NEGATIVE_INFINITY;
        float l = 0.0f;
        float a0 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float a3 = 0.0f;
        float a4 = 0.0f;
        float a5 = 0.0f;
        float a6 = 0.0f;
        float a7 = 0.0f;

        for (int p = startPos; p < endPos; p++) {
            int elemBase =
                    KvBlockAddress.offset(
                                    blockTable, slot, p, layerOff, kvDim, blockCfg, blockStride)
                            + kvHeadElem;
            int b0 = (elemBase >>> 5) * BLOCK_BYTES;
            float dk0 = keyCacheQ8.getHalfFloat(b0).getFloat32();
            float partial = q0 * (dk0 * keyCacheQ8.get(b0 + 2 + lane));
            if (nBlocks > 1) {
                int b1 = b0 + BLOCK_BYTES;
                partial +=
                        q1
                                * (keyCacheQ8.getHalfFloat(b1).getFloat32()
                                        * keyCacheQ8.get(b1 + 2 + lane));
            }
            if (nBlocks > 2) {
                int b2 = b0 + 2 * BLOCK_BYTES;
                partial +=
                        q2
                                * (keyCacheQ8.getHalfFloat(b2).getFloat32()
                                        * keyCacheQ8.get(b2 + 2 + lane));
            }
            if (nBlocks > 3) {
                int b3 = b0 + 3 * BLOCK_BYTES;
                partial +=
                        q3
                                * (keyCacheQ8.getHalfFloat(b3).getFloat32()
                                        * keyCacheQ8.get(b3 + 2 + lane));
            }
            if (nBlocks > 4) {
                int b4 = b0 + 4 * BLOCK_BYTES;
                partial +=
                        q4
                                * (keyCacheQ8.getHalfFloat(b4).getFloat32()
                                        * keyCacheQ8.get(b4 + 2 + lane));
            }
            if (nBlocks > 5) {
                int b5 = b0 + 5 * BLOCK_BYTES;
                partial +=
                        q5
                                * (keyCacheQ8.getHalfFloat(b5).getFloat32()
                                        * keyCacheQ8.get(b5 + 2 + lane));
            }
            if (nBlocks > 6) {
                int b6 = b0 + 6 * BLOCK_BYTES;
                partial +=
                        q6
                                * (keyCacheQ8.getHalfFloat(b6).getFloat32()
                                        * keyCacheQ8.get(b6 + 2 + lane));
            }
            if (nBlocks > 7) {
                int b7 = b0 + 7 * BLOCK_BYTES;
                partial +=
                        q7
                                * (keyCacheQ8.getHalfFloat(b7).getFloat32()
                                        * keyCacheQ8.get(b7 + 2 + lane));
            }
            partial += context.simdShuffleDown(partial, 16);
            partial += context.simdShuffleDown(partial, 8);
            partial += context.simdShuffleDown(partial, 4);
            partial += context.simdShuffleDown(partial, 2);
            partial += context.simdShuffleDown(partial, 1);
            float score = context.simdBroadcastFirst(partial) * invSqrt;
            float newM = Math.max(m, score);
            float corr = (m == Float.NEGATIVE_INFINITY) ? 0.0f : TornadoMath.exp(m - newM);
            float e = TornadoMath.exp(score - newM);

            float dv0 = valueCacheQ8.getHalfFloat(b0).getFloat32();
            a0 = a0 * corr + e * (dv0 * valueCacheQ8.get(b0 + 2 + lane));
            if (nBlocks > 1) {
                int b1 = b0 + BLOCK_BYTES;
                a1 =
                        a1 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b1).getFloat32()
                                                * valueCacheQ8.get(b1 + 2 + lane));
            }
            if (nBlocks > 2) {
                int b2 = b0 + 2 * BLOCK_BYTES;
                a2 =
                        a2 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b2).getFloat32()
                                                * valueCacheQ8.get(b2 + 2 + lane));
            }
            if (nBlocks > 3) {
                int b3 = b0 + 3 * BLOCK_BYTES;
                a3 =
                        a3 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b3).getFloat32()
                                                * valueCacheQ8.get(b3 + 2 + lane));
            }
            if (nBlocks > 4) {
                int b4 = b0 + 4 * BLOCK_BYTES;
                a4 =
                        a4 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b4).getFloat32()
                                                * valueCacheQ8.get(b4 + 2 + lane));
            }
            if (nBlocks > 5) {
                int b5 = b0 + 5 * BLOCK_BYTES;
                a5 =
                        a5 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b5).getFloat32()
                                                * valueCacheQ8.get(b5 + 2 + lane));
            }
            if (nBlocks > 6) {
                int b6 = b0 + 6 * BLOCK_BYTES;
                a6 =
                        a6 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b6).getFloat32()
                                                * valueCacheQ8.get(b6 + 2 + lane));
            }
            if (nBlocks > 7) {
                int b7 = b0 + 7 * BLOCK_BYTES;
                a7 =
                        a7 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b7).getFloat32()
                                                * valueCacheQ8.get(b7 + 2 + lane));
            }
            l = l * corr + e;
            m = newM;
        }
        int o = outBase + lane;
        attSplit.set(o, a0);
        if (nBlocks > 1) {
            attSplit.set(o + 32, a1);
        }
        if (nBlocks > 2) {
            attSplit.set(o + 64, a2);
        }
        if (nBlocks > 3) {
            attSplit.set(o + 96, a3);
        }
        if (nBlocks > 4) {
            attSplit.set(o + 128, a4);
        }
        if (nBlocks > 5) {
            attSplit.set(o + 160, a5);
        }
        if (nBlocks > 6) {
            attSplit.set(o + 192, a6);
        }
        if (nBlocks > 7) {
            attSplit.set(o + 224, a7);
        }
        if (lane == 0) {
            attSplit.set(mBase + s, m);
            attSplit.set(lBase + s, l);
        }
    }

    /**
     * Batched dense causal online-softmax attention over Q8_0 paged KV caches, one warp per {@code
     * (row, head)}. Launch with {@code batchSize * nHeads * 32} threads and local size {@link
     * #WARP}.
     */
    public static void attentionBatchDenseQ8_0Paged(
            KernelContext context,
            IntArray batchInfo,
            FloatArray qBatch,
            ByteArray keyCacheQ8,
            ByteArray valueCacheQ8,
            FloatArray outBatch,
            int nHeads,
            int headSize,
            int kvDim,
            int kvMul,
            int layer,
            IntArray blockTable,
            int blockCfg,
            int blockStride) {
        int lane = context.localIdx;
        int g = context.groupIdx;
        int row = g / nHeads;
        int h = g - row * nHeads;
        if (row >= batchInfo.get(1)) {
            return;
        }
        int startPos = batchInfo.get(0);
        int slot = batchInfo.get(2);
        int positions = startPos + row + 1;
        int layerOff = KvBlockAddress.layerOffset(layer, kvDim, blockCfg);
        int kvHeadElem = (h / kvMul) * headSize;
        int nBlocks = headSize >>> 5;
        float invSqrt = 1.0f / TornadoMath.sqrt(headSize);

        int qBase = g * headSize + lane;
        float q0 = qBatch.get(qBase);
        float q1 = nBlocks > 1 ? qBatch.get(qBase + 32) : 0.0f;
        float q2 = nBlocks > 2 ? qBatch.get(qBase + 64) : 0.0f;
        float q3 = nBlocks > 3 ? qBatch.get(qBase + 96) : 0.0f;
        float q4 = nBlocks > 4 ? qBatch.get(qBase + 128) : 0.0f;
        float q5 = nBlocks > 5 ? qBatch.get(qBase + 160) : 0.0f;
        float q6 = nBlocks > 6 ? qBatch.get(qBase + 192) : 0.0f;
        float q7 = nBlocks > 7 ? qBatch.get(qBase + 224) : 0.0f;

        float m = Float.NEGATIVE_INFINITY;
        float l = 0.0f;
        float a0 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float a3 = 0.0f;
        float a4 = 0.0f;
        float a5 = 0.0f;
        float a6 = 0.0f;
        float a7 = 0.0f;

        for (int p = 0; p < positions; p++) {
            int elemBase =
                    KvBlockAddress.offset(
                                    blockTable, slot, p, layerOff, kvDim, blockCfg, blockStride)
                            + kvHeadElem;
            int b0 = (elemBase >>> 5) * BLOCK_BYTES;
            float partial =
                    q0 * (keyCacheQ8.getHalfFloat(b0).getFloat32() * keyCacheQ8.get(b0 + 2 + lane));
            if (nBlocks > 1) {
                int b1 = b0 + BLOCK_BYTES;
                partial +=
                        q1
                                * (keyCacheQ8.getHalfFloat(b1).getFloat32()
                                        * keyCacheQ8.get(b1 + 2 + lane));
            }
            if (nBlocks > 2) {
                int b2 = b0 + 2 * BLOCK_BYTES;
                partial +=
                        q2
                                * (keyCacheQ8.getHalfFloat(b2).getFloat32()
                                        * keyCacheQ8.get(b2 + 2 + lane));
            }
            if (nBlocks > 3) {
                int b3 = b0 + 3 * BLOCK_BYTES;
                partial +=
                        q3
                                * (keyCacheQ8.getHalfFloat(b3).getFloat32()
                                        * keyCacheQ8.get(b3 + 2 + lane));
            }
            if (nBlocks > 4) {
                int b4 = b0 + 4 * BLOCK_BYTES;
                partial +=
                        q4
                                * (keyCacheQ8.getHalfFloat(b4).getFloat32()
                                        * keyCacheQ8.get(b4 + 2 + lane));
            }
            if (nBlocks > 5) {
                int b5 = b0 + 5 * BLOCK_BYTES;
                partial +=
                        q5
                                * (keyCacheQ8.getHalfFloat(b5).getFloat32()
                                        * keyCacheQ8.get(b5 + 2 + lane));
            }
            if (nBlocks > 6) {
                int b6 = b0 + 6 * BLOCK_BYTES;
                partial +=
                        q6
                                * (keyCacheQ8.getHalfFloat(b6).getFloat32()
                                        * keyCacheQ8.get(b6 + 2 + lane));
            }
            if (nBlocks > 7) {
                int b7 = b0 + 7 * BLOCK_BYTES;
                partial +=
                        q7
                                * (keyCacheQ8.getHalfFloat(b7).getFloat32()
                                        * keyCacheQ8.get(b7 + 2 + lane));
            }
            partial += context.simdShuffleDown(partial, 16);
            partial += context.simdShuffleDown(partial, 8);
            partial += context.simdShuffleDown(partial, 4);
            partial += context.simdShuffleDown(partial, 2);
            partial += context.simdShuffleDown(partial, 1);
            float score = context.simdBroadcastFirst(partial) * invSqrt;
            float newM = Math.max(m, score);
            float corr = (m == Float.NEGATIVE_INFINITY) ? 0.0f : TornadoMath.exp(m - newM);
            float e = TornadoMath.exp(score - newM);

            a0 =
                    a0 * corr
                            + e
                                    * (valueCacheQ8.getHalfFloat(b0).getFloat32()
                                            * valueCacheQ8.get(b0 + 2 + lane));
            if (nBlocks > 1) {
                int b1 = b0 + BLOCK_BYTES;
                a1 =
                        a1 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b1).getFloat32()
                                                * valueCacheQ8.get(b1 + 2 + lane));
            }
            if (nBlocks > 2) {
                int b2 = b0 + 2 * BLOCK_BYTES;
                a2 =
                        a2 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b2).getFloat32()
                                                * valueCacheQ8.get(b2 + 2 + lane));
            }
            if (nBlocks > 3) {
                int b3 = b0 + 3 * BLOCK_BYTES;
                a3 =
                        a3 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b3).getFloat32()
                                                * valueCacheQ8.get(b3 + 2 + lane));
            }
            if (nBlocks > 4) {
                int b4 = b0 + 4 * BLOCK_BYTES;
                a4 =
                        a4 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b4).getFloat32()
                                                * valueCacheQ8.get(b4 + 2 + lane));
            }
            if (nBlocks > 5) {
                int b5 = b0 + 5 * BLOCK_BYTES;
                a5 =
                        a5 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b5).getFloat32()
                                                * valueCacheQ8.get(b5 + 2 + lane));
            }
            if (nBlocks > 6) {
                int b6 = b0 + 6 * BLOCK_BYTES;
                a6 =
                        a6 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b6).getFloat32()
                                                * valueCacheQ8.get(b6 + 2 + lane));
            }
            if (nBlocks > 7) {
                int b7 = b0 + 7 * BLOCK_BYTES;
                a7 =
                        a7 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b7).getFloat32()
                                                * valueCacheQ8.get(b7 + 2 + lane));
            }
            l = l * corr + e;
            m = newM;
        }
        float inv = 1.0f / l;
        outBatch.set(qBase, a0 * inv);
        if (nBlocks > 1) {
            outBatch.set(qBase + 32, a1 * inv);
        }
        if (nBlocks > 2) {
            outBatch.set(qBase + 64, a2 * inv);
        }
        if (nBlocks > 3) {
            outBatch.set(qBase + 96, a3 * inv);
        }
        if (nBlocks > 4) {
            outBatch.set(qBase + 128, a4 * inv);
        }
        if (nBlocks > 5) {
            outBatch.set(qBase + 160, a5 * inv);
        }
        if (nBlocks > 6) {
            outBatch.set(qBase + 192, a6 * inv);
        }
        if (nBlocks > 7) {
            outBatch.set(qBase + 224, a7 * inv);
        }
    }

    /**
     * Batched sparse attention for {@code qwen4exp} selecting rows over Q8_0 paged KV caches,
     * mirroring {@link Qwen4ExpIndexerKernels#attentionBatch}. Launch with {@code batchSize *
     * nHeads * 32} threads and local size {@link #WARP}.
     */
    public static void attentionBatchSparseQ8_0(
            KernelContext context,
            IntArray batchInfo,
            IntArray denseInfo,
            FloatArray qBatch,
            ByteArray keyCacheQ8,
            ByteArray valueCacheQ8,
            IntArray table,
            IntArray selected,
            FloatArray outBatch,
            int heads,
            int headSize,
            int kvDim,
            int kvMul,
            int ratio,
            int budget) {
        int lane = context.localIdx;
        int g = context.groupIdx;
        int b = g / heads;
        int h = g - b * heads;
        if (b < denseInfo.get(1) || b >= batchInfo.get(1)) {
            return;
        }
        int positions = selected.get(b) + 1;
        int rowTable = b * (budget + 1);
        int kvHeadElem = (h / kvMul) * headSize;
        int nBlocks = headSize >>> 5;
        float invSqrt = 1.0f / TornadoMath.sqrt(headSize);
        int qBase = g * headSize + lane;
        float q0 = qBatch.get(qBase);
        float q1 = nBlocks > 1 ? qBatch.get(qBase + 32) : 0.0f;
        float q2 = nBlocks > 2 ? qBatch.get(qBase + 64) : 0.0f;
        float q3 = nBlocks > 3 ? qBatch.get(qBase + 96) : 0.0f;
        float q4 = nBlocks > 4 ? qBatch.get(qBase + 128) : 0.0f;
        float q5 = nBlocks > 5 ? qBatch.get(qBase + 160) : 0.0f;
        float q6 = nBlocks > 6 ? qBatch.get(qBase + 192) : 0.0f;
        float q7 = nBlocks > 7 ? qBatch.get(qBase + 224) : 0.0f;

        float m = Float.NEGATIVE_INFINITY;
        float l = 0.0f;
        float a0 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float a3 = 0.0f;
        float a4 = 0.0f;
        float a5 = 0.0f;
        float a6 = 0.0f;
        float a7 = 0.0f;

        for (int p = 0; p < positions; p++) {
            int block = p / ratio;
            int elemBase =
                    (table.get(rowTable + block) * ratio + p - block * ratio) * kvDim + kvHeadElem;
            int b0 = (elemBase >>> 5) * BLOCK_BYTES;
            float partial =
                    q0 * (keyCacheQ8.getHalfFloat(b0).getFloat32() * keyCacheQ8.get(b0 + 2 + lane));
            if (nBlocks > 1) {
                int b1 = b0 + BLOCK_BYTES;
                partial +=
                        q1
                                * (keyCacheQ8.getHalfFloat(b1).getFloat32()
                                        * keyCacheQ8.get(b1 + 2 + lane));
            }
            if (nBlocks > 2) {
                int b2 = b0 + 2 * BLOCK_BYTES;
                partial +=
                        q2
                                * (keyCacheQ8.getHalfFloat(b2).getFloat32()
                                        * keyCacheQ8.get(b2 + 2 + lane));
            }
            if (nBlocks > 3) {
                int b3 = b0 + 3 * BLOCK_BYTES;
                partial +=
                        q3
                                * (keyCacheQ8.getHalfFloat(b3).getFloat32()
                                        * keyCacheQ8.get(b3 + 2 + lane));
            }
            if (nBlocks > 4) {
                int b4 = b0 + 4 * BLOCK_BYTES;
                partial +=
                        q4
                                * (keyCacheQ8.getHalfFloat(b4).getFloat32()
                                        * keyCacheQ8.get(b4 + 2 + lane));
            }
            if (nBlocks > 5) {
                int b5 = b0 + 5 * BLOCK_BYTES;
                partial +=
                        q5
                                * (keyCacheQ8.getHalfFloat(b5).getFloat32()
                                        * keyCacheQ8.get(b5 + 2 + lane));
            }
            if (nBlocks > 6) {
                int b6 = b0 + 6 * BLOCK_BYTES;
                partial +=
                        q6
                                * (keyCacheQ8.getHalfFloat(b6).getFloat32()
                                        * keyCacheQ8.get(b6 + 2 + lane));
            }
            if (nBlocks > 7) {
                int b7 = b0 + 7 * BLOCK_BYTES;
                partial +=
                        q7
                                * (keyCacheQ8.getHalfFloat(b7).getFloat32()
                                        * keyCacheQ8.get(b7 + 2 + lane));
            }
            partial += context.simdShuffleDown(partial, 16);
            partial += context.simdShuffleDown(partial, 8);
            partial += context.simdShuffleDown(partial, 4);
            partial += context.simdShuffleDown(partial, 2);
            partial += context.simdShuffleDown(partial, 1);
            float score = context.simdBroadcastFirst(partial) * invSqrt;
            float newM = Math.max(m, score);
            float corr = (m == Float.NEGATIVE_INFINITY) ? 0.0f : TornadoMath.exp(m - newM);
            float e = TornadoMath.exp(score - newM);

            a0 =
                    a0 * corr
                            + e
                                    * (valueCacheQ8.getHalfFloat(b0).getFloat32()
                                            * valueCacheQ8.get(b0 + 2 + lane));
            if (nBlocks > 1) {
                int b1 = b0 + BLOCK_BYTES;
                a1 =
                        a1 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b1).getFloat32()
                                                * valueCacheQ8.get(b1 + 2 + lane));
            }
            if (nBlocks > 2) {
                int b2 = b0 + 2 * BLOCK_BYTES;
                a2 =
                        a2 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b2).getFloat32()
                                                * valueCacheQ8.get(b2 + 2 + lane));
            }
            if (nBlocks > 3) {
                int b3 = b0 + 3 * BLOCK_BYTES;
                a3 =
                        a3 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b3).getFloat32()
                                                * valueCacheQ8.get(b3 + 2 + lane));
            }
            if (nBlocks > 4) {
                int b4 = b0 + 4 * BLOCK_BYTES;
                a4 =
                        a4 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b4).getFloat32()
                                                * valueCacheQ8.get(b4 + 2 + lane));
            }
            if (nBlocks > 5) {
                int b5 = b0 + 5 * BLOCK_BYTES;
                a5 =
                        a5 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b5).getFloat32()
                                                * valueCacheQ8.get(b5 + 2 + lane));
            }
            if (nBlocks > 6) {
                int b6 = b0 + 6 * BLOCK_BYTES;
                a6 =
                        a6 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b6).getFloat32()
                                                * valueCacheQ8.get(b6 + 2 + lane));
            }
            if (nBlocks > 7) {
                int b7 = b0 + 7 * BLOCK_BYTES;
                a7 =
                        a7 * corr
                                + e
                                        * (valueCacheQ8.getHalfFloat(b7).getFloat32()
                                                * valueCacheQ8.get(b7 + 2 + lane));
            }
            l = l * corr + e;
            m = newM;
        }
        float inv = 1.0f / l;
        outBatch.set(qBase, a0 * inv);
        if (nBlocks > 1) {
            outBatch.set(qBase + 32, a1 * inv);
        }
        if (nBlocks > 2) {
            outBatch.set(qBase + 64, a2 * inv);
        }
        if (nBlocks > 3) {
            outBatch.set(qBase + 96, a3 * inv);
        }
        if (nBlocks > 4) {
            outBatch.set(qBase + 128, a4 * inv);
        }
        if (nBlocks > 5) {
            outBatch.set(qBase + 160, a5 * inv);
        }
        if (nBlocks > 6) {
            outBatch.set(qBase + 192, a6 * inv);
        }
        if (nBlocks > 7) {
            outBatch.set(qBase + 224, a7 * inv);
        }
    }
}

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
import uk.ac.manchester.tornado.api.types.vectors.Float4;
import uk.ac.manchester.tornado.api.types.vectors.Half2;
import uk.ac.manchester.tornado.api.utils.QuantizationUtils;

/**
 * Device kernels for native Multi-Token Prediction (MTP / NextN) speculative decoding on {@code
 * qwen4exp}:
 *
 * <ul>
 *   <li>Warp-shared small-batch projections ({@code activeRows <= 4}) reading each weight row from
 *       VRAM once and dotting it against all active rows in registers.
 *   <li>Small-batch MoE routing, routed experts ({@code IQ4_XS}, {@code Q4_0}, {@code Q4_K}, {@code
 *       Q5_K}, {@code Q6_K}, {@code Q8_0}), and weight-sharing shared experts.
 *   <li>NextN {@code eh_proj} input preparation ({@code [enorm(e) ; hnorm_s(h_s)]}), batched
 *       hyper-connection head collapse, on-device batched argmax, and dedicated single-layer {@code
 *       blk.40} KV append / attention.
 *   <li>Inline-checkpointing recurrent verify scans ({@code causalConv1d}, {@code deltaRule},
 *       {@code pleConv}, {@code indexBlockKey}) saving per-step snapshots into {@code
 *       RecurrentStateCheckpoints} for O(1) lossless rollback.
 * </ul>
 */
public final class Qwen4ExpMtpKernels {

    /** Lanes per workgroup for warp-per-row projections and MoE tasks (8 warps of 32 lanes). */
    public static final int LOCAL = 256;

    /** Output rows per 256-lane workgroup (one 32-lane warp per row). */
    public static final int WARP_ROWS = 8;

    /** Lanes per workgroup for attention and indexer tasks. */
    public static final int ATTN_LOCAL = 128;

    /** Lanes per workgroup for elementwise tasks. */
    public static final int ELEM_LOCAL = 128;

    private static final int Q8_0_BLOCK_BYTES = 34;
    private static final int Q4_0_BLOCK_BYTES = 18;
    private static final int IQ4_XS_BLOCK_BYTES = 136;
    private static final int Q4_K_BLOCK_BYTES = 144;
    private static final int Q5_K_BLOCK_BYTES = 176;
    private static final int Q6_K_BLOCK_BYTES = 210;

    private Qwen4ExpMtpKernels() {}

    private static float logistic(float v) {
        return 1.0f / (1.0f + TornadoMath.exp(-v));
    }

    private static float warpSum(KernelContext ctx, float v) {
        v += ctx.simdShuffleDown(v, 16);
        v += ctx.simdShuffleDown(v, 8);
        v += ctx.simdShuffleDown(v, 4);
        v += ctx.simdShuffleDown(v, 2);
        v += ctx.simdShuffleDown(v, 1);
        return v;
    }

    private static float reduceLocal(KernelContext ctx, float[] shared, int localSize) {
        int tid = ctx.localIdx;
        ctx.localBarrier();
        for (int stride = localSize >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                shared[tid] += shared[tid + stride];
            }
            ctx.localBarrier();
        }
        float out = shared[0];
        ctx.localBarrier();
        return out;
    }

    private static void storeSmallBatch(
            FloatArray out,
            int row,
            int rows,
            int active,
            int residual,
            float s0,
            float s1,
            float s2,
            float s3) {
        if (residual != 0) {
            out.set(row, out.get(row) + s0);
            if (active > 1) {
                out.set(rows + row, out.get(rows + row) + s1);
            }
            if (active > 2) {
                out.set(2 * rows + row, out.get(2 * rows + row) + s2);
            }
            if (active > 3) {
                out.set(3 * rows + row, out.get(3 * rows + row) + s3);
            }
        } else {
            out.set(row, s0);
            if (active > 1) {
                out.set(rows + row, s1);
            }
            if (active > 2) {
                out.set(2 * rows + row, s2);
            }
            if (active > 3) {
                out.set(3 * rows + row, s3);
            }
        }
    }

    // ---- weight-sharing small-batch projections (activeRows in 1 .. 4) -------------------------

    /**
     * Batched Q8 block quantization matching {@link
     * TransformerComputeKernelsQ4_0#quantizeActivationQ8Blocks} bit-for-bit across {@code info[1]}
     * active rows. Launch with {@code maxRows * (n / 32)} workgroups of 32 lanes.
     */
    public static void quantizeActivationQ8BlocksBatch(
            KernelContext ctx,
            FloatArray x,
            IntArray quants,
            FloatArray scales,
            IntArray sums,
            int n,
            IntArray info) {
        int blocksPerRow = n >> 5;
        int g = ctx.groupIdx;
        int row = g / blocksPerRow;
        if (row >= info.get(1)) {
            return;
        }
        int lane = ctx.localIdx;
        int base = g << 5;

        float[] shared = ctx.allocateFloatLocalArray(32);
        int[] sharedQuants = ctx.allocateIntLocalArray(32);

        float value = x.get(base + lane);
        shared[lane] = TornadoMath.abs(value);
        ctx.localBarrier();
        for (int stride = 16; stride > 0; stride >>= 1) {
            if (lane < stride) {
                shared[lane] = TornadoMath.max(shared[lane], shared[lane + stride]);
            }
            ctx.localBarrier();
        }
        float maxAbs = shared[0];
        ctx.localBarrier();

        float inverse = maxAbs > 0.0f ? 127.0f / maxAbs : 0.0f;
        float scaled = value * inverse;
        int q = (int) (scaled + (scaled >= 0.0f ? 0.5f : -0.5f));
        q = TornadoMath.min(127, TornadoMath.max(-127, q));
        sharedQuants[lane] = q;
        shared[lane] = q;
        ctx.localBarrier();

        if (lane < 8) {
            int packed =
                    (sharedQuants[lane * 4] & 0xFF)
                            | ((sharedQuants[lane * 4 + 1] & 0xFF) << 8)
                            | ((sharedQuants[lane * 4 + 2] & 0xFF) << 16)
                            | ((sharedQuants[lane * 4 + 3] & 0xFF) << 24);
            quants.set((g << 3) + lane, packed);
        }

        for (int stride = 16; stride > 0; stride >>= 1) {
            if (lane < stride) {
                shared[lane] += shared[lane + stride];
            }
            ctx.localBarrier();
        }
        if (lane == 0) {
            scales.set(g, maxAbs / 127.0f);
            sums.set(g, (int) shared[0]);
        }
    }

    /**
     * DP4A weight-sharing small-batch ({@code <= 4}) projection over a {@code Q8_0 [rows, n]}
     * matrix using activations quantized by {@link #quantizeActivationQ8BlocksBatch}, matching
     * {@link TransformerComputeKernelsQ8_0DP4A} arithmetic so MTP verification stays lossless
     * against DP4A single-token GPU decode.
     */
    public static void smallBatchMatVecQ8_0DP4A(
            KernelContext ctx,
            IntArray xQuants,
            FloatArray xScales,
            FloatArray out,
            ByteArray w,
            int n,
            int rows,
            int residual,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < rows ? row : 0;
        int active = info.get(1);
        int blocks = n >> 5;
        int qRowStride = blocks << 3;
        int rowBlockOffset = safeRow * blocks;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
        for (int b = lane; b < blocks; b += 32) {
            int blockIndex = rowBlockOffset + b;
            float weightScale = w.getHalfFloat(blockIndex * Q8_0_BLOCK_BYTES).getFloat32();
            int odd = blockIndex & 1;
            int base = blockIndex * Q8_0_BLOCK_BYTES - (odd << 1);
            int word = w.getInt(base);
            int qBase = b << 3;
            int d0 = 0;
            int d1 = 0;
            int d2 = 0;
            int d3 = 0;
            for (int g = 0; g < 8; g++) {
                int next = w.getInt(base + 4 + (g << 2));
                int packed = odd != 0 ? next : ((word >>> 16) | (next << 16));
                d0 = QuantizationUtils.dp4a_packed(packed, xQuants.get(qBase + g), d0);
                if (active > 1) {
                    d1 =
                            QuantizationUtils.dp4a_packed(
                                    packed, xQuants.get(qRowStride + qBase + g), d1);
                }
                if (active > 2) {
                    d2 =
                            QuantizationUtils.dp4a_packed(
                                    packed, xQuants.get(2 * qRowStride + qBase + g), d2);
                }
                if (active > 3) {
                    d3 =
                            QuantizationUtils.dp4a_packed(
                                    packed, xQuants.get(3 * qRowStride + qBase + g), d3);
                }
                word = next;
            }
            p0 += weightScale * xScales.get(b) * d0;
            if (active > 1) {
                p1 += weightScale * xScales.get(blocks + b) * d1;
            }
            if (active > 2) {
                p2 += weightScale * xScales.get(2 * blocks + b) * d2;
            }
            if (active > 3) {
                p3 += weightScale * xScales.get(3 * blocks + b) * d3;
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        if (lane == 0 && row < rows) {
            storeSmallBatch(out, row, rows, active, residual, p0, p1, p2, p3);
        }
    }

    /**
     * DP4A weight-sharing small-batch ({@code <= 4}) projection over a {@code Q4_0 [rows, n]}
     * matrix, matching {@link TransformerComputeKernelsQ4_0#matrixVectorGenericQ4_0DP4A}.
     */
    public static void smallBatchMatVecQ4_0DP4A(
            KernelContext ctx,
            IntArray xQuants,
            FloatArray xScales,
            IntArray xSums,
            FloatArray out,
            ByteArray w,
            int n,
            int rows,
            int residual,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < rows ? row : 0;
        int active = info.get(1);
        int blocks = n >> 5;
        int qRowStride = blocks << 3;
        int rowBlockOffset = safeRow * blocks;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
        for (int b = lane; b < blocks; b += 32) {
            int blockByteOffset = (rowBlockOffset + b) * Q4_0_BLOCK_BYTES;
            float weightScale = w.getHalfFloat(blockByteOffset).getFloat32();
            int qBase = b << 3;
            int d0 = 0;
            int d1 = 0;
            int d2 = 0;
            int d3 = 0;
            for (int g = 0; g < 4; g++) {
                int quantOffset = blockByteOffset + 2 + (g << 2);
                int packed =
                        (w.getHalfFloat(quantOffset).getHalfFloatValue() & 0xFFFF)
                                | ((w.getHalfFloat(quantOffset + 2).getHalfFloatValue() & 0xFFFF)
                                        << 16);
                int loNib = packed & 0x0F0F0F0F;
                int hiNib = (packed >>> 4) & 0x0F0F0F0F;
                d0 = QuantizationUtils.dp4a_packed(loNib, xQuants.get(qBase + g), d0);
                d0 = QuantizationUtils.dp4a_packed(hiNib, xQuants.get(qBase + 4 + g), d0);
                if (active > 1) {
                    int q1 = qRowStride + qBase;
                    d1 = QuantizationUtils.dp4a_packed(loNib, xQuants.get(q1 + g), d1);
                    d1 = QuantizationUtils.dp4a_packed(hiNib, xQuants.get(q1 + 4 + g), d1);
                }
                if (active > 2) {
                    int q2 = 2 * qRowStride + qBase;
                    d2 = QuantizationUtils.dp4a_packed(loNib, xQuants.get(q2 + g), d2);
                    d2 = QuantizationUtils.dp4a_packed(hiNib, xQuants.get(q2 + 4 + g), d2);
                }
                if (active > 3) {
                    int q3 = 3 * qRowStride + qBase;
                    d3 = QuantizationUtils.dp4a_packed(loNib, xQuants.get(q3 + g), d3);
                    d3 = QuantizationUtils.dp4a_packed(hiNib, xQuants.get(q3 + 4 + g), d3);
                }
            }
            p0 += weightScale * xScales.get(b) * (d0 - 8 * xSums.get(b));
            if (active > 1) {
                p1 += weightScale * xScales.get(blocks + b) * (d1 - 8 * xSums.get(blocks + b));
            }
            if (active > 2) {
                p2 +=
                        weightScale
                                * xScales.get(2 * blocks + b)
                                * (d2 - 8 * xSums.get(2 * blocks + b));
            }
            if (active > 3) {
                p3 +=
                        weightScale
                                * xScales.get(3 * blocks + b)
                                * (d3 - 8 * xSums.get(3 * blocks + b));
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        if (lane == 0 && row < rows) {
            storeSmallBatch(out, row, rows, active, residual, p0, p1, p2, p3);
        }
    }

    private static int iq4XsKvalues4(int q4) {
        return (TransformerComputeKernelsIQ4_XS.kvalue(q4 & 0xF) & 0xFF)
                | ((TransformerComputeKernelsIQ4_XS.kvalue((q4 >>> 8) & 0xF) & 0xFF) << 8)
                | ((TransformerComputeKernelsIQ4_XS.kvalue((q4 >>> 16) & 0xF) & 0xFF) << 16)
                | ((TransformerComputeKernelsIQ4_XS.kvalue((q4 >>> 24) & 0xF) & 0xFF) << 24);
    }

    /**
     * DP4A weight-sharing small-batch ({@code <= 4}) projection over an {@code IQ4_XS [rows, n]}
     * matrix, matching {@link TransformerComputeKernelsIQ4_XS#matrixVectorGenericIQ4_XSDP4A}.
     */
    public static void smallBatchMatVecIQ4_XSDP4A(
            KernelContext ctx,
            IntArray xQuants,
            FloatArray xScales,
            FloatArray out,
            ByteArray w,
            int n,
            int rows,
            int residual,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < rows ? row : 0;
        int active = info.get(1);
        int groups = n >> 5;
        int qRowStride = groups << 3;
        int rowByteOffset = safeRow * (n >> 8) * IQ4_XS_BLOCK_BYTES;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
        for (int grp = lane; grp < groups; grp += 32) {
            int blockByteOffset = rowByteOffset + (grp >> 3) * IQ4_XS_BLOCK_BYTES;
            int g = grp & 7;
            float scale = TransformerComputeKernelsIQ4_XS.groupScale(w, blockByteOffset, g);
            int qBase = grp << 3;
            int d0 = 0;
            int d1 = 0;
            int d2 = 0;
            int d3 = 0;
            for (int q = 0; q < 4; q++) {
                int quantOffset = blockByteOffset + 8 + (g << 4) + (q << 2);
                int packed =
                        (w.getHalfFloat(quantOffset).getHalfFloatValue() & 0xFFFF)
                                | ((w.getHalfFloat(quantOffset + 2).getHalfFloatValue() & 0xFFFF)
                                        << 16);
                int kvLo = iq4XsKvalues4(packed & 0x0F0F0F0F);
                int kvHi = iq4XsKvalues4((packed >>> 4) & 0x0F0F0F0F);
                d0 = QuantizationUtils.dp4a_packed(kvLo, xQuants.get(qBase + q), d0);
                d0 = QuantizationUtils.dp4a_packed(kvHi, xQuants.get(qBase + 4 + q), d0);
                if (active > 1) {
                    int q1 = qRowStride + qBase;
                    d1 = QuantizationUtils.dp4a_packed(kvLo, xQuants.get(q1 + q), d1);
                    d1 = QuantizationUtils.dp4a_packed(kvHi, xQuants.get(q1 + 4 + q), d1);
                }
                if (active > 2) {
                    int q2 = 2 * qRowStride + qBase;
                    d2 = QuantizationUtils.dp4a_packed(kvLo, xQuants.get(q2 + q), d2);
                    d2 = QuantizationUtils.dp4a_packed(kvHi, xQuants.get(q2 + 4 + q), d2);
                }
                if (active > 3) {
                    int q3 = 3 * qRowStride + qBase;
                    d3 = QuantizationUtils.dp4a_packed(kvLo, xQuants.get(q3 + q), d3);
                    d3 = QuantizationUtils.dp4a_packed(kvHi, xQuants.get(q3 + 4 + q), d3);
                }
            }
            p0 += scale * xScales.get(grp) * d0;
            if (active > 1) {
                p1 += scale * xScales.get(groups + grp) * d1;
            }
            if (active > 2) {
                p2 += scale * xScales.get(2 * groups + grp) * d2;
            }
            if (active > 3) {
                p3 += scale * xScales.get(3 * groups + grp) * d3;
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        if (lane == 0 && row < rows) {
            storeSmallBatch(out, row, rows, active, residual, p0, p1, p2, p3);
        }
    }

    private static int q5KScaleAndMin(ByteArray w, int scalesBase, int subBlock) {
        if (subBlock < 4) {
            return ((w.get(scalesBase + subBlock) & 63) << 8)
                    | (w.get(scalesBase + subBlock + 4) & 63);
        }
        int lowScale = w.get(scalesBase + subBlock + 4) & 0xFF;
        int highScale = w.get(scalesBase + subBlock - 4) & 0xFF;
        int sc = (lowScale & 0xF) | ((highScale >> 6) << 4);
        int m = ((lowScale >> 4) & 0xF) | (((w.get(scalesBase + subBlock) & 0xFF) >> 6) << 4);
        return (sc << 8) | m;
    }

    /**
     * DP4A weight-sharing small-batch ({@code <= 4}) projection over a {@code Q5_K [rows, n]}
     * matrix, matching {@link
     * TransformerComputeKernelsQ5_K#matrixVectorGenericWithResidualQ5_KDP4A}.
     */
    public static void smallBatchMatVecQ5_KDP4A(
            KernelContext ctx,
            IntArray xQuants,
            FloatArray xScales,
            IntArray xSums,
            FloatArray out,
            ByteArray w,
            int n,
            int rows,
            int residual,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < rows ? row : 0;
        int active = info.get(1);
        int subBlocks = n >> 5;
        int qRowStride = subBlocks << 3;
        int rowBlockOffset = safeRow * (n >> 8);
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
        for (int sb = lane; sb < subBlocks; sb += 32) {
            int block = sb >> 3;
            int subInBlock = sb & 7;
            int blockByteOffset = (rowBlockOffset + block) * Q5_K_BLOCK_BYTES;
            float d = w.getHalfFloat(blockByteOffset).getFloat32();
            float dmin = w.getHalfFloat(blockByteOffset + 2).getFloat32();
            int packedScale = q5KScaleAndMin(w, blockByteOffset + 4, subInBlock);
            float scale = d * (packedScale >> 8);
            float minimum = dmin * (packedScale & 0xFF);

            int pairIndex = subInBlock >> 1;
            int highNibble = subInBlock & 1;
            int qsBase = blockByteOffset + 48 + pairIndex * 32;
            int qhBase = blockByteOffset + 16;
            int bitShift = pairIndex * 2 + highNibble;
            int qBase = sb << 3;
            int d0 = 0;
            int d1 = 0;
            int d2 = 0;
            int d3 = 0;
            for (int g = 0; g < 8; g++) {
                int t = g << 2;
                int qs = w.getInt(qsBase + t);
                int packedWeights = highNibble == 1 ? ((qs >>> 4) & 0x0F0F0F0F) : (qs & 0x0F0F0F0F);
                int qh = w.getInt(qhBase + t);
                packedWeights |= ((qh >>> bitShift) & 0x01010101) << 4;
                d0 = QuantizationUtils.dp4a_packed(packedWeights, xQuants.get(qBase + g), d0);
                if (active > 1) {
                    d1 =
                            QuantizationUtils.dp4a_packed(
                                    packedWeights, xQuants.get(qRowStride + qBase + g), d1);
                }
                if (active > 2) {
                    d2 =
                            QuantizationUtils.dp4a_packed(
                                    packedWeights, xQuants.get(2 * qRowStride + qBase + g), d2);
                }
                if (active > 3) {
                    d3 =
                            QuantizationUtils.dp4a_packed(
                                    packedWeights, xQuants.get(3 * qRowStride + qBase + g), d3);
                }
            }
            p0 += xScales.get(sb) * (scale * d0 - minimum * xSums.get(sb));
            if (active > 1) {
                int s1 = subBlocks + sb;
                p1 += xScales.get(s1) * (scale * d1 - minimum * xSums.get(s1));
            }
            if (active > 2) {
                int s2 = 2 * subBlocks + sb;
                p2 += xScales.get(s2) * (scale * d2 - minimum * xSums.get(s2));
            }
            if (active > 3) {
                int s3 = 3 * subBlocks + sb;
                p3 += xScales.get(s3) * (scale * d3 - minimum * xSums.get(s3));
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        if (lane == 0 && row < rows) {
            storeSmallBatch(out, row, rows, active, residual, p0, p1, p2, p3);
        }
    }

    /**
     * Fused small-batch ({@code <= 4}) projection for two {@code Q8_0} matrices sharing the same
     * input {@code x} (e.g. {@code hc_down [lowRank, hcDim]} and {@code hc_inj [hc, hcDim]}), one
     * full {@value #LOCAL}-lane workgroup per output row. Launch with {@code (rowsA + rowsB)}
     * workgroups of {@value #LOCAL} lanes so all 64 CUs stay saturated instead of launching a tiny
     * 1-workgroup {@code hc_inj} kernel.
     */
    public static void smallBatchMatVecQ8_0PairGroup(
            KernelContext ctx,
            FloatArray x,
            FloatArray outA,
            ByteArray wA,
            int rowsA,
            FloatArray outB,
            ByteArray wB,
            int rowsB,
            int n,
            IntArray info) {
        int r = ctx.groupIdx;
        if (r >= rowsA + rowsB) {
            return;
        }
        int tid = ctx.localIdx;
        int lane = tid & 31;
        int warp = tid >> 5;
        int active = info.get(1);
        int blocks = n >> 5;
        int quarter = (lane & 3) << 3;
        boolean isA = r < rowsA;
        int localRow = isA ? r : (r - rowsA);
        int rowAt = localRow * blocks * Q8_0_BLOCK_BYTES;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
        for (int b = tid >> 2; b < blocks; b += LOCAL >> 2) {
            int at = rowAt + b * Q8_0_BLOCK_BYTES;
            float scale;
            int w0, w1, w2, w3;
            int q = at + 2 + quarter;
            if (isA) {
                scale = wA.getHalfFloat(at).getFloat32();
                w0 = wA.getHalfFloat(q).getHalfFloatValue();
                w1 = wA.getHalfFloat(q + 2).getHalfFloatValue();
                w2 = wA.getHalfFloat(q + 4).getHalfFloatValue();
                w3 = wA.getHalfFloat(q + 6).getHalfFloatValue();
            } else {
                scale = wB.getHalfFloat(at).getFloat32();
                w0 = wB.getHalfFloat(q).getHalfFloatValue();
                w1 = wB.getHalfFloat(q + 2).getHalfFloatValue();
                w2 = wB.getHalfFloat(q + 4).getHalfFloatValue();
                w3 = wB.getHalfFloat(q + 6).getHalfFloatValue();
            }
            float q0 = (w0 << 24) >> 24;
            float q1 = (w0 << 16) >> 24;
            float q2 = (w1 << 24) >> 24;
            float q3 = (w1 << 16) >> 24;
            float q4 = (w2 << 24) >> 24;
            float q5 = (w2 << 16) >> 24;
            float q6 = (w3 << 24) >> 24;
            float q7 = (w3 << 16) >> 24;
            int xOff = (b << 5) + quarter;
            Float4 lo = x.getFloat4(xOff);
            Float4 hi = x.getFloat4(xOff + 4);
            p0 +=
                    scale
                            * (q0 * lo.getX()
                                    + q1 * lo.getY()
                                    + q2 * lo.getZ()
                                    + q3 * lo.getW()
                                    + q4 * hi.getX()
                                    + q5 * hi.getY()
                                    + q6 * hi.getZ()
                                    + q7 * hi.getW());
            if (active > 1) {
                lo = x.getFloat4(n + xOff);
                hi = x.getFloat4(n + xOff + 4);
                p1 +=
                        scale
                                * (q0 * lo.getX()
                                        + q1 * lo.getY()
                                        + q2 * lo.getZ()
                                        + q3 * lo.getW()
                                        + q4 * hi.getX()
                                        + q5 * hi.getY()
                                        + q6 * hi.getZ()
                                        + q7 * hi.getW());
            }
            if (active > 2) {
                lo = x.getFloat4(2 * n + xOff);
                hi = x.getFloat4(2 * n + xOff + 4);
                p2 +=
                        scale
                                * (q0 * lo.getX()
                                        + q1 * lo.getY()
                                        + q2 * lo.getZ()
                                        + q3 * lo.getW()
                                        + q4 * hi.getX()
                                        + q5 * hi.getY()
                                        + q6 * hi.getZ()
                                        + q7 * hi.getW());
            }
            if (active > 3) {
                lo = x.getFloat4(3 * n + xOff);
                hi = x.getFloat4(3 * n + xOff + 4);
                p3 +=
                        scale
                                * (q0 * lo.getX()
                                        + q1 * lo.getY()
                                        + q2 * lo.getZ()
                                        + q3 * lo.getW()
                                        + q4 * hi.getX()
                                        + q5 * hi.getY()
                                        + q6 * hi.getZ()
                                        + q7 * hi.getW());
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        float[] sums = ctx.allocateFloatLocalArray(32);
        if (lane == 0) {
            sums[warp] = p0;
            sums[8 + warp] = p1;
            sums[16 + warp] = p2;
            sums[24 + warp] = p3;
        }
        ctx.localBarrier();
        if (tid == 0) {
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (int w = 0; w < 8; w++) {
                s0 += sums[w];
                s1 += sums[8 + w];
                s2 += sums[16 + w];
                s3 += sums[24 + w];
            }
            if (isA) {
                storeSmallBatch(outA, localRow, rowsA, active, 0, s0, s1, s2, s3);
            } else {
                storeSmallBatch(outB, localRow, rowsB, active, 0, s0, s1, s2, s3);
            }
        }
    }

    /**
     * Fused {@code ssm_alpha + ssm_beta + decayAndBeta} for {@code F32} alpha/beta weights across
     * {@code active <= 4} verify rows, one {@value #LOCAL}-lane workgroup per value head.
     * Eliminates two dispatches and halves {@code xb} reads per recurrent layer.
     */
    public static void ssmAlphaBetaDecaySmallBatchF32(
            KernelContext ctx,
            FloatArray xb,
            FloatArray alphaW,
            FloatArray betaW,
            FloatArray dtBias,
            FloatArray aParam,
            FloatArray alphaOut,
            FloatArray betaOut,
            int dim,
            int valHeads,
            IntArray info) {
        int head = ctx.groupIdx;
        if (head >= valHeads) {
            return;
        }
        int tid = ctx.localIdx;
        int lane = tid & 31;
        int warp = tid >> 5;
        int active = info.get(1);
        int base = head * dim;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        for (int k = tid; k < dim; k += LOCAL) {
            float wa = alphaW.get(base + k);
            float wb = betaW.get(base + k);
            float x0 = xb.get(k);
            a0 += wa * x0;
            b0 += wb * x0;
            if (active > 1) {
                float x1 = xb.get(dim + k);
                a1 += wa * x1;
                b1 += wb * x1;
            }
            if (active > 2) {
                float x2 = xb.get(2 * dim + k);
                a2 += wa * x2;
                b2 += wb * x2;
            }
            if (active > 3) {
                float x3 = xb.get(3 * dim + k);
                a3 += wa * x3;
                b3 += wb * x3;
            }
        }
        a0 = warpSum(ctx, a0);
        b0 = warpSum(ctx, b0);
        if (active > 1) {
            a1 = warpSum(ctx, a1);
            b1 = warpSum(ctx, b1);
        }
        if (active > 2) {
            a2 = warpSum(ctx, a2);
            b2 = warpSum(ctx, b2);
        }
        if (active > 3) {
            a3 = warpSum(ctx, a3);
            b3 = warpSum(ctx, b3);
        }
        float[] sums = ctx.allocateFloatLocalArray(64);
        if (lane == 0) {
            sums[warp] = a0;
            sums[8 + warp] = a1;
            sums[16 + warp] = a2;
            sums[24 + warp] = a3;
            sums[32 + warp] = b0;
            sums[40 + warp] = b1;
            sums[48 + warp] = b2;
            sums[56 + warp] = b3;
        }
        ctx.localBarrier();
        if (tid == 0) {
            float bias = dtBias.get(head);
            float aScale = aParam.get(head);
            for (int t = 0; t < active; t++) {
                float sa = 0.0f;
                float sb = 0.0f;
                int aOff = t * 8;
                int bOff = 32 + t * 8;
                for (int w = 0; w < 8; w++) {
                    sa += sums[aOff + w];
                    sb += sums[bOff + w];
                }
                int dst = t * valHeads + head;
                betaOut.set(dst, logistic(sb));
                float biased = sa + bias;
                float sp =
                        biased > 20.0f ? biased : TornadoMath.log(1.0f + TornadoMath.exp(biased));
                alphaOut.set(dst, TornadoMath.exp(aScale * sp));
            }
        }
    }

    /**
     * {@code out[t, r] (+)= w[r] . x[t]} for {@code t in 0 .. info[1] - 1} ({@code <= 4}) over a
     * {@code Q8_0 [rows, n]} matrix, loading every weight block once per warp.
     */
    public static void smallBatchMatVecQ8_0(
            KernelContext ctx,
            FloatArray x,
            FloatArray out,
            ByteArray w,
            int n,
            int rows,
            int residual,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < rows ? row : 0;
        int active = info.get(1);
        int blocks = n >> 5;
        int rowAt = safeRow * blocks * Q8_0_BLOCK_BYTES;
        int quarter = (lane & 3) << 3;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
        for (int b = lane >> 2; b < blocks; b += 8) {
            int at = rowAt + b * Q8_0_BLOCK_BYTES;
            float scale = w.getHalfFloat(at).getFloat32();
            int q = at + 2 + quarter;
            int w0 = w.getHalfFloat(q).getHalfFloatValue();
            int w1 = w.getHalfFloat(q + 2).getHalfFloatValue();
            int w2 = w.getHalfFloat(q + 4).getHalfFloatValue();
            int w3 = w.getHalfFloat(q + 6).getHalfFloatValue();
            float q0 = (w0 << 24) >> 24;
            float q1 = (w0 << 16) >> 24;
            float q2 = (w1 << 24) >> 24;
            float q3 = (w1 << 16) >> 24;
            float q4 = (w2 << 24) >> 24;
            float q5 = (w2 << 16) >> 24;
            float q6 = (w3 << 24) >> 24;
            float q7 = (w3 << 16) >> 24;
            int xOff = (b << 5) + quarter;
            Float4 lo = x.getFloat4(xOff);
            Float4 hi = x.getFloat4(xOff + 4);
            p0 +=
                    scale
                            * (q0 * lo.getX()
                                    + q1 * lo.getY()
                                    + q2 * lo.getZ()
                                    + q3 * lo.getW()
                                    + q4 * hi.getX()
                                    + q5 * hi.getY()
                                    + q6 * hi.getZ()
                                    + q7 * hi.getW());
            if (active > 1) {
                lo = x.getFloat4(n + xOff);
                hi = x.getFloat4(n + xOff + 4);
                p1 +=
                        scale
                                * (q0 * lo.getX()
                                        + q1 * lo.getY()
                                        + q2 * lo.getZ()
                                        + q3 * lo.getW()
                                        + q4 * hi.getX()
                                        + q5 * hi.getY()
                                        + q6 * hi.getZ()
                                        + q7 * hi.getW());
            }
            if (active > 2) {
                lo = x.getFloat4(2 * n + xOff);
                hi = x.getFloat4(2 * n + xOff + 4);
                p2 +=
                        scale
                                * (q0 * lo.getX()
                                        + q1 * lo.getY()
                                        + q2 * lo.getZ()
                                        + q3 * lo.getW()
                                        + q4 * hi.getX()
                                        + q5 * hi.getY()
                                        + q6 * hi.getZ()
                                        + q7 * hi.getW());
            }
            if (active > 3) {
                lo = x.getFloat4(3 * n + xOff);
                hi = x.getFloat4(3 * n + xOff + 4);
                p3 +=
                        scale
                                * (q0 * lo.getX()
                                        + q1 * lo.getY()
                                        + q2 * lo.getZ()
                                        + q3 * lo.getW()
                                        + q4 * hi.getX()
                                        + q5 * hi.getY()
                                        + q6 * hi.getZ()
                                        + q7 * hi.getW());
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        if (lane == 0 && row < rows) {
            storeSmallBatch(out, row, rows, active, residual, p0, p1, p2, p3);
        }
    }

    /**
     * {@code out[t, r] (+)= w[r] . x[t]} for {@code t in 0 .. info[1] - 1} ({@code <= 4}) over a
     * {@code Q4_0 [rows, n]} matrix (used by {@code blk.40} MTP tensors). Four lanes split each
     * 32-weight Q4_0 block: lane quarter {@code q = (lane & 3) << 2} handles elements {@code
     * q..q+3} (low nibbles) and {@code 16+q..19+q} (high nibbles).
     */
    public static void smallBatchMatVecQ4_0(
            KernelContext ctx,
            FloatArray x,
            FloatArray out,
            ByteArray w,
            int n,
            int rows,
            int residual,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < rows ? row : 0;
        int active = info.get(1);
        int blocks = n >> 5;
        int rowAt = safeRow * blocks * Q4_0_BLOCK_BYTES;
        int quarter = (lane & 3) << 2;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
        for (int b = lane >> 2; b < blocks; b += 8) {
            int at = rowAt + b * Q4_0_BLOCK_BYTES;
            float scale = w.getHalfFloat(at).getFloat32();
            int q = at + 2 + quarter;
            int h0 = w.getHalfFloat(q).getHalfFloatValue() & 0xFFFF;
            int h1 = w.getHalfFloat(q + 2).getHalfFloatValue() & 0xFFFF;
            int b0 = h0 & 0xFF;
            int b1 = (h0 >>> 8) & 0xFF;
            int b2 = h1 & 0xFF;
            int b3 = (h1 >>> 8) & 0xFF;
            float l0 = (b0 & 0x0F) - 8;
            float l1 = (b1 & 0x0F) - 8;
            float l2 = (b2 & 0x0F) - 8;
            float l3 = (b3 & 0x0F) - 8;
            float u0 = ((b0 >>> 4) & 0x0F) - 8;
            float u1 = ((b1 >>> 4) & 0x0F) - 8;
            float u2 = ((b2 >>> 4) & 0x0F) - 8;
            float u3 = ((b3 >>> 4) & 0x0F) - 8;
            int xOff = (b << 5) + quarter;
            Float4 lo = x.getFloat4(xOff);
            Float4 hi = x.getFloat4(xOff + 16);
            p0 +=
                    scale
                            * (l0 * lo.getX()
                                    + l1 * lo.getY()
                                    + l2 * lo.getZ()
                                    + l3 * lo.getW()
                                    + u0 * hi.getX()
                                    + u1 * hi.getY()
                                    + u2 * hi.getZ()
                                    + u3 * hi.getW());
            if (active > 1) {
                lo = x.getFloat4(n + xOff);
                hi = x.getFloat4(n + xOff + 16);
                p1 +=
                        scale
                                * (l0 * lo.getX()
                                        + l1 * lo.getY()
                                        + l2 * lo.getZ()
                                        + l3 * lo.getW()
                                        + u0 * hi.getX()
                                        + u1 * hi.getY()
                                        + u2 * hi.getZ()
                                        + u3 * hi.getW());
            }
            if (active > 2) {
                lo = x.getFloat4(2 * n + xOff);
                hi = x.getFloat4(2 * n + xOff + 16);
                p2 +=
                        scale
                                * (l0 * lo.getX()
                                        + l1 * lo.getY()
                                        + l2 * lo.getZ()
                                        + l3 * lo.getW()
                                        + u0 * hi.getX()
                                        + u1 * hi.getY()
                                        + u2 * hi.getZ()
                                        + u3 * hi.getW());
            }
            if (active > 3) {
                lo = x.getFloat4(3 * n + xOff);
                hi = x.getFloat4(3 * n + xOff + 16);
                p3 +=
                        scale
                                * (l0 * lo.getX()
                                        + l1 * lo.getY()
                                        + l2 * lo.getZ()
                                        + l3 * lo.getW()
                                        + u0 * hi.getX()
                                        + u1 * hi.getY()
                                        + u2 * hi.getZ()
                                        + u3 * hi.getW());
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        if (lane == 0 && row < rows) {
            storeSmallBatch(out, row, rows, active, residual, p0, p1, p2, p3);
        }
    }

    /** Small-batch ({@code <= 4}) projection over an {@code F16 [rows, n]} matrix. */
    public static void smallBatchMatVecF16(
            KernelContext ctx,
            FloatArray x,
            FloatArray out,
            HalfFloatArray w,
            int n,
            int rows,
            int residual,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < rows ? row : 0;
        int active = info.get(1);
        int rowBase = safeRow * n;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
        for (int k = lane; k < n; k += 32) {
            float wv = w.get(rowBase + k).getFloat32();
            p0 += wv * x.get(k);
            if (active > 1) {
                p1 += wv * x.get(n + k);
            }
            if (active > 2) {
                p2 += wv * x.get(2 * n + k);
            }
            if (active > 3) {
                p3 += wv * x.get(3 * n + k);
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        if (lane == 0 && row < rows) {
            storeSmallBatch(out, row, rows, active, residual, p0, p1, p2, p3);
        }
    }

    /** Small-batch ({@code <= 4}) projection over an {@code F32 [rows, n]} matrix. */
    public static void smallBatchMatVecF32(
            KernelContext ctx,
            FloatArray x,
            FloatArray out,
            FloatArray w,
            int n,
            int rows,
            int residual,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < rows ? row : 0;
        int active = info.get(1);
        int rowBase = safeRow * n;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
        for (int k = lane; k < n; k += 32) {
            float wv = w.get(rowBase + k);
            p0 += wv * x.get(k);
            if (active > 1) {
                p1 += wv * x.get(n + k);
            }
            if (active > 2) {
                p2 += wv * x.get(2 * n + k);
            }
            if (active > 3) {
                p3 += wv * x.get(3 * n + k);
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        if (lane == 0 && row < rows) {
            storeSmallBatch(out, row, rows, active, residual, p0, p1, p2, p3);
        }
    }

    /** Small-batch ({@code <= 4}) projection over a {@code Q6_K [rows, n]} matrix. */
    public static void smallBatchMatVecQ6_K(
            KernelContext ctx,
            FloatArray x,
            FloatArray out,
            ByteArray w,
            int n,
            int rows,
            int residual,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < rows ? row : 0;
        int active = info.get(1);
        int blocks = n >> 8;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
        for (int k = lane; k < n; k += 32) {
            int blk = safeRow * blocks + (k >> 8);
            float wv = TransformerComputeKernelsQ6_K.decode(w, blk * Q6_K_BLOCK_BYTES, k & 255);
            p0 += wv * x.get(k);
            if (active > 1) {
                p1 += wv * x.get(n + k);
            }
            if (active > 2) {
                p2 += wv * x.get(2 * n + k);
            }
            if (active > 3) {
                p3 += wv * x.get(3 * n + k);
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        if (lane == 0 && row < rows) {
            storeSmallBatch(out, row, rows, active, residual, p0, p1, p2, p3);
        }
    }

    /** Small-batch ({@code <= 4}) projection over a {@code Q5_K [rows, n]} matrix. */
    public static void smallBatchMatVecQ5_K(
            KernelContext ctx,
            FloatArray x,
            FloatArray out,
            ByteArray w,
            int n,
            int rows,
            int residual,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < rows ? row : 0;
        int active = info.get(1);
        int blocks = n >> 8;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
        for (int k = lane; k < n; k += 32) {
            int blk = safeRow * blocks + (k >> 8);
            float wv = TransformerComputeKernelsQ5_K.decode(w, blk * Q5_K_BLOCK_BYTES, k & 255);
            p0 += wv * x.get(k);
            if (active > 1) {
                p1 += wv * x.get(n + k);
            }
            if (active > 2) {
                p2 += wv * x.get(2 * n + k);
            }
            if (active > 3) {
                p3 += wv * x.get(3 * n + k);
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        if (lane == 0 && row < rows) {
            storeSmallBatch(out, row, rows, active, residual, p0, p1, p2, p3);
        }
    }

    /** Small-batch ({@code <= 4}) projection over a {@code Q4_K [rows, n]} matrix. */
    public static void smallBatchMatVecQ4_K(
            KernelContext ctx,
            FloatArray x,
            FloatArray out,
            ByteArray w,
            int n,
            int rows,
            int residual,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < rows ? row : 0;
        int active = info.get(1);
        int blocks = n >> 8;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
        for (int k = lane; k < n; k += 32) {
            int blk = safeRow * blocks + (k >> 8);
            float wv = TransformerComputeKernelsQ4_K.decode(w, blk * Q4_K_BLOCK_BYTES, k & 255);
            p0 += wv * x.get(k);
            if (active > 1) {
                p1 += wv * x.get(n + k);
            }
            if (active > 2) {
                p2 += wv * x.get(2 * n + k);
            }
            if (active > 3) {
                p3 += wv * x.get(3 * n + k);
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        if (lane == 0 && row < rows) {
            storeSmallBatch(out, row, rows, active, residual, p0, p1, p2, p3);
        }
    }

    /** Small-batch ({@code <= 4}) projection over an {@code IQ4_XS [rows, n]} matrix. */
    public static void smallBatchMatVecIQ4_XS(
            KernelContext ctx,
            FloatArray x,
            FloatArray out,
            ByteArray w,
            int n,
            int rows,
            int residual,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < rows ? row : 0;
        int active = info.get(1);
        int blocks = n >> 8;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
        for (int k = lane; k < n; k += 32) {
            int blk = safeRow * blocks + (k >> 8);
            float wv = TransformerComputeKernelsIQ4_XS.decode(w, blk * IQ4_XS_BLOCK_BYTES, k & 255);
            p0 += wv * x.get(k);
            if (active > 1) {
                p1 += wv * x.get(n + k);
            }
            if (active > 2) {
                p2 += wv * x.get(2 * n + k);
            }
            if (active > 3) {
                p3 += wv * x.get(3 * n + k);
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        if (lane == 0 && row < rows) {
            storeSmallBatch(out, row, rows, active, residual, p0, p1, p2, p3);
        }
    }

    // ---- small-batch MoE (routing, routed experts, shared expert) ------------------------------

    /**
     * Computes MoE router logits {@code [active, nExperts]} and shared-expert gate {@code
     * sigmoid(sharedGateW . xb[t])} for {@code t in 0 .. info[1] - 1} ({@code <= 4}). Launch with
     * {@code ceil((nExperts + 1) / WARP_ROWS) * LOCAL} threads (row {@code nExperts} is the shared
     * gate vector).
     */
    public static void routerAndSharedGateSmallBatch(
            KernelContext ctx,
            FloatArray xb,
            FloatArray routerW,
            FloatArray sharedGateW,
            FloatArray routerLogits,
            FloatArray sharedGate,
            int dim,
            int nExperts,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int active = info.get(1);
        boolean isShared = row == nExperts;
        int safeExp = row < nExperts ? row : 0;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
        if (isShared) {
            for (int k = lane; k < dim; k += 32) {
                float wv = sharedGateW.get(k);
                p0 += wv * xb.get(k);
                if (active > 1) {
                    p1 += wv * xb.get(dim + k);
                }
                if (active > 2) {
                    p2 += wv * xb.get(2 * dim + k);
                }
                if (active > 3) {
                    p3 += wv * xb.get(3 * dim + k);
                }
            }
        } else {
            int base = safeExp * dim;
            for (int k = lane; k < dim; k += 32) {
                float wv = routerW.get(base + k);
                p0 += wv * xb.get(k);
                if (active > 1) {
                    p1 += wv * xb.get(dim + k);
                }
                if (active > 2) {
                    p2 += wv * xb.get(2 * dim + k);
                }
                if (active > 3) {
                    p3 += wv * xb.get(3 * dim + k);
                }
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        if (lane == 0) {
            if (isShared) {
                sharedGate.set(0, logistic(p0));
                if (active > 1) {
                    sharedGate.set(1, logistic(p1));
                }
                if (active > 2) {
                    sharedGate.set(2, logistic(p2));
                }
                if (active > 3) {
                    sharedGate.set(3, logistic(p3));
                }
            } else if (row < nExperts) {
                routerLogits.set(row, p0);
                if (active > 1) {
                    routerLogits.set(nExperts + row, p1);
                }
                if (active > 2) {
                    routerLogits.set(2 * nExperts + row, p2);
                }
                if (active > 3) {
                    routerLogits.set(3 * nExperts + row, p3);
                }
            }
        }
    }

    /**
     * Workgroup-parallel top-K expert selection from raw router logits + normalization over the
     * kept experts per active token row using LDS ({@code nExperts <= 512}), matching {@link
     * Qwen35MoeKernels#routerTopK} selection order and tie-breaking (smaller expert index wins)
     * exactly. Launch with {@code maxRows} workgroups of {@value #ATTN_LOCAL} lanes.
     */
    public static void routerTopKSmallBatchFast(
            KernelContext ctx,
            FloatArray routerLogits,
            IntArray selected,
            FloatArray weights,
            int nExperts,
            int used,
            IntArray info) {
        int row = ctx.groupIdx;
        if (row >= info.get(1)) {
            return;
        }
        int tid = ctx.localIdx;
        int base = row * nExperts;
        float[] scores = ctx.allocateFloatLocalArray(512);
        float[] redVal = ctx.allocateFloatLocalArray(ATTN_LOCAL);
        int[] redIdx = ctx.allocateIntLocalArray(ATTN_LOCAL);

        for (int e = tid; e < nExperts; e += ATTN_LOCAL) {
            scores[e] = routerLogits.get(base + e);
        }
        ctx.localBarrier();

        int selBase = row * used;
        float top = 0.0f;
        float total = 0.0f;
        for (int k = 0; k < used; k++) {
            float best = Float.NEGATIVE_INFINITY;
            int bestE = nExperts;
            for (int e = tid; e < nExperts; e += ATTN_LOCAL) {
                float s = scores[e];
                if (s > best || (s == best && e < bestE)) {
                    best = s;
                    bestE = e;
                }
            }
            redVal[tid] = best;
            redIdx[tid] = bestE;
            ctx.localBarrier();
            for (int stride = ATTN_LOCAL >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    float oS = redVal[tid + stride];
                    int oE = redIdx[tid + stride];
                    if (oS > redVal[tid] || (oS == redVal[tid] && oE < redIdx[tid])) {
                        redVal[tid] = oS;
                        redIdx[tid] = oE;
                    }
                }
                ctx.localBarrier();
            }
            if (tid == 0) {
                int chosen = redIdx[0];
                float maxScore = redVal[0];
                if (k == 0) {
                    top = maxScore;
                }
                float w = TornadoMath.exp(maxScore - top);
                selected.set(selBase + k, chosen);
                weights.set(selBase + k, w);
                if (chosen < nExperts) {
                    scores[chosen] = Float.NEGATIVE_INFINITY;
                }
                total += w;
            }
            ctx.localBarrier();
        }
        if (tid == 0) {
            for (int k = 0; k < used; k++) {
                weights.set(selBase + k, weights.get(selBase + k) / total);
            }
        }
    }

    /**
     * Top-K expert selection from raw router logits + normalization over the kept experts per
     * active token row, matching {@link Qwen35MoeKernels#routerTopK} exactly. Launch with {@code
     * maxRows} single-thread workgroups.
     */
    public static void routerTopKSmallBatch(
            KernelContext ctx,
            FloatArray routerLogits,
            IntArray selected,
            FloatArray weights,
            int nExperts,
            int used,
            IntArray info) {
        int row = ctx.groupIdx;
        if (row >= info.get(1) || ctx.localIdx != 0) {
            return;
        }
        int base = row * nExperts;
        int selBase = row * used;
        float top = 0.0f;
        float total = 0.0f;
        for (int k = 0; k < used; k++) {
            int best = nExperts;
            float bestS = Float.NEGATIVE_INFINITY;
            for (int e = 0; e < nExperts; e++) {
                float s = routerLogits.get(base + e);
                if (s > bestS || (s == bestS && e < best)) {
                    bestS = s;
                    best = e;
                }
            }
            if (k == 0) {
                top = bestS;
            }
            float w = TornadoMath.exp(bestS - top);
            selected.set(selBase + k, best);
            weights.set(selBase + k, w);
            if (best < nExperts) {
                routerLogits.set(base + best, Float.NEGATIVE_INFINITY);
            }
            total += w;
        }
        for (int k = 0; k < used; k++) {
            weights.set(selBase + k, weights.get(selBase + k) / total);
        }
    }

    private static float iq4XsWordDot(float[] table, int lane, int word, Float4 lo, Float4 hi) {
        return table[((word & 0xF) << 5) + lane] * lo.getX()
                + table[(((word >>> 8) & 0xF) << 5) + lane] * lo.getY()
                + table[(((word >>> 16) & 0xF) << 5) + lane] * lo.getZ()
                + table[(((word >>> 24) & 0xF) << 5) + lane] * lo.getW()
                + table[(((word >>> 4) & 0xF) << 5) + lane] * hi.getX()
                + table[(((word >>> 12) & 0xF) << 5) + lane] * hi.getY()
                + table[(((word >>> 20) & 0xF) << 5) + lane] * hi.getZ()
                + table[(((word >>> 28) & 0xF) << 5) + lane] * hi.getW();
    }

    /**
     * Small-batch routed expert gate/up + SiLU over {@code IQ4_XS} stacks ({@code maxRows * used *
     * expertHidden} rows, 1 warp per row).
     */
    public static void expertGateUpIQ4_XSSmallBatch(
            KernelContext ctx,
            FloatArray xb,
            FloatArray hb,
            ByteArray gate,
            ByteArray up,
            IntArray selected,
            int dim,
            int expertHidden,
            int used,
            IntArray info) {
        int activeSlots = info.get(1) * used;
        int totalRows = activeSlots * expertHidden;
        if (ctx.groupIdx * WARP_ROWS >= totalRows) {
            return;
        }
        int lane = ctx.localIdx & 31;
        float[] table = ctx.allocateFloatLocalArray(512);
        int tid = ctx.localIdx;
        table[tid] = TransformerComputeKernelsIQ4_XS.kvalue(tid >> 5);
        table[tid + 256] = TransformerComputeKernelsIQ4_XS.kvalue((tid + 256) >> 5);
        ctx.localBarrier();

        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < totalRows ? row : 0;
        int slot = safeRow / expertHidden;
        int r = safeRow - slot * expertHidden;
        int tok = slot / used;
        int wrow = selected.get(slot) * expertHidden + r;
        int blocks = dim >> 8;
        int sub = lane >> 2;
        int quarter = (lane & 3) << 2;
        int rowAt = wrow * blocks * IQ4_XS_BLOCK_BYTES;
        int xBase = tok * dim;
        float g = 0.0f;
        float u = 0.0f;
        for (int b = 0; b < blocks; b++) {
            int blockAt = rowAt + b * IQ4_XS_BLOCK_BYTES;
            int xAt = xBase + (b << 8) + (sub << 5) + quarter;
            Float4 lo = xb.getFloat4(xAt);
            Float4 hi = xb.getFloat4(xAt + 16);
            int qAt = blockAt + 8 + (sub << 4) + quarter;
            g +=
                    TransformerComputeKernelsIQ4_XS.groupScale(gate, blockAt, sub)
                            * iq4XsWordDot(table, lane, gate.getInt(qAt), lo, hi);
            u +=
                    TransformerComputeKernelsIQ4_XS.groupScale(up, blockAt, sub)
                            * iq4XsWordDot(table, lane, up.getInt(qAt), lo, hi);
        }
        g = warpSum(ctx, g);
        u = warpSum(ctx, u);
        if (lane == 0 && row < totalRows) {
            hb.set(row, g * logistic(g) * u);
        }
    }

    /**
     * Small-batch routed expert down projection + weighted accumulate into {@code out[tok, r]} over
     * {@code IQ4_XS} stacks ({@code maxRows * dim} rows, 1 warp per {@code (tok, r)}).
     */
    public static void expertDownIQ4_XSSmallBatch(
            KernelContext ctx,
            FloatArray hb,
            FloatArray out,
            ByteArray down,
            IntArray selected,
            FloatArray routingWeights,
            int dim,
            int expertHidden,
            int used,
            IntArray info) {
        int totalRows = info.get(1) * dim;
        if (ctx.groupIdx * WARP_ROWS >= totalRows) {
            return;
        }
        int lane = ctx.localIdx & 31;
        float[] table = ctx.allocateFloatLocalArray(512);
        int tid = ctx.localIdx;
        table[tid] = TransformerComputeKernelsIQ4_XS.kvalue(tid >> 5);
        table[tid + 256] = TransformerComputeKernelsIQ4_XS.kvalue((tid + 256) >> 5);
        ctx.localBarrier();

        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < totalRows ? row : 0;
        int tok = safeRow / dim;
        int r = safeRow - tok * dim;
        int blocks = expertHidden >> 8;
        int sub = lane >> 2;
        int quarter = (lane & 3) << 2;
        float acc = 0.0f;
        int selBase = tok * used;
        for (int s = 0; s < used; s++) {
            int slot = selBase + s;
            int wrow = selected.get(slot) * dim + r;
            int rowAt = wrow * blocks * IQ4_XS_BLOCK_BYTES;
            int hBase = slot * expertHidden;
            float dot = 0.0f;
            for (int b = 0; b < blocks; b++) {
                int blockAt = rowAt + b * IQ4_XS_BLOCK_BYTES;
                int hAt = hBase + (b << 8) + (sub << 5) + quarter;
                Float4 lo = hb.getFloat4(hAt);
                Float4 hi = hb.getFloat4(hAt + 16);
                int qAt = blockAt + 8 + (sub << 4) + quarter;
                dot +=
                        TransformerComputeKernelsIQ4_XS.groupScale(down, blockAt, sub)
                                * iq4XsWordDot(table, lane, down.getInt(qAt), lo, hi);
            }
            acc += routingWeights.get(slot) * dot;
        }
        acc = warpSum(ctx, acc);
        if (lane == 0 && row < totalRows) {
            out.set(row, out.get(row) + acc);
        }
    }

    /** Small-batch routed expert gate/up + SiLU over {@code Q4_0} stacks ({@code blk.40}). */
    public static void expertGateUpQ4_0SmallBatch(
            KernelContext ctx,
            FloatArray xb,
            FloatArray hb,
            ByteArray gate,
            ByteArray up,
            IntArray selected,
            int dim,
            int expertHidden,
            int used,
            IntArray info) {
        int totalRows = info.get(1) * used * expertHidden;
        if (ctx.groupIdx * WARP_ROWS >= totalRows) {
            return;
        }
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < totalRows ? row : 0;
        int slot = safeRow / expertHidden;
        int r = safeRow - slot * expertHidden;
        int tok = slot / used;
        int wrow = selected.get(slot) * expertHidden + r;
        int blocks = dim >> 5;
        int rowAt = wrow * blocks * Q4_0_BLOCK_BYTES;
        int quarter = (lane & 3) << 2;
        int xBase = tok * dim;
        float g = 0.0f;
        float u = 0.0f;
        for (int b = lane >> 2; b < blocks; b += 8) {
            int at = rowAt + b * Q4_0_BLOCK_BYTES;
            int xAt = xBase + (b << 5) + quarter;
            Float4 lo = xb.getFloat4(xAt);
            Float4 hi = xb.getFloat4(xAt + 16);
            g += q4_0QuarterDot(gate, at, quarter, lo, hi);
            u += q4_0QuarterDot(up, at, quarter, lo, hi);
        }
        g = warpSum(ctx, g);
        u = warpSum(ctx, u);
        if (lane == 0 && row < totalRows) {
            hb.set(row, g * logistic(g) * u);
        }
    }

    private static float q4_0QuarterDot(ByteArray w, int at, int quarter, Float4 lo, Float4 hi) {
        float scale = w.getHalfFloat(at).getFloat32();
        int q = at + 2 + quarter;
        int h0 = w.getHalfFloat(q).getHalfFloatValue() & 0xFFFF;
        int h1 = w.getHalfFloat(q + 2).getHalfFloatValue() & 0xFFFF;
        int b0 = h0 & 0xFF;
        int b1 = (h0 >>> 8) & 0xFF;
        int b2 = h1 & 0xFF;
        int b3 = (h1 >>> 8) & 0xFF;
        return scale
                * (((b0 & 0x0F) - 8) * lo.getX()
                        + ((b1 & 0x0F) - 8) * lo.getY()
                        + ((b2 & 0x0F) - 8) * lo.getZ()
                        + ((b3 & 0x0F) - 8) * lo.getW()
                        + (((b0 >>> 4) & 0x0F) - 8) * hi.getX()
                        + (((b1 >>> 4) & 0x0F) - 8) * hi.getY()
                        + (((b2 >>> 4) & 0x0F) - 8) * hi.getZ()
                        + (((b3 >>> 4) & 0x0F) - 8) * hi.getW());
    }

    private static float q8_0QuarterDot(ByteArray w, int at, int quarter, Float4 lo, Float4 hi) {
        float scale = w.getHalfFloat(at).getFloat32();
        int q = at + 2 + quarter;
        int w0 = w.getHalfFloat(q).getHalfFloatValue();
        int w1 = w.getHalfFloat(q + 2).getHalfFloatValue();
        int w2 = w.getHalfFloat(q + 4).getHalfFloatValue();
        int w3 = w.getHalfFloat(q + 6).getHalfFloatValue();
        return scale
                * (((w0 << 24) >> 24) * lo.getX()
                        + ((w0 << 16) >> 24) * lo.getY()
                        + ((w1 << 24) >> 24) * lo.getZ()
                        + ((w1 << 16) >> 24) * lo.getW()
                        + ((w2 << 24) >> 24) * hi.getX()
                        + ((w2 << 16) >> 24) * hi.getY()
                        + ((w3 << 24) >> 24) * hi.getZ()
                        + ((w3 << 16) >> 24) * hi.getW());
    }

    /** Small-batch routed expert down projection over {@code Q4_0} stacks ({@code blk.40}). */
    public static void expertDownQ4_0SmallBatch(
            KernelContext ctx,
            FloatArray hb,
            FloatArray out,
            ByteArray down,
            IntArray selected,
            FloatArray routingWeights,
            int dim,
            int expertHidden,
            int used,
            IntArray info) {
        int totalRows = info.get(1) * dim;
        if (ctx.groupIdx * WARP_ROWS >= totalRows) {
            return;
        }
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < totalRows ? row : 0;
        int tok = safeRow / dim;
        int r = safeRow - tok * dim;
        int blocks = expertHidden >> 5;
        int quarter = (lane & 3) << 2;
        int selBase = tok * used;
        float acc = 0.0f;
        for (int s = 0; s < used; s++) {
            int slot = selBase + s;
            int wrow = selected.get(slot) * dim + r;
            int rowAt = wrow * blocks * Q4_0_BLOCK_BYTES;
            int hBase = slot * expertHidden;
            float dot = 0.0f;
            for (int b = lane >> 2; b < blocks; b += 8) {
                int at = rowAt + b * Q4_0_BLOCK_BYTES;
                int hAt = hBase + (b << 5) + quarter;
                dot += q4_0QuarterDot(down, at, quarter, hb.getFloat4(hAt), hb.getFloat4(hAt + 16));
            }
            acc += routingWeights.get(slot) * dot;
        }
        acc = warpSum(ctx, acc);
        if (lane == 0 && row < totalRows) {
            out.set(row, out.get(row) + acc);
        }
    }

    /** Small-batch routed expert gate/up + SiLU over {@code Q8_0} stacks. */
    public static void expertGateUpQ8_0SmallBatch(
            KernelContext ctx,
            FloatArray xb,
            FloatArray hb,
            ByteArray gate,
            ByteArray up,
            IntArray selected,
            int dim,
            int expertHidden,
            int used,
            IntArray info) {
        int totalRows = info.get(1) * used * expertHidden;
        if (ctx.groupIdx * WARP_ROWS >= totalRows) {
            return;
        }
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < totalRows ? row : 0;
        int slot = safeRow / expertHidden;
        int r = safeRow - slot * expertHidden;
        int tok = slot / used;
        int wrow = selected.get(slot) * expertHidden + r;
        int blocks = dim >> 5;
        int rowAt = wrow * blocks * Q8_0_BLOCK_BYTES;
        int quarter = (lane & 3) << 3;
        int xBase = tok * dim;
        float g = 0.0f;
        float u = 0.0f;
        for (int b = lane >> 2; b < blocks; b += 8) {
            int at = rowAt + b * Q8_0_BLOCK_BYTES;
            int xAt = xBase + (b << 5) + quarter;
            Float4 lo = xb.getFloat4(xAt);
            Float4 hi = xb.getFloat4(xAt + 4);
            g += q8_0QuarterDot(gate, at, quarter, lo, hi);
            u += q8_0QuarterDot(up, at, quarter, lo, hi);
        }
        g = warpSum(ctx, g);
        u = warpSum(ctx, u);
        if (lane == 0 && row < totalRows) {
            hb.set(row, g * logistic(g) * u);
        }
    }

    /** Small-batch routed expert down projection over {@code Q8_0} stacks. */
    public static void expertDownQ8_0SmallBatch(
            KernelContext ctx,
            FloatArray hb,
            FloatArray out,
            ByteArray down,
            IntArray selected,
            FloatArray routingWeights,
            int dim,
            int expertHidden,
            int used,
            IntArray info) {
        int totalRows = info.get(1) * dim;
        if (ctx.groupIdx * WARP_ROWS >= totalRows) {
            return;
        }
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < totalRows ? row : 0;
        int tok = safeRow / dim;
        int r = safeRow - tok * dim;
        int blocks = expertHidden >> 5;
        int quarter = (lane & 3) << 3;
        int selBase = tok * used;
        float acc = 0.0f;
        for (int s = 0; s < used; s++) {
            int slot = selBase + s;
            int wrow = selected.get(slot) * dim + r;
            int rowAt = wrow * blocks * Q8_0_BLOCK_BYTES;
            int hBase = slot * expertHidden;
            float dot = 0.0f;
            for (int b = lane >> 2; b < blocks; b += 8) {
                int at = rowAt + b * Q8_0_BLOCK_BYTES;
                int hAt = hBase + (b << 5) + quarter;
                dot += q8_0QuarterDot(down, at, quarter, hb.getFloat4(hAt), hb.getFloat4(hAt + 4));
            }
            acc += routingWeights.get(slot) * dot;
        }
        acc = warpSum(ctx, acc);
        if (lane == 0 && row < totalRows) {
            out.set(row, out.get(row) + acc);
        }
    }

    /** Small-batch routed expert gate/up + SiLU over K-quant ({@code Q4_K=0, Q5_K=1, Q6_K=2}). */
    public static void expertGateUpKQuantSmallBatch(
            KernelContext ctx,
            FloatArray xb,
            FloatArray hb,
            ByteArray gate,
            ByteArray up,
            IntArray selected,
            int dim,
            int expertHidden,
            int used,
            int quantKind,
            IntArray info) {
        int totalRows = info.get(1) * used * expertHidden;
        if (ctx.groupIdx * WARP_ROWS >= totalRows) {
            return;
        }
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < totalRows ? row : 0;
        int slot = safeRow / expertHidden;
        int r = safeRow - slot * expertHidden;
        int tok = slot / used;
        int wrow = selected.get(slot) * expertHidden + r;
        int blocks = dim >> 8;
        int xBase = tok * dim;
        float g = 0.0f;
        float u = 0.0f;
        for (int k = lane; k < dim; k += 32) {
            int blk = wrow * blocks + (k >> 8);
            int within = k & 255;
            float gv;
            float uv;
            if (quantKind == 0) {
                gv = TransformerComputeKernelsQ4_K.decode(gate, blk * Q4_K_BLOCK_BYTES, within);
                uv = TransformerComputeKernelsQ4_K.decode(up, blk * Q4_K_BLOCK_BYTES, within);
            } else if (quantKind == 1) {
                gv = TransformerComputeKernelsQ5_K.decode(gate, blk * Q5_K_BLOCK_BYTES, within);
                uv = TransformerComputeKernelsQ5_K.decode(up, blk * Q5_K_BLOCK_BYTES, within);
            } else {
                gv = TransformerComputeKernelsQ6_K.decode(gate, blk * Q6_K_BLOCK_BYTES, within);
                uv = TransformerComputeKernelsQ6_K.decode(up, blk * Q6_K_BLOCK_BYTES, within);
            }
            float xv = xb.get(xBase + k);
            g += gv * xv;
            u += uv * xv;
        }
        g = warpSum(ctx, g);
        u = warpSum(ctx, u);
        if (lane == 0 && row < totalRows) {
            hb.set(row, g * logistic(g) * u);
        }
    }

    /** Small-batch routed expert down over K-quant ({@code Q4_K=0, Q5_K=1, Q6_K=2}). */
    public static void expertDownKQuantSmallBatch(
            KernelContext ctx,
            FloatArray hb,
            FloatArray out,
            ByteArray down,
            IntArray selected,
            FloatArray routingWeights,
            int dim,
            int expertHidden,
            int used,
            int quantKind,
            IntArray info) {
        int totalRows = info.get(1) * dim;
        if (ctx.groupIdx * WARP_ROWS >= totalRows) {
            return;
        }
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < totalRows ? row : 0;
        int tok = safeRow / dim;
        int r = safeRow - tok * dim;
        int blocks = expertHidden >> 8;
        int selBase = tok * used;
        float acc = 0.0f;
        for (int s = 0; s < used; s++) {
            int slot = selBase + s;
            int wrow = selected.get(slot) * dim + r;
            int hBase = slot * expertHidden;
            float dot = 0.0f;
            for (int k = lane; k < expertHidden; k += 32) {
                int blk = wrow * blocks + (k >> 8);
                int within = k & 255;
                float dv;
                if (quantKind == 0) {
                    dv = TransformerComputeKernelsQ4_K.decode(down, blk * Q4_K_BLOCK_BYTES, within);
                } else if (quantKind == 1) {
                    dv = TransformerComputeKernelsQ5_K.decode(down, blk * Q5_K_BLOCK_BYTES, within);
                } else {
                    dv = TransformerComputeKernelsQ6_K.decode(down, blk * Q6_K_BLOCK_BYTES, within);
                }
                dot += dv * hb.get(hBase + k);
            }
            acc += routingWeights.get(slot) * dot;
        }
        acc = warpSum(ctx, acc);
        if (lane == 0 && row < totalRows) {
            out.set(row, out.get(row) + acc);
        }
    }

    /** Weight-sharing small-batch shared expert gate/up + SiLU for {@code Q8_0} (trunk). */
    public static void sharedGateUpQ8_0SmallBatch(
            KernelContext ctx,
            FloatArray xb,
            FloatArray shHb,
            ByteArray gate,
            ByteArray up,
            int dim,
            int hidden,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < hidden ? row : 0;
        int active = info.get(1);
        int blocks = dim >> 5;
        int rowAt = safeRow * blocks * Q8_0_BLOCK_BYTES;
        int quarter = (lane & 3) << 3;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        float g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
        for (int b = lane >> 2; b < blocks; b += 8) {
            int at = rowAt + b * Q8_0_BLOCK_BYTES;
            int xOff = (b << 5) + quarter;
            Float4 lo = xb.getFloat4(xOff);
            Float4 hi = xb.getFloat4(xOff + 4);
            g0 += q8_0QuarterDot(gate, at, quarter, lo, hi);
            u0 += q8_0QuarterDot(up, at, quarter, lo, hi);
            if (active > 1) {
                lo = xb.getFloat4(dim + xOff);
                hi = xb.getFloat4(dim + xOff + 4);
                g1 += q8_0QuarterDot(gate, at, quarter, lo, hi);
                u1 += q8_0QuarterDot(up, at, quarter, lo, hi);
            }
            if (active > 2) {
                lo = xb.getFloat4(2 * dim + xOff);
                hi = xb.getFloat4(2 * dim + xOff + 4);
                g2 += q8_0QuarterDot(gate, at, quarter, lo, hi);
                u2 += q8_0QuarterDot(up, at, quarter, lo, hi);
            }
            if (active > 3) {
                lo = xb.getFloat4(3 * dim + xOff);
                hi = xb.getFloat4(3 * dim + xOff + 4);
                g3 += q8_0QuarterDot(gate, at, quarter, lo, hi);
                u3 += q8_0QuarterDot(up, at, quarter, lo, hi);
            }
        }
        g0 = warpSum(ctx, g0);
        u0 = warpSum(ctx, u0);
        if (active > 1) {
            g1 = warpSum(ctx, g1);
            u1 = warpSum(ctx, u1);
        }
        if (active > 2) {
            g2 = warpSum(ctx, g2);
            u2 = warpSum(ctx, u2);
        }
        if (active > 3) {
            g3 = warpSum(ctx, g3);
            u3 = warpSum(ctx, u3);
        }
        if (lane == 0 && row < hidden) {
            shHb.set(row, g0 * logistic(g0) * u0);
            if (active > 1) {
                shHb.set(hidden + row, g1 * logistic(g1) * u1);
            }
            if (active > 2) {
                shHb.set(2 * hidden + row, g2 * logistic(g2) * u2);
            }
            if (active > 3) {
                shHb.set(3 * hidden + row, g3 * logistic(g3) * u3);
            }
        }
    }

    /**
     * Weight-sharing small-batch shared expert gate/up + SiLU for {@code Q4_0} ({@code blk.40}).
     */
    public static void sharedGateUpQ4_0SmallBatch(
            KernelContext ctx,
            FloatArray xb,
            FloatArray shHb,
            ByteArray gate,
            ByteArray up,
            int dim,
            int hidden,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < hidden ? row : 0;
        int active = info.get(1);
        int blocks = dim >> 5;
        int rowAt = safeRow * blocks * Q4_0_BLOCK_BYTES;
        int quarter = (lane & 3) << 2;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        float g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
        for (int b = lane >> 2; b < blocks; b += 8) {
            int at = rowAt + b * Q4_0_BLOCK_BYTES;
            int xOff = (b << 5) + quarter;
            Float4 lo = xb.getFloat4(xOff);
            Float4 hi = xb.getFloat4(xOff + 16);
            g0 += q4_0QuarterDot(gate, at, quarter, lo, hi);
            u0 += q4_0QuarterDot(up, at, quarter, lo, hi);
            if (active > 1) {
                lo = xb.getFloat4(dim + xOff);
                hi = xb.getFloat4(dim + xOff + 16);
                g1 += q4_0QuarterDot(gate, at, quarter, lo, hi);
                u1 += q4_0QuarterDot(up, at, quarter, lo, hi);
            }
            if (active > 2) {
                lo = xb.getFloat4(2 * dim + xOff);
                hi = xb.getFloat4(2 * dim + xOff + 16);
                g2 += q4_0QuarterDot(gate, at, quarter, lo, hi);
                u2 += q4_0QuarterDot(up, at, quarter, lo, hi);
            }
            if (active > 3) {
                lo = xb.getFloat4(3 * dim + xOff);
                hi = xb.getFloat4(3 * dim + xOff + 16);
                g3 += q4_0QuarterDot(gate, at, quarter, lo, hi);
                u3 += q4_0QuarterDot(up, at, quarter, lo, hi);
            }
        }
        g0 = warpSum(ctx, g0);
        u0 = warpSum(ctx, u0);
        if (active > 1) {
            g1 = warpSum(ctx, g1);
            u1 = warpSum(ctx, u1);
        }
        if (active > 2) {
            g2 = warpSum(ctx, g2);
            u2 = warpSum(ctx, u2);
        }
        if (active > 3) {
            g3 = warpSum(ctx, g3);
            u3 = warpSum(ctx, u3);
        }
        if (lane == 0 && row < hidden) {
            shHb.set(row, g0 * logistic(g0) * u0);
            if (active > 1) {
                shHb.set(hidden + row, g1 * logistic(g1) * u1);
            }
            if (active > 2) {
                shHb.set(2 * hidden + row, g2 * logistic(g2) * u2);
            }
            if (active > 3) {
                shHb.set(3 * hidden + row, g3 * logistic(g3) * u3);
            }
        }
    }

    /** Elementwise {@code gate[t, i] = silu(gate[t, i]) * up[t, i]} for generic shared experts. */
    public static void siluMulSmallBatch(
            KernelContext ctx, FloatArray gate, FloatArray up, int hidden, IntArray info) {
        int id = ctx.globalIdx;
        if (id < info.get(1) * hidden) {
            float g = gate.get(id);
            gate.set(id, g * logistic(g) * up.get(id));
        }
    }

    /**
     * Fused weight-sharing shared-expert down projection + weighted residual accumulate into {@code
     * out[t, r] += sharedGate[t] * (down[r] . shHb[t])} over {@code Q8_0 [rows, n]}, eliminating
     * the intermediate {@code sharedOut} buffer and separate {@code sh_add} dispatch.
     */
    public static void sharedDownResidualQ8_0SmallBatch(
            KernelContext ctx,
            FloatArray shHb,
            FloatArray out,
            ByteArray down,
            FloatArray sharedGate,
            int n,
            int rows,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < rows ? row : 0;
        int active = info.get(1);
        int blocks = n >> 5;
        int rowAt = safeRow * blocks * Q8_0_BLOCK_BYTES;
        int quarter = (lane & 3) << 3;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        for (int b = lane >> 2; b < blocks; b += 8) {
            int at = rowAt + b * Q8_0_BLOCK_BYTES;
            float scale = down.getHalfFloat(at).getFloat32();
            int q = at + 2 + quarter;
            int w0 = down.getHalfFloat(q).getHalfFloatValue();
            int w1 = down.getHalfFloat(q + 2).getHalfFloatValue();
            int w2 = down.getHalfFloat(q + 4).getHalfFloatValue();
            int w3 = down.getHalfFloat(q + 6).getHalfFloatValue();
            float q0 = (w0 << 24) >> 24;
            float q1 = (w0 << 16) >> 24;
            float q2 = (w1 << 24) >> 24;
            float q3 = (w1 << 16) >> 24;
            float q4 = (w2 << 24) >> 24;
            float q5 = (w2 << 16) >> 24;
            float q6 = (w3 << 24) >> 24;
            float q7 = (w3 << 16) >> 24;
            int xOff = (b << 5) + quarter;
            Float4 lo = shHb.getFloat4(xOff);
            Float4 hi = shHb.getFloat4(xOff + 4);
            p0 +=
                    scale
                            * (q0 * lo.getX()
                                    + q1 * lo.getY()
                                    + q2 * lo.getZ()
                                    + q3 * lo.getW()
                                    + q4 * hi.getX()
                                    + q5 * hi.getY()
                                    + q6 * hi.getZ()
                                    + q7 * hi.getW());
            if (active > 1) {
                lo = shHb.getFloat4(n + xOff);
                hi = shHb.getFloat4(n + xOff + 4);
                p1 +=
                        scale
                                * (q0 * lo.getX()
                                        + q1 * lo.getY()
                                        + q2 * lo.getZ()
                                        + q3 * lo.getW()
                                        + q4 * hi.getX()
                                        + q5 * hi.getY()
                                        + q6 * hi.getZ()
                                        + q7 * hi.getW());
            }
            if (active > 2) {
                lo = shHb.getFloat4(2 * n + xOff);
                hi = shHb.getFloat4(2 * n + xOff + 4);
                p2 +=
                        scale
                                * (q0 * lo.getX()
                                        + q1 * lo.getY()
                                        + q2 * lo.getZ()
                                        + q3 * lo.getW()
                                        + q4 * hi.getX()
                                        + q5 * hi.getY()
                                        + q6 * hi.getZ()
                                        + q7 * hi.getW());
            }
            if (active > 3) {
                lo = shHb.getFloat4(3 * n + xOff);
                hi = shHb.getFloat4(3 * n + xOff + 4);
                p3 +=
                        scale
                                * (q0 * lo.getX()
                                        + q1 * lo.getY()
                                        + q2 * lo.getZ()
                                        + q3 * lo.getW()
                                        + q4 * hi.getX()
                                        + q5 * hi.getY()
                                        + q6 * hi.getZ()
                                        + q7 * hi.getW());
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        if (lane == 0 && row < rows) {
            out.set(row, out.get(row) + sharedGate.get(0) * p0);
            if (active > 1) {
                out.set(rows + row, out.get(rows + row) + sharedGate.get(1) * p1);
            }
            if (active > 2) {
                out.set(2 * rows + row, out.get(2 * rows + row) + sharedGate.get(2) * p2);
            }
            if (active > 3) {
                out.set(3 * rows + row, out.get(3 * rows + row) + sharedGate.get(3) * p3);
            }
        }
    }

    /** {@code Q4_0} variant of {@link #sharedDownResidualQ8_0SmallBatch} for {@code blk.40}. */
    public static void sharedDownResidualQ4_0SmallBatch(
            KernelContext ctx,
            FloatArray shHb,
            FloatArray out,
            ByteArray down,
            FloatArray sharedGate,
            int n,
            int rows,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < rows ? row : 0;
        int active = info.get(1);
        int blocks = n >> 5;
        int rowAt = safeRow * blocks * Q4_0_BLOCK_BYTES;
        int quarter = (lane & 3) << 2;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        for (int b = lane >> 2; b < blocks; b += 8) {
            int at = rowAt + b * Q4_0_BLOCK_BYTES;
            int xOff = (b << 5) + quarter;
            p0 +=
                    q4_0QuarterDot(
                            down, at, quarter, shHb.getFloat4(xOff), shHb.getFloat4(xOff + 16));
            if (active > 1) {
                p1 +=
                        q4_0QuarterDot(
                                down,
                                at,
                                quarter,
                                shHb.getFloat4(n + xOff),
                                shHb.getFloat4(n + xOff + 16));
            }
            if (active > 2) {
                p2 +=
                        q4_0QuarterDot(
                                down,
                                at,
                                quarter,
                                shHb.getFloat4(2 * n + xOff),
                                shHb.getFloat4(2 * n + xOff + 16));
            }
            if (active > 3) {
                p3 +=
                        q4_0QuarterDot(
                                down,
                                at,
                                quarter,
                                shHb.getFloat4(3 * n + xOff),
                                shHb.getFloat4(3 * n + xOff + 16));
            }
        }
        p0 = warpSum(ctx, p0);
        if (active > 1) {
            p1 = warpSum(ctx, p1);
        }
        if (active > 2) {
            p2 = warpSum(ctx, p2);
        }
        if (active > 3) {
            p3 = warpSum(ctx, p3);
        }
        if (lane == 0 && row < rows) {
            out.set(row, out.get(row) + sharedGate.get(0) * p0);
            if (active > 1) {
                out.set(rows + row, out.get(rows + row) + sharedGate.get(1) * p1);
            }
            if (active > 2) {
                out.set(2 * rows + row, out.get(2 * rows + row) + sharedGate.get(2) * p2);
            }
            if (active > 3) {
                out.set(3 * rows + row, out.get(3 * rows + row) + sharedGate.get(3) * p3);
            }
        }
    }

    /** Adds {@code sharedGate[t] * shOut[t, r]} into {@code out[t, r]} for {@code t < active}. */
    public static void addWeightedSmallBatch(
            KernelContext ctx,
            FloatArray out,
            FloatArray shOut,
            FloatArray sharedGate,
            int dim,
            IntArray info) {
        int id = ctx.globalIdx;
        int active = info.get(1);
        if (id < active * dim) {
            int tok = id / dim;
            out.set(id, out.get(id) + sharedGate.get(tok) * shOut.get(id));
        }
    }

    // ---- MTP eh_proj input fusion, head collapse, copy, and argmax -----------------------------

    /**
     * In-place per-head RMSNorm with a shared {@code [headDim]} gamma across all heads of every
     * active row (used for {@code attn_q_norm} and {@code attn_k_norm}). Launch with {@code maxRows
     * * heads} workgroups of {@link #ATTN_LOCAL} lanes.
     */
    public static void rmsNormHeadsSharedGamma(
            KernelContext ctx,
            FloatArray x,
            FloatArray gamma,
            int heads,
            int headDim,
            float eps,
            IntArray info) {
        int g = ctx.groupIdx;
        if (g >= info.get(1) * heads) {
            return;
        }
        int tid = ctx.localIdx;
        int base = g * headDim;
        float[] sums = ctx.allocateFloatLocalArray(ATTN_LOCAL);
        float partial = 0.0f;
        for (int i = tid; i < headDim; i += ATTN_LOCAL) {
            float v = x.get(base + i);
            partial += v * v;
        }
        sums[tid] = partial;
        float ss = reduceLocal(ctx, sums, ATTN_LOCAL);
        float inv = 1.0f / TornadoMath.sqrt(ss / headDim + eps);
        for (int i = tid; i < headDim; i += ATTN_LOCAL) {
            x.set(base + i, gamma.get(i) * inv * x.get(base + i));
        }
    }

    /**
     * Prepares {@code [enorm(embed[t]) ; hnorm_s(hIn[t, s])]} in {@code ehConcat[(t * hc + s) * 2 *
     * dim ..]} for {@code t in 0 .. info[1] - 1} and {@code s in 0 .. hc - 1}. Launch with {@code
     * maxRows * (1 + hc)} workgroups of {@link #LOCAL} lanes: group {@code t * (1 + hc)} normalizes
     * {@code embed[t]} into {@code eNormBuf[t]}; groups {@code t * (1 + hc) + 1 + s} normalize
     * stream {@code s}. Followed by {@link #packEhConcat} to avoid cross-group races.
     */
    public static void rmsNormEmbedBatch(
            KernelContext ctx,
            FloatArray embed,
            FloatArray enorm,
            FloatArray eNormOut,
            int dim,
            float eps,
            IntArray info) {
        int row = ctx.groupIdx;
        if (row >= info.get(1)) {
            return;
        }
        int base = row * dim;
        float[] sums = ctx.allocateFloatLocalArray(LOCAL);
        float partial = 0.0f;
        for (int i = ctx.localIdx; i < dim; i += LOCAL) {
            float v = embed.get(base + i);
            partial += v * v;
        }
        sums[ctx.localIdx] = partial;
        float ss = reduceLocal(ctx, sums, LOCAL);
        float inv = 1.0f / TornadoMath.sqrt(ss / dim + eps);
        for (int i = ctx.localIdx; i < dim; i += LOCAL) {
            eNormOut.set(base + i, enorm.get(i) * inv * embed.get(base + i));
        }
    }

    /**
     * Packs {@code eNorm[t]} and {@code hNorm[t, s]} into contiguous {@code [2 * dim]} rows in
     * {@code ehConcat[(t * hc + s) * 2 * dim ..]} for {@code eh_proj}.
     */
    public static void packEhConcat(
            KernelContext ctx,
            FloatArray eNorm,
            FloatArray hNorm,
            FloatArray ehConcat,
            int dim,
            int hc,
            IntArray info) {
        int id = ctx.globalIdx;
        int total = info.get(1) * hc * 2 * dim;
        if (id >= total) {
            return;
        }
        int twoDim = dim << 1;
        int streamRow = id / twoDim;
        int col = id - streamRow * twoDim;
        int tok = streamRow / hc;
        int stream = streamRow - tok * hc;
        if (col < dim) {
            ehConcat.set(id, eNorm.get(tok * dim + col));
        } else {
            ehConcat.set(id, hNorm.get((tok * hc + stream) * dim + (col - dim)));
        }
    }

    /**
     * Multiplies {@code eh_proj [dim, 2 * dim]} ({@code Q4_0}) over {@code info[1] * hc} stream
     * rows in {@code ehConcat} into {@code nextnHc}, reading each {@code eh_proj} block ONCE per
     * token (across all {@code hc = 4} streams in registers!).
     */
    public static void mtpEhProjQ4_0(
            KernelContext ctx,
            FloatArray ehConcat,
            FloatArray nextnHc,
            ByteArray ehProj,
            int dim,
            int hc,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < dim ? row : 0;
        int active = info.get(1);
        int twoDim = dim << 1;
        int blocks = twoDim >> 5;
        int rowAt = safeRow * blocks * Q4_0_BLOCK_BYTES;
        int quarter = (lane & 3) << 2;
        for (int tok = 0; tok < active; tok++) {
            int baseStream = tok * hc;
            float p0 = 0.0f;
            float p1 = 0.0f;
            float p2 = 0.0f;
            float p3 = 0.0f;
            for (int b = lane >> 2; b < blocks; b += 8) {
                int at = rowAt + b * Q4_0_BLOCK_BYTES;
                int xOff = (b << 5) + quarter;
                int s0 = baseStream * twoDim + xOff;
                p0 +=
                        q4_0QuarterDot(
                                ehProj,
                                at,
                                quarter,
                                ehConcat.getFloat4(s0),
                                ehConcat.getFloat4(s0 + 16));
                if (hc > 1) {
                    int s1 = (baseStream + 1) * twoDim + xOff;
                    p1 +=
                            q4_0QuarterDot(
                                    ehProj,
                                    at,
                                    quarter,
                                    ehConcat.getFloat4(s1),
                                    ehConcat.getFloat4(s1 + 16));
                }
                if (hc > 2) {
                    int s2 = (baseStream + 2) * twoDim + xOff;
                    p2 +=
                            q4_0QuarterDot(
                                    ehProj,
                                    at,
                                    quarter,
                                    ehConcat.getFloat4(s2),
                                    ehConcat.getFloat4(s2 + 16));
                }
                if (hc > 3) {
                    int s3 = (baseStream + 3) * twoDim + xOff;
                    p3 +=
                            q4_0QuarterDot(
                                    ehProj,
                                    at,
                                    quarter,
                                    ehConcat.getFloat4(s3),
                                    ehConcat.getFloat4(s3 + 16));
                }
            }
            p0 = warpSum(ctx, p0);
            if (hc > 1) {
                p1 = warpSum(ctx, p1);
            }
            if (hc > 2) {
                p2 = warpSum(ctx, p2);
            }
            if (hc > 3) {
                p3 = warpSum(ctx, p3);
            }
            if (lane == 0 && row < dim) {
                int outBase = tok * hc * dim;
                nextnHc.set(outBase + row, p0);
                if (hc > 1) {
                    nextnHc.set(outBase + dim + row, p1);
                }
                if (hc > 2) {
                    nextnHc.set(outBase + 2 * dim + row, p2);
                }
                if (hc > 3) {
                    nextnHc.set(outBase + 3 * dim + row, p3);
                }
            }
        }
    }

    /** {@code Q8_0} variant of {@link #mtpEhProjQ4_0} for Q8_0/BF16-quantized MTP blocks. */
    public static void mtpEhProjQ8_0(
            KernelContext ctx,
            FloatArray ehConcat,
            FloatArray nextnHc,
            ByteArray ehProj,
            int dim,
            int hc,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < dim ? row : 0;
        int active = info.get(1);
        int twoDim = dim << 1;
        int blocks = twoDim >> 5;
        int rowAt = safeRow * blocks * Q8_0_BLOCK_BYTES;
        int quarter = (lane & 3) << 3;
        for (int tok = 0; tok < active; tok++) {
            int baseStream = tok * hc;
            float p0 = 0.0f;
            float p1 = 0.0f;
            float p2 = 0.0f;
            float p3 = 0.0f;
            for (int b = lane >> 2; b < blocks; b += 8) {
                int at = rowAt + b * Q8_0_BLOCK_BYTES;
                int xOff = (b << 5) + quarter;
                int s0 = baseStream * twoDim + xOff;
                p0 +=
                        q8_0QuarterDot(
                                ehProj,
                                at,
                                quarter,
                                ehConcat.getFloat4(s0),
                                ehConcat.getFloat4(s0 + 4));
                if (hc > 1) {
                    int s1 = (baseStream + 1) * twoDim + xOff;
                    p1 +=
                            q8_0QuarterDot(
                                    ehProj,
                                    at,
                                    quarter,
                                    ehConcat.getFloat4(s1),
                                    ehConcat.getFloat4(s1 + 4));
                }
                if (hc > 2) {
                    int s2 = (baseStream + 2) * twoDim + xOff;
                    p2 +=
                            q8_0QuarterDot(
                                    ehProj,
                                    at,
                                    quarter,
                                    ehConcat.getFloat4(s2),
                                    ehConcat.getFloat4(s2 + 4));
                }
                if (hc > 3) {
                    int s3 = (baseStream + 3) * twoDim + xOff;
                    p3 +=
                            q8_0QuarterDot(
                                    ehProj,
                                    at,
                                    quarter,
                                    ehConcat.getFloat4(s3),
                                    ehConcat.getFloat4(s3 + 4));
                }
            }
            p0 = warpSum(ctx, p0);
            if (hc > 1) {
                p1 = warpSum(ctx, p1);
            }
            if (hc > 2) {
                p2 = warpSum(ctx, p2);
            }
            if (hc > 3) {
                p3 = warpSum(ctx, p3);
            }
            if (lane == 0 && row < dim) {
                int outBase = tok * hc * dim;
                nextnHc.set(outBase + row, p0);
                if (hc > 1) {
                    nextnHc.set(outBase + dim + row, p1);
                }
                if (hc > 2) {
                    nextnHc.set(outBase + 2 * dim + row, p2);
                }
                if (hc > 3) {
                    nextnHc.set(outBase + 3 * dim + row, p3);
                }
            }
        }
    }

    /** {@code F16} variant of {@link #mtpEhProjQ4_0}. */
    public static void mtpEhProjF16(
            KernelContext ctx,
            FloatArray ehConcat,
            FloatArray nextnHc,
            HalfFloatArray ehProj,
            int dim,
            int hc,
            IntArray info) {
        int lane = ctx.localIdx & 31;
        int row = ctx.groupIdx * WARP_ROWS + (ctx.localIdx >> 5);
        int safeRow = row < dim ? row : 0;
        int active = info.get(1);
        int twoDim = dim << 1;
        int rowBase = safeRow * twoDim;
        for (int tok = 0; tok < active; tok++) {
            int baseStream = tok * hc;
            float p0 = 0.0f;
            float p1 = 0.0f;
            float p2 = 0.0f;
            float p3 = 0.0f;
            for (int k = lane; k < twoDim; k += 32) {
                float wv = ehProj.get(rowBase + k).getFloat32();
                p0 += wv * ehConcat.get(baseStream * twoDim + k);
                if (hc > 1) {
                    p1 += wv * ehConcat.get((baseStream + 1) * twoDim + k);
                }
                if (hc > 2) {
                    p2 += wv * ehConcat.get((baseStream + 2) * twoDim + k);
                }
                if (hc > 3) {
                    p3 += wv * ehConcat.get((baseStream + 3) * twoDim + k);
                }
            }
            p0 = warpSum(ctx, p0);
            if (hc > 1) {
                p1 = warpSum(ctx, p1);
            }
            if (hc > 2) {
                p2 = warpSum(ctx, p2);
            }
            if (hc > 3) {
                p3 = warpSum(ctx, p3);
            }
            if (lane == 0 && row < dim) {
                int outBase = tok * hc * dim;
                nextnHc.set(outBase + row, p0);
                if (hc > 1) {
                    nextnHc.set(outBase + dim + row, p1);
                }
                if (hc > 2) {
                    nextnHc.set(outBase + 2 * dim + row, p2);
                }
                if (hc > 3) {
                    nextnHc.set(outBase + 3 * dim + row, p3);
                }
            }
        }
    }

    /** Batched head collapse: {@code out[t, i] = (1/hc) * sum_c normed[t, c, i] * sig(gate)}. */
    public static void collapseHeadBatch(
            KernelContext ctx,
            FloatArray normed,
            FloatArray gate,
            FloatArray out,
            int dim,
            int hc,
            IntArray info) {
        int j = ctx.globalIdx;
        if (j >= dim * info.get(1)) {
            return;
        }
        int b = j / dim;
        int i = j - b * dim;
        int base = b * hc * dim + i;
        float sum = 0.0f;
        for (int c = 0; c < hc; c++) {
            sum += normed.get(base + c * dim) * logistic(gate.get(base + c * dim));
        }
        out.set(j, sum / hc);
    }

    /**
     * Copies {@code count = copyInfo[1]} rows starting at {@code copyInfo[0]} from {@code src}
     * (stride {@code hcDim}) into {@code dst[0 .. count * hcDim)}. Used to seed {@code blk.40} from
     * either {@code wrapHcResidualBatch} (prefill) or {@code verifyHcResidual} (verify) with zero
     * host transfers.
     */
    public static void copyHcRows(
            KernelContext ctx, FloatArray src, FloatArray dst, int hcDim, IntArray copyInfo) {
        int id = ctx.globalIdx;
        int count = copyInfo.get(1);
        if (id < count * hcDim) {
            int startRow = copyInfo.get(0);
            dst.set(id, src.get(startRow * hcDim + id));
        }
    }

    /** Copies one {@code hcDim} vector from {@code src} to {@code dst}. */
    public static void copyVector(KernelContext ctx, FloatArray src, FloatArray dst, int len) {
        int id = ctx.globalIdx;
        if (id < len) {
            dst.set(id, src.get(id));
        }
    }

    /**
     * Per-row argmax over {@code logits[row * vocab .. (row + 1) * vocab)}. One {@value
     * #LOCAL}-lane workgroup per row. When {@code tieBreakSmallestIdx != 0} (matching host {@code
     * Logits::argmax}), equal maxima prefer the smaller token ID; when {@code 0} (matching {@link
     * TransformerComputeKernels#argmaxLogits} under {@code DEVICE} residency), equal maxima keep
     * the lower reduction lane.
     */
    public static void argmaxRows(
            KernelContext ctx,
            FloatArray logits,
            IntArray argmaxOut,
            int vocab,
            IntArray info,
            int tieBreakSmallestIdx) {
        int row = ctx.groupIdx;
        if (row >= info.get(1)) {
            return;
        }
        int tid = ctx.localIdx;
        int base = row * vocab;
        float bestVal = Float.NEGATIVE_INFINITY;
        int bestIdx = 0;
        for (int i = tid; i < vocab; i += LOCAL) {
            float v = logits.get(base + i);
            if (v > bestVal) {
                bestVal = v;
                bestIdx = i;
            }
        }
        float[] vals = ctx.allocateFloatLocalArray(LOCAL);
        int[] idxs = ctx.allocateIntLocalArray(LOCAL);
        vals[tid] = bestVal;
        idxs[tid] = bestIdx;
        ctx.localBarrier();
        for (int stride = LOCAL >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float other = vals[tid + stride];
                int otherIdx = idxs[tid + stride];
                boolean take =
                        other > vals[tid]
                                || (tieBreakSmallestIdx != 0
                                        && other == vals[tid]
                                        && otherIdx < idxs[tid]);
                if (take) {
                    vals[tid] = other;
                    idxs[tid] = otherIdx;
                }
            }
            ctx.localBarrier();
        }
        if (tid == 0) {
            argmaxOut.set(row, idxs[0]);
        }
    }

    // ---- dedicated single-layer blk.40 contiguous KV append & attention ------------------------

    /** Appends {@code info[1]} rows of K and V into {@code blk.40}'s contiguous FP16 KV store. */
    public static void mtpAppendKeyValueFP16(
            KernelContext ctx,
            FloatArray kBatch,
            FloatArray vBatch,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            int kvDim,
            IntArray info) {
        int id = ctx.globalIdx;
        int active = info.get(1);
        if (id >= active * kvDim) {
            return;
        }
        int row = id / kvDim;
        int col = id - row * kvDim;
        int pos = info.get(0) + row;
        int dst = pos * kvDim + col;
        keyCache.set(dst, new HalfFloat(kBatch.get(id)));
        valueCache.set(dst, new HalfFloat(vBatch.get(id)));
    }

    /**
     * Warp-per-head online-softmax causal attention for {@code blk.40} ({@code headDim == 256}),
     * using {@code Half2} KV loads and shuffle reductions with zero workgroup barriers per KV
     * position. Launch with {@code maxRows * nHeads} workgroups of 32 lanes.
     */
    public static void mtpAttentionFP16Warp256(
            KernelContext ctx,
            FloatArray attnQ,
            FloatArray attnGate,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            FloatArray out,
            int nHeads,
            int kvMul,
            int kvDim,
            IntArray info) {
        int lane = ctx.localIdx;
        int g = ctx.groupIdx;
        int row = g / nHeads;
        int h = g - row * nHeads;
        if (row < info.get(1)) {
            int pos = info.get(0) + row;
            int d0 = lane << 1;
            int kvHead = (h / kvMul) * 256 + d0;
            float invSqrt = 1.0f / 16.0f;
            int qBase = g * 256 + d0;
            float q0 = attnQ.get(qBase);
            float q1 = attnQ.get(qBase + 1);
            float q2 = attnQ.get(qBase + 64);
            float q3 = attnQ.get(qBase + 65);
            float q4 = attnQ.get(qBase + 128);
            float q5 = attnQ.get(qBase + 129);
            float q6 = attnQ.get(qBase + 192);
            float q7 = attnQ.get(qBase + 193);
            float m = Float.NEGATIVE_INFINITY;
            float l = 0.0f;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (int t = 0; t <= pos; t++) {
                int base = t * kvDim + kvHead;
                uk.ac.manchester.tornado.api.types.vectors.Half2 k0 = keyCache.getHalf2(base);
                uk.ac.manchester.tornado.api.types.vectors.Half2 k1 = keyCache.getHalf2(base + 64);
                uk.ac.manchester.tornado.api.types.vectors.Half2 k2 = keyCache.getHalf2(base + 128);
                uk.ac.manchester.tornado.api.types.vectors.Half2 k3 = keyCache.getHalf2(base + 192);
                float partial = q0 * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(k0);
                partial += q1 * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(k0);
                partial += q2 * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(k1);
                partial += q3 * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(k1);
                partial += q4 * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(k2);
                partial += q5 * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(k2);
                partial += q6 * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(k3);
                partial += q7 * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(k3);
                partial += ctx.simdShuffleDown(partial, 16);
                partial += ctx.simdShuffleDown(partial, 8);
                partial += ctx.simdShuffleDown(partial, 4);
                partial += ctx.simdShuffleDown(partial, 2);
                partial += ctx.simdShuffleDown(partial, 1);
                float score = ctx.simdBroadcastFirst(partial) * invSqrt;
                float newM = TornadoMath.max(m, score);
                float corr = m == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(m - newM);
                float e = TornadoMath.exp(score - newM);
                uk.ac.manchester.tornado.api.types.vectors.Half2 v0 = valueCache.getHalf2(base);
                uk.ac.manchester.tornado.api.types.vectors.Half2 v1 =
                        valueCache.getHalf2(base + 64);
                uk.ac.manchester.tornado.api.types.vectors.Half2 v2 =
                        valueCache.getHalf2(base + 128);
                uk.ac.manchester.tornado.api.types.vectors.Half2 v3 =
                        valueCache.getHalf2(base + 192);
                a0 = a0 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(v0);
                a1 = a1 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(v0);
                a2 = a2 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(v1);
                a3 = a3 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(v1);
                a4 = a4 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(v2);
                a5 = a5 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(v2);
                a6 = a6 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(v3);
                a7 = a7 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(v3);
                l = l * corr + e;
                m = newM;
            }
            float inv = 1.0f / l;
            out.set(qBase, (a0 * inv) * logistic(attnGate.get(qBase)));
            out.set(qBase + 1, (a1 * inv) * logistic(attnGate.get(qBase + 1)));
            out.set(qBase + 64, (a2 * inv) * logistic(attnGate.get(qBase + 64)));
            out.set(qBase + 65, (a3 * inv) * logistic(attnGate.get(qBase + 65)));
            out.set(qBase + 128, (a4 * inv) * logistic(attnGate.get(qBase + 128)));
            out.set(qBase + 129, (a5 * inv) * logistic(attnGate.get(qBase + 129)));
            out.set(qBase + 192, (a6 * inv) * logistic(attnGate.get(qBase + 192)));
            out.set(qBase + 193, (a7 * inv) * logistic(attnGate.get(qBase + 193)));
        }
    }

    /**
     * Warp-per-head online-softmax paged causal attention for trunk verification ({@code headDim ==
     * 256}) over FP16 KV with {@code Half2} loads and zero workgroup barriers per KV position.
     * Launch with {@code maxRows * nHeads} workgroups of 32 lanes.
     */
    public static void verifyAttentionFP16PagedWarp256(
            KernelContext ctx,
            FloatArray attnQ,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            FloatArray out,
            IntArray blockTable,
            int nHeads,
            int kvMul,
            int kvDim,
            int layerOff,
            int blockCfg,
            int blockStride,
            IntArray info) {
        int lane = ctx.localIdx;
        int g = ctx.groupIdx;
        int row = g / nHeads;
        int h = g - row * nHeads;
        if (row < info.get(1)) {
            int pos = info.get(0) + row;
            int slot = info.get(2);
            int d0 = lane << 1;
            int kvHead = (h / kvMul) * 256 + d0;
            float invSqrt = 1.0f / 16.0f;
            int qBase = g * 256 + d0;
            float q0 = attnQ.get(qBase);
            float q1 = attnQ.get(qBase + 1);
            float q2 = attnQ.get(qBase + 64);
            float q3 = attnQ.get(qBase + 65);
            float q4 = attnQ.get(qBase + 128);
            float q5 = attnQ.get(qBase + 129);
            float q6 = attnQ.get(qBase + 192);
            float q7 = attnQ.get(qBase + 193);
            float m = Float.NEGATIVE_INFINITY;
            float l = 0.0f;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (int t = 0; t <= pos; t++) {
                int base =
                        KvBlockAddress.offset(
                                        blockTable, slot, t, layerOff, kvDim, blockCfg, blockStride)
                                + kvHead;
                uk.ac.manchester.tornado.api.types.vectors.Half2 k0 = keyCache.getHalf2(base);
                uk.ac.manchester.tornado.api.types.vectors.Half2 k1 = keyCache.getHalf2(base + 64);
                uk.ac.manchester.tornado.api.types.vectors.Half2 k2 = keyCache.getHalf2(base + 128);
                uk.ac.manchester.tornado.api.types.vectors.Half2 k3 = keyCache.getHalf2(base + 192);
                float partial = q0 * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(k0);
                partial += q1 * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(k0);
                partial += q2 * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(k1);
                partial += q3 * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(k1);
                partial += q4 * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(k2);
                partial += q5 * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(k2);
                partial += q6 * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(k3);
                partial += q7 * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(k3);
                partial += ctx.simdShuffleDown(partial, 16);
                partial += ctx.simdShuffleDown(partial, 8);
                partial += ctx.simdShuffleDown(partial, 4);
                partial += ctx.simdShuffleDown(partial, 2);
                partial += ctx.simdShuffleDown(partial, 1);
                float score = ctx.simdBroadcastFirst(partial) * invSqrt;
                float newM = TornadoMath.max(m, score);
                float corr = m == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(m - newM);
                float e = TornadoMath.exp(score - newM);
                uk.ac.manchester.tornado.api.types.vectors.Half2 v0 = valueCache.getHalf2(base);
                uk.ac.manchester.tornado.api.types.vectors.Half2 v1 =
                        valueCache.getHalf2(base + 64);
                uk.ac.manchester.tornado.api.types.vectors.Half2 v2 =
                        valueCache.getHalf2(base + 128);
                uk.ac.manchester.tornado.api.types.vectors.Half2 v3 =
                        valueCache.getHalf2(base + 192);
                a0 = a0 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(v0);
                a1 = a1 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(v0);
                a2 = a2 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(v1);
                a3 = a3 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(v1);
                a4 = a4 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(v2);
                a5 = a5 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(v2);
                a6 = a6 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.lowFloat(v3);
                a7 = a7 * corr + e * uk.ac.manchester.tornado.api.types.vectors.Half2.highFloat(v3);
                l = l * corr + e;
                m = newM;
            }
            float inv = 1.0f / l;
            out.set(qBase, a0 * inv);
            out.set(qBase + 1, a1 * inv);
            out.set(qBase + 64, a2 * inv);
            out.set(qBase + 65, a3 * inv);
            out.set(qBase + 128, a4 * inv);
            out.set(qBase + 129, a5 * inv);
            out.set(qBase + 192, a6 * inv);
            out.set(qBase + 193, a7 * inv);
        }
    }

    /**
     * Single-pass online-softmax causal attention for {@code blk.40} over its contiguous FP16 KV
     * cache, with fused logistic output gate. Works at any context length with zero score scratch.
     * Launch with {@code maxRows * nHeads} workgroups of {@link #ATTN_LOCAL} lanes.
     */
    public static void mtpAttentionFP16(
            KernelContext ctx,
            FloatArray attnQ,
            FloatArray attnGate,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            FloatArray out,
            int nHeads,
            int kvMul,
            int headDim,
            int kvDim,
            IntArray info) {
        int g = ctx.groupIdx;
        int active = info.get(1);
        if (g >= active * nHeads) {
            return;
        }
        int row = g / nHeads;
        int h = g - row * nHeads;
        int tid = ctx.localIdx;
        int pos = info.get(0) + row;
        int qBase = (row * nHeads + h) * headDim;
        int kvHead = (h / kvMul) * headDim;
        float scale = 1.0f / TornadoMath.sqrt((float) headDim);

        float[] qSh = ctx.allocateFloatLocalArray(256);
        float[] reduceBuf = ctx.allocateFloatLocalArray(ATTN_LOCAL);
        for (int d = tid; d < headDim; d += ATTN_LOCAL) {
            qSh[d] = attnQ.get(qBase + d);
        }
        ctx.localBarrier();

        float m = Float.NEGATIVE_INFINITY;
        float l = 0.0f;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        int d0 = tid;
        int d1 = tid + ATTN_LOCAL;

        for (int t = 0; t <= pos; t++) {
            int kvBase = t * kvDim + kvHead;
            float part = 0.0f;
            if (d0 < headDim) {
                part += qSh[d0] * keyCache.get(kvBase + d0).getFloat32();
            }
            if (d1 < headDim) {
                part += qSh[d1] * keyCache.get(kvBase + d1).getFloat32();
            }
            reduceBuf[tid] = part;
            float score = reduceLocal(ctx, reduceBuf, ATTN_LOCAL) * scale;
            float mNew = TornadoMath.max(m, score);
            float alpha = m == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(m - mNew);
            float p = TornadoMath.exp(score - mNew);
            l = l * alpha + p;
            if (d0 < headDim) {
                acc0 = acc0 * alpha + p * valueCache.get(kvBase + d0).getFloat32();
            }
            if (d1 < headDim) {
                acc1 = acc1 * alpha + p * valueCache.get(kvBase + d1).getFloat32();
            }
            m = mNew;
        }
        float invL = l > 0.0f ? 1.0f / l : 0.0f;
        if (d0 < headDim) {
            out.set(qBase + d0, (acc0 * invL) * logistic(attnGate.get(qBase + d0)));
        }
        if (d1 < headDim) {
            out.set(qBase + d1, (acc1 * invL) * logistic(attnGate.get(qBase + d1)));
        }
    }

    // ---- trunk paged small-batch attention (FP16 / FP32 / Q8_0, dense or sparse) ---------------

    /**
     * Online-softmax paged causal attention for small-batch trunk verification over FP16 KV (flat
     * or per-layer with {@code kvLayer == 0}), supporting both dense ({@code sparse == 0}) and
     * block-sparse ({@code sparse != 0}) queries. Launch with {@code maxRows * nHeads} workgroups
     * of {@link #ATTN_LOCAL} lanes.
     */
    public static void verifyAttentionFP16Paged(
            KernelContext ctx,
            FloatArray attnQ,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            FloatArray out,
            IntArray blockTable,
            int nHeads,
            int kvMul,
            int headDim,
            int kvDim,
            int layerOff,
            int blockCfg,
            int blockStride,
            IntArray info) {
        int g = ctx.groupIdx;
        int active = info.get(1);
        if (g >= active * nHeads) {
            return;
        }
        int row = g / nHeads;
        int h = g - row * nHeads;
        int tid = ctx.localIdx;
        int pos = info.get(0) + row;
        int slot = info.get(2);
        int qBase = (row * nHeads + h) * headDim;
        int kvHead = (h / kvMul) * headDim;
        float scale = 1.0f / TornadoMath.sqrt((float) headDim);

        float[] qSh = ctx.allocateFloatLocalArray(256);
        float[] reduceBuf = ctx.allocateFloatLocalArray(ATTN_LOCAL);
        for (int d = tid; d < headDim; d += ATTN_LOCAL) {
            qSh[d] = attnQ.get(qBase + d);
        }
        ctx.localBarrier();

        float m = Float.NEGATIVE_INFINITY;
        float l = 0.0f;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        int d0 = tid;
        int d1 = tid + ATTN_LOCAL;

        for (int t = 0; t <= pos; t++) {
            int kvBase =
                    KvBlockAddress.offset(
                                    blockTable, slot, t, layerOff, kvDim, blockCfg, blockStride)
                            + kvHead;
            float part = 0.0f;
            if (d0 < headDim) {
                part += qSh[d0] * keyCache.get(kvBase + d0).getFloat32();
            }
            if (d1 < headDim) {
                part += qSh[d1] * keyCache.get(kvBase + d1).getFloat32();
            }
            reduceBuf[tid] = part;
            float score = reduceLocal(ctx, reduceBuf, ATTN_LOCAL) * scale;
            float mNew = TornadoMath.max(m, score);
            float alpha = m == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(m - mNew);
            float p = TornadoMath.exp(score - mNew);
            l = l * alpha + p;
            if (d0 < headDim) {
                acc0 = acc0 * alpha + p * valueCache.get(kvBase + d0).getFloat32();
            }
            if (d1 < headDim) {
                acc1 = acc1 * alpha + p * valueCache.get(kvBase + d1).getFloat32();
            }
            m = mNew;
        }
        float invL = l > 0.0f ? 1.0f / l : 0.0f;
        if (d0 < headDim) {
            out.set(qBase + d0, acc0 * invL);
        }
        if (d1 < headDim) {
            out.set(qBase + d1, acc1 * invL);
        }
    }

    /** FP32 paged KV variant of {@link #verifyAttentionFP16Paged}. */
    public static void verifyAttentionFP32Paged(
            KernelContext ctx,
            FloatArray attnQ,
            FloatArray keyCache,
            FloatArray valueCache,
            FloatArray out,
            IntArray blockTable,
            int nHeads,
            int kvMul,
            int headDim,
            int kvDim,
            int layerOff,
            int blockCfg,
            int blockStride,
            IntArray info) {
        int g = ctx.groupIdx;
        int active = info.get(1);
        if (g >= active * nHeads) {
            return;
        }
        int row = g / nHeads;
        int h = g - row * nHeads;
        int tid = ctx.localIdx;
        int pos = info.get(0) + row;
        int slot = info.get(2);
        int qBase = (row * nHeads + h) * headDim;
        int kvHead = (h / kvMul) * headDim;
        float scale = 1.0f / TornadoMath.sqrt((float) headDim);

        float[] qSh = ctx.allocateFloatLocalArray(256);
        float[] reduceBuf = ctx.allocateFloatLocalArray(ATTN_LOCAL);
        for (int d = tid; d < headDim; d += ATTN_LOCAL) {
            qSh[d] = attnQ.get(qBase + d);
        }
        ctx.localBarrier();

        float m = Float.NEGATIVE_INFINITY;
        float l = 0.0f;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        int d0 = tid;
        int d1 = tid + ATTN_LOCAL;

        for (int t = 0; t <= pos; t++) {
            int kvBase =
                    KvBlockAddress.offset(
                                    blockTable, slot, t, layerOff, kvDim, blockCfg, blockStride)
                            + kvHead;
            float part = 0.0f;
            if (d0 < headDim) {
                part += qSh[d0] * keyCache.get(kvBase + d0);
            }
            if (d1 < headDim) {
                part += qSh[d1] * keyCache.get(kvBase + d1);
            }
            reduceBuf[tid] = part;
            float score = reduceLocal(ctx, reduceBuf, ATTN_LOCAL) * scale;
            float mNew = TornadoMath.max(m, score);
            float alpha = m == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(m - mNew);
            float p = TornadoMath.exp(score - mNew);
            l = l * alpha + p;
            if (d0 < headDim) {
                acc0 = acc0 * alpha + p * valueCache.get(kvBase + d0);
            }
            if (d1 < headDim) {
                acc1 = acc1 * alpha + p * valueCache.get(kvBase + d1);
            }
            m = mNew;
        }
        float invL = l > 0.0f ? 1.0f / l : 0.0f;
        if (d0 < headDim) {
            out.set(qBase + d0, acc0 * invL);
        }
        if (d1 < headDim) {
            out.set(qBase + d1, acc1 * invL);
        }
    }

    // ---- inline-checkpointing recurrent verify scans -------------------------------------------

    /**
     * Causal 1D depthwise convolution + SiLU + 3-way split into {@code q, k, v} for {@code info[1]}
     * active tokens, saving post-step convolution windows for steps {@code 0 .. active - 2} into
     * {@code convCheckpoints[step * convTotal + ...]}.
     */
    public static void causalConv1dSiluSplitVerify(
            KernelContext ctx,
            FloatArray inputBatch,
            FloatArray weight,
            FloatArray window,
            FloatArray convCheckpoints,
            FloatArray qOut,
            FloatArray kOut,
            FloatArray vOut,
            int dimA,
            int dimB,
            int dimC,
            int kernel,
            int windowOffset,
            int convTotal,
            IntArray info) {
        int ch = ctx.globalIdx;
        int channels = dimA + dimB + dimC;
        if (ch >= channels) {
            return;
        }
        int active = info.get(1);
        int checkpointSlots = info.get(3);
        int history = kernel - 1;
        int wBase = ch * kernel;
        int hBase = windowOffset + ch * history;

        for (int row = 0; row < active; row++) {
            float x = inputBatch.get(row * channels + ch);
            float sum = 0.0f;
            for (int t = 0; t < history; t++) {
                sum += weight.get(wBase + t) * window.get(hBase + t);
            }
            sum += weight.get(wBase + history) * x;
            float val = sum * logistic(sum);
            if (ch < dimA) {
                qOut.set(row * dimA + ch, val);
            } else if (ch < dimA + dimB) {
                kOut.set(row * dimB + (ch - dimA), val);
            } else {
                vOut.set(row * dimC + (ch - dimA - dimB), val);
            }
            for (int t = 0; t + 1 < history; t++) {
                window.set(hBase + t, window.get(hBase + t + 1));
            }
            if (history > 0) {
                window.set(hBase + history - 1, x);
            }
            if (row < checkpointSlots && row + 1 < active) {
                int ckBase = row * convTotal + hBase;
                for (int t = 0; t < history; t++) {
                    convCheckpoints.set(ckBase + t, window.get(hBase + t));
                }
            }
        }
    }

    /**
     * Coalesced shared-memory DeltaNet verify scan with inline per-step checkpointing for {@code
     * stateDim == 128}: one 32-lane workgroup owns 32 contiguous columns of one value head, staging
     * its {@code 128 x 32} state slice once in LDS ({@code 16 KiB}) with 100% coalesced 128-byte
     * loads and stores for {@code state} and {@code deltaCheckpoints}. Launch with {@code
     * valueHeads * 4} workgroups of 32 lanes.
     */
    public static void deltaRuleVerifyShared128(
            KernelContext ctx,
            FloatArray qBatch,
            FloatArray kBatch,
            FloatArray vBatch,
            FloatArray decayBatch,
            FloatArray betaBatch,
            FloatArray state,
            FloatArray deltaCheckpoints,
            FloatArray outBatch,
            int valueHeads,
            int keyHeads,
            int stateOffset,
            int deltaTotal,
            IntArray info) {
        int lane = ctx.localIdx;
        int group = ctx.groupIdx;
        int head = group >> 2;
        int column = ((group & 3) << 5) + lane;
        int active = info.get(1);
        int checkpointSlots = info.get(3);

        int stateBase = stateOffset + (head << 14) + column;
        int keyBase = (head % keyHeads) * 128;
        int valBase = head * 128;
        int keyRowStride = keyHeads * 128;
        int valRowStride = valueHeads * 128;

        float[] tile = ctx.allocateFloatLocalArray(128 * 32);
        for (int i = 0; i < 128; i++) {
            tile[(i << 5) + lane] = state.get(stateBase + (i << 7));
        }

        for (int row = 0; row < active; row++) {
            float g = decayBatch.get(row * valueHeads + head);
            float b = betaBatch.get(row * valueHeads + head);
            int keyRow = row * keyRowStride + keyBase;
            int valRow = row * valRowStride + valBase;

            float pred = 0.0f;
            for (int i = 0; i < 128; i++) {
                int tIdx = (i << 5) + lane;
                float dec = tile[tIdx] * g;
                tile[tIdx] = dec;
                pred += dec * kBatch.get(keyRow + i);
            }
            float corr = (vBatch.get(valRow + column) - pred) * b;
            float readout = 0.0f;
            for (int i = 0; i < 128; i++) {
                int tIdx = (i << 5) + lane;
                float upd = tile[tIdx] + kBatch.get(keyRow + i) * corr;
                tile[tIdx] = upd;
                readout += upd * qBatch.get(keyRow + i);
            }
            outBatch.set(valRow + column, readout);

            if (row < checkpointSlots && row + 1 < active) {
                int ckBase = row * deltaTotal + stateBase;
                for (int i = 0; i < 128; i++) {
                    deltaCheckpoints.set(ckBase + (i << 7), tile[(i << 5) + lane]);
                }
            }
        }

        for (int i = 0; i < 128; i++) {
            state.set(stateBase + (i << 7), tile[(i << 5) + lane]);
        }
    }

    /**
     * Delta-net recurrent scan across {@code info[1]} active tokens, saving post-step state columns
     * for steps {@code 0 .. active - 2} into {@code deltaCheckpoints[step * deltaTotal + ...]}. One
     * lane per {@code (valueHead, column)}.
     */
    public static void deltaRuleVerify(
            KernelContext ctx,
            FloatArray qBatch,
            FloatArray kBatch,
            FloatArray vBatch,
            FloatArray decayBatch,
            FloatArray betaBatch,
            FloatArray state,
            FloatArray deltaCheckpoints,
            FloatArray outBatch,
            int valueHeads,
            int keyHeads,
            int stateDim,
            int stateOffset,
            int deltaTotal,
            IntArray info) {
        int lane = ctx.globalIdx;
        if (lane >= valueHeads * stateDim) {
            return;
        }
        int head = lane / stateDim;
        int col = lane - head * stateDim;
        int stateBase = stateOffset + head * stateDim * stateDim;
        int keyBase = (head % keyHeads) * stateDim;
        int valBase = head * stateDim;
        int keyStride = keyHeads * stateDim;
        int valStride = valueHeads * stateDim;
        int active = info.get(1);
        int checkpointSlots = info.get(3);

        for (int row = 0; row < active; row++) {
            float g = decayBatch.get(row * valueHeads + head);
            float b = betaBatch.get(row * valueHeads + head);
            int keyRow = row * keyStride + keyBase;
            int valRow = row * valStride + valBase;

            float pred = 0.0f;
            for (int i = 0; i < stateDim; i++) {
                int idx = stateBase + i * stateDim + col;
                float dec = state.get(idx) * g;
                state.set(idx, dec);
                pred += dec * kBatch.get(keyRow + i);
            }
            float corr = (vBatch.get(valRow + col) - pred) * b;
            float readout = 0.0f;
            for (int i = 0; i < stateDim; i++) {
                int idx = stateBase + i * stateDim + col;
                float upd = state.get(idx) + kBatch.get(keyRow + i) * corr;
                state.set(idx, upd);
                readout += upd * qBatch.get(keyRow + i);
                if (row < checkpointSlots && row + 1 < active) {
                    deltaCheckpoints.set(row * deltaTotal + idx, upd);
                }
            }
            outBatch.set(valRow + col, readout);
        }
    }

    /**
     * PLE dilated causal convolution + residual update for {@code info[1]} active tokens, saving
     * post-step {@code past} history for steps {@code 0 .. active - 2} into {@code
     * pleCheckpoints[step * history * hcDim + ...]}.
     */
    public static void pleConvResidualVerify(
            KernelContext ctx,
            FloatArray residual,
            FloatArray gated,
            FloatArray normalized,
            FloatArray past,
            FloatArray pleCheckpoints,
            FloatArray conv,
            int hcDim,
            int kernel,
            int dilation,
            int history,
            IntArray info) {
        int ch = ctx.globalIdx;
        if (ch >= hcDim) {
            return;
        }
        int active = info.get(1);
        int checkpointSlots = info.get(3);
        int startPos = info.get(0);
        int pleTotal = history * hcDim;

        for (int t = 0; t < active; t++) {
            boolean fresh = (startPos + t) == 0;
            if (fresh) {
                for (int j = 0; j < history; j++) {
                    past.set(j * hcDim + ch, 0.0f);
                }
            }
            float normCur = normalized.get(t * hcDim + ch);
            float acc = 0.0f;
            for (int k = 0; k < kernel; k++) {
                int back = (kernel - 1 - k) * dilation;
                float xv;
                if (back == 0) {
                    xv = normCur;
                } else {
                    int slot = history - back;
                    xv = slot >= 0 ? past.get(slot * hcDim + ch) : 0.0f;
                }
                acc += conv.get(ch * kernel + k) * xv;
            }
            int at = t * hcDim + ch;
            residual.set(at, residual.get(at) + gated.get(at) + acc * logistic(acc));
            for (int j = 0; j + 1 < history; j++) {
                past.set(j * hcDim + ch, past.get((j + 1) * hcDim + ch));
            }
            if (history > 0) {
                past.set((history - 1) * hcDim + ch, normCur);
            }
            if (t < checkpointSlots && t + 1 < active) {
                int ckBase = t * pleTotal;
                for (int j = 0; j < history; j++) {
                    pleCheckpoints.set(ckBase + j * hcDim + ch, past.get(j * hcDim + ch));
                }
            }
        }
    }

    /**
     * Updates one sparse attention layer's indexer ring and complete block keys across {@code
     * info[1]} active verify rows, saving post-step ring snapshots for steps {@code 0 .. active -
     * 2} into {@code ringCheckpoints}. One workgroup of {@link #ATTN_LOCAL} lanes.
     */
    public static void indexBlockKeyVerify(
            KernelContext ctx,
            FloatArray rawKeysBatch,
            FloatArray ring,
            FloatArray ringCheckpoints,
            FloatArray norm,
            FloatArray freqCisReal,
            FloatArray freqCisImag,
            FloatArray blockKeys,
            IntArray info,
            int headDim,
            int ratio,
            int rotaryDim,
            int ringOffset,
            int ringTotal,
            int keyOffset,
            float eps) {
        int tid = ctx.localIdx;
        int startPos = info.get(0);
        int active = info.get(1);
        int checkpointSlots = info.get(3);
        float[] squares = ctx.allocateFloatLocalArray(ATTN_LOCAL);
        float[] key = ctx.allocateFloatLocalArray(headDim);
        int half = rotaryDim >> 1;

        for (int t = 0; t < active; t++) {
            int pos = startPos + t;
            int row = pos % ratio;
            int rawBase = t * headDim;
            for (int i = tid; i < headDim; i += ATTN_LOCAL) {
                ring.set(ringOffset + row * headDim + i, rawKeysBatch.get(rawBase + i));
            }
            ctx.localBarrier();
            if (row == ratio - 1) {
                int block = pos / ratio;
                float sq = 0.0f;
                for (int i = tid; i < headDim; i += ATTN_LOCAL) {
                    float mean = 0.0f;
                    for (int j = 0; j < ratio; j++) {
                        mean += ring.get(ringOffset + j * headDim + i);
                    }
                    mean /= ratio;
                    key[i] = mean;
                    sq += mean * mean;
                }
                squares[tid] = sq;
                float inv =
                        1.0f
                                / TornadoMath.sqrt(
                                        reduceLocal(ctx, squares, ATTN_LOCAL) / headDim + eps);
                for (int i = tid; i < headDim; i += ATTN_LOCAL) {
                    key[i] = key[i] * inv * norm.get(i);
                }
                ctx.localBarrier();
                int freq = block * ratio * half;
                int out = keyOffset + block * headDim;
                for (int i = tid; i < headDim; i += ATTN_LOCAL) {
                    if (i >= rotaryDim) {
                        blockKeys.set(out + i, key[i]);
                    }
                    if (i < half) {
                        float re = freqCisReal.get(freq + i);
                        float im = freqCisImag.get(freq + i);
                        blockKeys.set(out + i, key[i] * re - key[i + half] * im);
                        blockKeys.set(out + i + half, key[i] * im + key[i + half] * re);
                    }
                }
                ctx.localBarrier();
            }
            if (t < checkpointSlots && t + 1 < active) {
                int ckBase = t * ringTotal + ringOffset;
                int sliceLen = ratio * headDim;
                for (int i = tid; i < sliceLen; i += ATTN_LOCAL) {
                    ringCheckpoints.set(ckBase + i, ring.get(ringOffset + i));
                }
                ctx.localBarrier();
            }
        }
    }

    // ---- dedicated blk.40 sparse attention indexer & contiguous sparse attention ---------------

    /**
     * Updates {@code blk.40}'s committed indexer ring and block keys across {@code info[1]}
     * committed KV-update rows starting at {@code info[0]}. One workgroup of {@link #ATTN_LOCAL}
     * lanes.
     */
    public static void mtpIndexBlockKeyUpdate(
            KernelContext ctx,
            FloatArray rawKeysBatch,
            FloatArray ring,
            FloatArray norm,
            FloatArray freqCisReal,
            FloatArray freqCisImag,
            FloatArray blockKeys,
            IntArray info,
            int headDim,
            int ratio,
            int rotaryDim,
            float eps) {
        int tid = ctx.localIdx;
        int startPos = info.get(0);
        int active = info.get(1);
        float[] squares = ctx.allocateFloatLocalArray(ATTN_LOCAL);
        float[] key = ctx.allocateFloatLocalArray(headDim);
        int half = rotaryDim >> 1;

        for (int t = 0; t < active; t++) {
            int pos = startPos + t;
            int row = pos % ratio;
            int rawBase = t * headDim;
            for (int i = tid; i < headDim; i += ATTN_LOCAL) {
                ring.set(row * headDim + i, rawKeysBatch.get(rawBase + i));
            }
            ctx.localBarrier();
            if (row == ratio - 1) {
                int block = pos / ratio;
                float sq = 0.0f;
                for (int i = tid; i < headDim; i += ATTN_LOCAL) {
                    float mean = 0.0f;
                    for (int j = 0; j < ratio; j++) {
                        mean += ring.get(j * headDim + i);
                    }
                    mean /= ratio;
                    key[i] = mean;
                    sq += mean * mean;
                }
                squares[tid] = sq;
                float inv =
                        1.0f
                                / TornadoMath.sqrt(
                                        reduceLocal(ctx, squares, ATTN_LOCAL) / headDim + eps);
                for (int i = tid; i < headDim; i += ATTN_LOCAL) {
                    key[i] = key[i] * inv * norm.get(i);
                }
                ctx.localBarrier();
                int freq = block * ratio * half;
                int out = block * headDim;
                for (int i = tid; i < headDim; i += ATTN_LOCAL) {
                    if (i >= rotaryDim) {
                        blockKeys.set(out + i, key[i]);
                    }
                    if (i < half) {
                        float re = freqCisReal.get(freq + i);
                        float im = freqCisImag.get(freq + i);
                        blockKeys.set(out + i, key[i] * re - key[i + half] * im);
                        blockKeys.set(out + i + half, key[i] * im + key[i + half] * re);
                    }
                }
                ctx.localBarrier();
            }
        }
    }

    /**
     * Updates {@code blk.40}'s indexer ring and block keys for a single draft step at {@code pos =
     * info[0]}. When {@code info[2] == 0} (committed anchor step {@code pos - 1}), updates {@code
     * committedRing} and mirrors it into {@code draftRing}; when {@code info[2] > 0} (speculative
     * chained draft), updates only {@code draftRing} so rejected drafts never corrupt the committed
     * ring. One workgroup of {@link #ATTN_LOCAL} lanes.
     */
    public static void mtpIndexBlockKeyDraft(
            KernelContext ctx,
            FloatArray rawKey,
            FloatArray committedRing,
            FloatArray draftRing,
            FloatArray norm,
            FloatArray freqCisReal,
            FloatArray freqCisImag,
            FloatArray blockKeys,
            IntArray info,
            int headDim,
            int ratio,
            int rotaryDim,
            float eps) {
        int tid = ctx.localIdx;
        int pos = info.get(0);
        int draftStep = info.get(2);
        int row = pos % ratio;
        int ringLen = ratio * headDim;
        float[] squares = ctx.allocateFloatLocalArray(ATTN_LOCAL);
        float[] key = ctx.allocateFloatLocalArray(headDim);
        int half = rotaryDim >> 1;

        if (draftStep == 0) {
            for (int i = tid; i < headDim; i += ATTN_LOCAL) {
                committedRing.set(row * headDim + i, rawKey.get(i));
            }
            ctx.localBarrier();
            for (int i = tid; i < ringLen; i += ATTN_LOCAL) {
                draftRing.set(i, committedRing.get(i));
            }
            ctx.localBarrier();
        } else {
            for (int i = tid; i < headDim; i += ATTN_LOCAL) {
                draftRing.set(row * headDim + i, rawKey.get(i));
            }
            ctx.localBarrier();
        }

        if (row == ratio - 1) {
            int block = pos / ratio;
            float sq = 0.0f;
            for (int i = tid; i < headDim; i += ATTN_LOCAL) {
                float mean = 0.0f;
                for (int j = 0; j < ratio; j++) {
                    mean += draftRing.get(j * headDim + i);
                }
                mean /= ratio;
                key[i] = mean;
                sq += mean * mean;
            }
            squares[tid] = sq;
            float inv =
                    1.0f / TornadoMath.sqrt(reduceLocal(ctx, squares, ATTN_LOCAL) / headDim + eps);
            for (int i = tid; i < headDim; i += ATTN_LOCAL) {
                key[i] = key[i] * inv * norm.get(i);
            }
            ctx.localBarrier();
            int freq = block * ratio * half;
            int out = block * headDim;
            for (int i = tid; i < headDim; i += ATTN_LOCAL) {
                if (i >= rotaryDim) {
                    blockKeys.set(out + i, key[i]);
                }
                if (i < half) {
                    float re = freqCisReal.get(freq + i);
                    float im = freqCisImag.get(freq + i);
                    blockKeys.set(out + i, key[i] * re - key[i + half] * im);
                    blockKeys.set(out + i + half, key[i] * im + key[i + half] * re);
                }
            }
        }
    }

    /**
     * Selects up to {@code budget} top-scoring complete blocks plus the incomplete tail block into
     * contiguous logical block indices {@code table[0 .. budget]} and writes {@code selected[0] =
     * positions - 1}. Mirrors {@code Qwen4ExpIndexerKernels.select} (earlier block wins ties) over
     * {@code blk.40}'s contiguous KV store. One workgroup of {@link #ATTN_LOCAL} lanes.
     */
    public static void mtpIndexSelectContiguous(
            KernelContext ctx,
            FloatArray scores,
            IntArray info,
            IntArray table,
            IntArray selected,
            int ratio,
            int budget) {
        int tid = ctx.localIdx;
        int visible = info.get(0) + 1;
        int complete = visible / ratio;
        int tail = visible - complete * ratio;
        int chosen = TornadoMath.min(complete, budget);

        float[] reduceMin = ctx.allocateFloatLocalArray(ATTN_LOCAL);
        float[] reduceMax = ctx.allocateFloatLocalArray(ATTN_LOCAL);
        int[] counts = ctx.allocateIntLocalArray(ATTN_LOCAL);
        int[] ties = ctx.allocateIntLocalArray(ATTN_LOCAL);

        if (complete <= budget) {
            for (int b = tid; b < complete; b += ATTN_LOCAL) {
                table.set(b, b);
            }
        } else {
            int run = (complete + ATTN_LOCAL - 1) / ATTN_LOCAL;
            int from = TornadoMath.min(tid * run, complete);
            int to = TornadoMath.min(from + run, complete);
            float lo = Float.POSITIVE_INFINITY;
            float hi = Float.NEGATIVE_INFINITY;
            for (int b = from; b < to; b++) {
                float s = scores.get(b);
                lo = TornadoMath.min(lo, s);
                hi = TornadoMath.max(hi, s);
            }
            reduceMin[tid] = lo;
            reduceMax[tid] = hi;
            ctx.localBarrier();
            for (int stride = ATTN_LOCAL >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    reduceMin[tid] = TornadoMath.min(reduceMin[tid], reduceMin[tid + stride]);
                    reduceMax[tid] = TornadoMath.max(reduceMax[tid], reduceMax[tid + stride]);
                }
                ctx.localBarrier();
            }
            float low = reduceMin[0];
            float high = reduceMax[0] + 1.0f;
            for (int it = 0; it < 64; it++) {
                float mid = 0.5f * (low + high);
                int count = 0;
                for (int b = from; b < to; b++) {
                    count += scores.get(b) >= mid ? 1 : 0;
                }
                counts[tid] = count;
                ctx.localBarrier();
                for (int stride = ATTN_LOCAL >> 1; stride > 0; stride >>= 1) {
                    if (tid < stride) {
                        counts[tid] += counts[tid + stride];
                    }
                    ctx.localBarrier();
                }
                int total = counts[0];
                ctx.localBarrier();
                float nextLow = total >= budget ? mid : low;
                float nextHigh = total >= budget ? high : mid;
                low = nextLow;
                high = nextHigh;
            }
            int above = 0;
            int tied = 0;
            for (int b = from; b < to; b++) {
                float s = scores.get(b);
                above += s >= high ? 1 : 0;
                tied += s >= low && s < high ? 1 : 0;
            }
            counts[tid] = above;
            ties[tid] = tied;
            ctx.localBarrier();
            int aboveBefore = 0;
            int aboveAll = 0;
            int tiedBefore = 0;
            for (int i = 0; i < ATTN_LOCAL; i++) {
                int before = i < tid ? 1 : 0;
                aboveBefore += before * counts[i];
                aboveAll += counts[i];
                tiedBefore += before * ties[i];
            }
            int need = budget - aboveAll;
            int out = aboveBefore + TornadoMath.min(tiedBefore, need);
            int tie = tiedBefore;
            for (int b = from; b < to; b++) {
                float s = scores.get(b);
                int isTie = s >= low && s < high ? 1 : 0;
                int take = (s >= high ? 1 : 0) + (tie < need ? isTie : 0);
                tie += isTie;
                if (take == 1) {
                    table.set(out, b);
                }
                out += take;
            }
        }
        if (tid == 0) {
            if (tail > 0) {
                table.set(chosen, complete);
            }
            selected.set(0, chosen * ratio + tail - 1);
            selected.set(1, 0);
        }
    }

    /**
     * Warp-per-head sparse online-softmax causal attention for {@code blk.40} ({@code headDim ==
     * 256}) over contiguous FP16 KV using logical block table {@code table} and {@code selected[0]}
     * from {@link #mtpIndexSelectContiguous}, with fused logistic output gate. Launch with {@code
     * nHeads} workgroups of 32 lanes.
     */
    public static void mtpAttentionFP16SparseWarp256(
            KernelContext ctx,
            FloatArray attnQ,
            FloatArray attnGate,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            IntArray table,
            IntArray selected,
            FloatArray out,
            int nHeads,
            int kvMul,
            int kvDim,
            int ratio) {
        int lane = ctx.localIdx;
        int h = ctx.groupIdx;
        if (h < nHeads) {
            int positions = selected.get(0) + 1;
            int d0 = lane << 1;
            int kvHead = (h / kvMul) * 256 + d0;
            float invSqrt = 1.0f / 16.0f;
            int qBase = h * 256 + d0;
            float q0 = attnQ.get(qBase);
            float q1 = attnQ.get(qBase + 1);
            float q2 = attnQ.get(qBase + 64);
            float q3 = attnQ.get(qBase + 65);
            float q4 = attnQ.get(qBase + 128);
            float q5 = attnQ.get(qBase + 129);
            float q6 = attnQ.get(qBase + 192);
            float q7 = attnQ.get(qBase + 193);
            float m = Float.NEGATIVE_INFINITY;
            float l = 0.0f;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (int p = 0; p < positions; p++) {
                int blk = p / ratio;
                int t = table.get(blk) * ratio + (p - blk * ratio);
                int base = t * kvDim + kvHead;
                Half2 k0 = keyCache.getHalf2(base);
                Half2 k1 = keyCache.getHalf2(base + 64);
                Half2 k2 = keyCache.getHalf2(base + 128);
                Half2 k3 = keyCache.getHalf2(base + 192);
                float partial = q0 * Half2.lowFloat(k0);
                partial += q1 * Half2.highFloat(k0);
                partial += q2 * Half2.lowFloat(k1);
                partial += q3 * Half2.highFloat(k1);
                partial += q4 * Half2.lowFloat(k2);
                partial += q5 * Half2.highFloat(k2);
                partial += q6 * Half2.lowFloat(k3);
                partial += q7 * Half2.highFloat(k3);
                partial += ctx.simdShuffleDown(partial, 16);
                partial += ctx.simdShuffleDown(partial, 8);
                partial += ctx.simdShuffleDown(partial, 4);
                partial += ctx.simdShuffleDown(partial, 2);
                partial += ctx.simdShuffleDown(partial, 1);
                float score = ctx.simdBroadcastFirst(partial) * invSqrt;
                float newM = TornadoMath.max(m, score);
                float corr = m == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(m - newM);
                float e = TornadoMath.exp(score - newM);
                Half2 v0 = valueCache.getHalf2(base);
                Half2 v1 = valueCache.getHalf2(base + 64);
                Half2 v2 = valueCache.getHalf2(base + 128);
                Half2 v3 = valueCache.getHalf2(base + 192);
                a0 = a0 * corr + e * Half2.lowFloat(v0);
                a1 = a1 * corr + e * Half2.highFloat(v0);
                a2 = a2 * corr + e * Half2.lowFloat(v1);
                a3 = a3 * corr + e * Half2.highFloat(v1);
                a4 = a4 * corr + e * Half2.lowFloat(v2);
                a5 = a5 * corr + e * Half2.highFloat(v2);
                a6 = a6 * corr + e * Half2.lowFloat(v3);
                a7 = a7 * corr + e * Half2.highFloat(v3);
                l = l * corr + e;
                m = newM;
            }
            float inv = 1.0f / l;
            out.set(qBase, (a0 * inv) * logistic(attnGate.get(qBase)));
            out.set(qBase + 1, (a1 * inv) * logistic(attnGate.get(qBase + 1)));
            out.set(qBase + 64, (a2 * inv) * logistic(attnGate.get(qBase + 64)));
            out.set(qBase + 65, (a3 * inv) * logistic(attnGate.get(qBase + 65)));
            out.set(qBase + 128, (a4 * inv) * logistic(attnGate.get(qBase + 128)));
            out.set(qBase + 129, (a5 * inv) * logistic(attnGate.get(qBase + 129)));
            out.set(qBase + 192, (a6 * inv) * logistic(attnGate.get(qBase + 192)));
            out.set(qBase + 193, (a7 * inv) * logistic(attnGate.get(qBase + 193)));
        }
    }

    /**
     * General {@code headDim <= 256} sparse online-softmax causal attention for {@code blk.40} over
     * contiguous FP16 KV with fused logistic output gate. Launch with {@code nHeads} workgroups of
     * {@link #ATTN_LOCAL} lanes.
     */
    public static void mtpAttentionFP16Sparse(
            KernelContext ctx,
            FloatArray attnQ,
            FloatArray attnGate,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            IntArray table,
            IntArray selected,
            FloatArray out,
            int nHeads,
            int kvMul,
            int headDim,
            int kvDim,
            int ratio) {
        int h = ctx.groupIdx;
        if (h >= nHeads) {
            return;
        }
        int tid = ctx.localIdx;
        int positions = selected.get(0) + 1;
        int qBase = h * headDim;
        int kvHead = (h / kvMul) * headDim;
        float scale = 1.0f / TornadoMath.sqrt((float) headDim);

        float[] qSh = ctx.allocateFloatLocalArray(256);
        float[] reduceBuf = ctx.allocateFloatLocalArray(ATTN_LOCAL);
        for (int d = tid; d < headDim; d += ATTN_LOCAL) {
            qSh[d] = attnQ.get(qBase + d);
        }
        ctx.localBarrier();

        float m = Float.NEGATIVE_INFINITY;
        float l = 0.0f;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        int d0 = tid;
        int d1 = tid + ATTN_LOCAL;

        for (int p = 0; p < positions; p++) {
            int blk = p / ratio;
            int t = table.get(blk) * ratio + (p - blk * ratio);
            int kvBase = t * kvDim + kvHead;
            float part = 0.0f;
            if (d0 < headDim) {
                part += qSh[d0] * keyCache.get(kvBase + d0).getFloat32();
            }
            if (d1 < headDim) {
                part += qSh[d1] * keyCache.get(kvBase + d1).getFloat32();
            }
            reduceBuf[tid] = part;
            float score = reduceLocal(ctx, reduceBuf, ATTN_LOCAL) * scale;
            float mNew = TornadoMath.max(m, score);
            float alpha = m == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(m - mNew);
            float prob = TornadoMath.exp(score - mNew);
            l = l * alpha + prob;
            if (d0 < headDim) {
                acc0 = acc0 * alpha + prob * valueCache.get(kvBase + d0).getFloat32();
            }
            if (d1 < headDim) {
                acc1 = acc1 * alpha + prob * valueCache.get(kvBase + d1).getFloat32();
            }
            m = mNew;
        }
        float invL = l > 0.0f ? 1.0f / l : 0.0f;
        if (d0 < headDim) {
            out.set(qBase + d0, (acc0 * invL) * logistic(attnGate.get(qBase + d0)));
        }
        if (d1 < headDim) {
            out.set(qBase + d1, (acc1 * invL) * logistic(attnGate.get(qBase + d1)));
        }
    }
}

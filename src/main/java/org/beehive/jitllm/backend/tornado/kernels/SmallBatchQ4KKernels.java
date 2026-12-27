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
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.vectors.Half2;
import uk.ac.manchester.tornado.api.utils.QuantizationUtils;

/**
 * Fused multi-token ({@code 1 <= B <= 16}) {@code Q4_K DP4A} and {@code FP16} projection kernels
 * for small-batch speculative verification, drafter forward passes, and batched decode.
 *
 * <p>Each workgroup is one 32-lane wave owning one output row {@code rowId}. Every {@code Q4_K}
 * weight super-block (144 bytes) is fetched and unpacked <b>once</b> from device memory and
 * multiplied via {@code dp4a} against up to 16 Q8-quantized activation rows kept hot in L1/L2,
 * holding the 16 scalar accumulators in registers with zero LDS traffic. This keeps 16-token
 * parallel verification near single-token GDDR6 memory bandwidth.
 */
public final class SmallBatchQ4KKernels {

    /** Maximum number of tokens per launch supported by the register-resident batch kernels. */
    public static final int MAX_BATCH = 16;

    /** Wave size (lanes per output row). */
    public static final int WAVE_LOCAL = 32;

    private static final int QK = 32;
    private static final int QK_K = 256;
    private static final int BLOCK_BYTES = 144;
    private static final int SCALES_OFFSET = 4;
    private static final int QS_OFFSET = 16;

    private SmallBatchQ4KKernels() {}

    /**
     * Quantizes {@code activeRows = batchInfo[1]} rows of {@code x} (starting at row {@code
     * xRowOffset}) into Q8_0 blocks ({@code xQuants}, {@code xScales}, {@code xSums}).
     *
     * <p>Worker: {@code maxRows * (n / 32) * 32} global, {@code 32} local.
     */
    public static void quantizeActivationQ8BlocksBatch(
            KernelContext ctx,
            FloatArray x,
            IntArray xQuants,
            FloatArray xScales,
            IntArray xSums,
            IntArray batchInfo,
            int n,
            int xRowOffset) {
        int blocksPerRow = n >> 5;
        int row = ctx.groupIdx / blocksPerRow;
        int block = ctx.groupIdx - row * blocksPerRow;
        int lane = ctx.localIdx;

        float[] shared = ctx.allocateFloatLocalArray(QK);
        int[] sharedQuants = ctx.allocateIntLocalArray(QK);

        if (row < batchInfo.get(1)) {
            int srcBase = (xRowOffset + row) * n + block * QK;
            float value = x.get(srcBase + lane);
            shared[lane] = TornadoMath.abs(value);
            ctx.localBarrier();
            for (int stride = QK / 2; stride > 0; stride >>= 1) {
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

            int outBlock = row * blocksPerRow + block;
            if (lane < QK / 4) {
                int packed =
                        (sharedQuants[lane * 4] & 0xFF)
                                | ((sharedQuants[lane * 4 + 1] & 0xFF) << 8)
                                | ((sharedQuants[lane * 4 + 2] & 0xFF) << 16)
                                | ((sharedQuants[lane * 4 + 3] & 0xFF) << 24);
                xQuants.set(outBlock * (QK / 4) + lane, packed);
            }

            for (int stride = QK / 2; stride > 0; stride >>= 1) {
                if (lane < stride) {
                    shared[lane] += shared[lane + stride];
                }
                ctx.localBarrier();
            }
            if (lane == 0) {
                xScales.set(outBlock, maxAbs / 127.0f);
                xSums.set(outBlock, (int) shared[0]);
            }
        }
    }

    /**
     * Same as {@link #quantizeActivationQ8BlocksBatch}, reading the source row offset dynamically
     * from {@code batchInfo[3]} so prompt prefill feature chunks can be injected directly without
     * copying rows.
     */
    public static void quantizeActivationQ8BlocksBatchDynamicOffset(
            KernelContext ctx,
            FloatArray x,
            IntArray xQuants,
            FloatArray xScales,
            IntArray xSums,
            IntArray batchInfo,
            int n) {
        quantizeActivationQ8BlocksBatch(
                ctx, x, xQuants, xScales, xSums, batchInfo, n, batchInfo.get(3));
    }

    private static float stepDP4A(
            IntArray xQuants,
            FloatArray xScales,
            IntArray xSums,
            int row,
            int qIntsPerRow,
            int blocksPerRow,
            int a0,
            int a1,
            int block0,
            int block1,
            int w0Lo,
            int w1Lo,
            int w0Hi,
            int w1Hi,
            float ds0,
            float ds1,
            float dm0,
            float dm1) {
        int qBase = row * qIntsPerRow;
        int bBase = row * blocksPerRow;
        int dot0 = QuantizationUtils.dp4a_packed(w0Lo, xQuants.get(qBase + a0), 0);
        dot0 = QuantizationUtils.dp4a_packed(w1Lo, xQuants.get(qBase + a0 + 1), dot0);
        int dot1 = QuantizationUtils.dp4a_packed(w0Hi, xQuants.get(qBase + a1), 0);
        dot1 = QuantizationUtils.dp4a_packed(w1Hi, xQuants.get(qBase + a1 + 1), dot1);
        float xs0 = xScales.get(bBase + block0);
        float xs1 = xScales.get(bBase + block1);
        return (ds0 * dot0 - dm0 * xSums.get(bBase + block0)) * xs0
                + (ds1 * dot1 - dm1 * xSums.get(bBase + block1)) * xs1;
    }

    private static float reduceWave32(KernelContext ctx, float v) {
        v += ctx.simdShuffleDown(v, 16);
        v += ctx.simdShuffleDown(v, 8);
        v += ctx.simdShuffleDown(v, 4);
        v += ctx.simdShuffleDown(v, 2);
        v += ctx.simdShuffleDown(v, 1);
        return v;
    }

    private static float silu(float g) {
        return g / (1.0f + TornadoMath.exp(-g));
    }

    /**
     * Multi-token {@code out[r * d + row] = w[row] · x[r]} for {@code r in [0, batchInfo[1])},
     * reading every {@code Q4_K} super-block once across all active rows.
     *
     * <p>Worker: {@code d * 32} global, {@code 32} local; {@code n} a multiple of 256.
     */
    public static void matrixVectorBatchQ4_KDP4A(
            KernelContext ctx,
            IntArray xQuants,
            FloatArray xScales,
            IntArray xSums,
            FloatArray out,
            ByteArray w,
            IntArray batchInfo,
            int n,
            int d) {
        int rowId = ctx.groupIdx;
        int localId = ctx.localIdx;
        int activeRows = batchInfo.get(1);
        if (rowId >= d || activeRows <= 0) {
            return;
        }

        int superBlocksPerRow = n / QK_K;
        int rowByteOffset = rowId * superBlocksPerRow * BLOCK_BYTES;
        int unitsPerRow = n >> 4;
        int qIntsPerRow = n >> 2;
        int blocksPerRow = n >> 5;

        float r0 = 0.0f;
        float r1 = 0.0f;
        float r2 = 0.0f;
        float r3 = 0.0f;
        float r4 = 0.0f;
        float r5 = 0.0f;
        float r6 = 0.0f;
        float r7 = 0.0f;
        float r8 = 0.0f;
        float r9 = 0.0f;
        float r10 = 0.0f;
        float r11 = 0.0f;
        float r12 = 0.0f;
        float r13 = 0.0f;
        float r14 = 0.0f;
        float r15 = 0.0f;

        for (int unit = localId; unit < unitsPerRow; unit += WAVE_LOCAL) {
            int superBlock = unit >> 4;
            int inBlock = unit & 15;
            int pair = inBlock >> 2;
            int quarter = inBlock & 3;
            int base = rowByteOffset + superBlock * BLOCK_BYTES;
            float dAll = w.getHalfFloat(base).getFloat32();
            float dMin = w.getHalfFloat(base + 2).getFloat32();

            int high = pair >> 1;
            int j0 = (pair << 1) & 3;
            int sc = base + SCALES_OFFSET;
            int lo = w.getHalfFloat(sc + j0).getHalfFloatValue();
            int mid = w.getHalfFloat(sc + j0 + 4).getHalfFloatValue();
            int hi = w.getHalfFloat(sc + j0 + 8).getHalfFloatValue();
            int lo0 = lo & 0xFF;
            int mid0 = mid & 0xFF;
            int hi0 = hi & 0xFF;
            int lo1 = (lo >>> 8) & 0xFF;
            int mid1 = (mid >>> 8) & 0xFF;
            int hi1 = (hi >>> 8) & 0xFF;
            int scale0 = (lo0 & 63) + high * (((hi0 & 15) | ((lo0 >> 6) << 4)) - (lo0 & 63));
            int min0 = (mid0 & 63) + high * (((hi0 >> 4) | ((mid0 >> 6) << 4)) - (mid0 & 63));
            int scale1 = (lo1 & 63) + high * (((hi1 & 15) | ((lo1 >> 6) << 4)) - (lo1 & 63));
            int min1 = (mid1 & 63) + high * (((hi1 >> 4) | ((mid1 >> 6) << 4)) - (mid1 & 63));

            int qs = base + QS_OFFSET + pair * 32 + quarter * 8;
            int word0 = w.getInt(qs);
            int word1 = w.getInt(qs + 4);
            int w0Lo = word0 & 0x0F0F0F0F;
            int w1Lo = word1 & 0x0F0F0F0F;
            int w0Hi = (word0 >>> 4) & 0x0F0F0F0F;
            int w1Hi = (word1 >>> 4) & 0x0F0F0F0F;

            int block0 = superBlock * 8 + pair * 2;
            int block1 = block0 + 1;
            int a0 = block0 * 8 + quarter * 2;
            int a1 = block1 * 8 + quarter * 2;

            float first = 1 - Math.min(quarter, 1);
            float ds0 = dAll * scale0;
            float ds1 = dAll * scale1;
            float dm0 = first * dMin * min0;
            float dm1 = first * dMin * min1;

            r0 +=
                    stepDP4A(
                            xQuants,
                            xScales,
                            xSums,
                            0,
                            qIntsPerRow,
                            blocksPerRow,
                            a0,
                            a1,
                            block0,
                            block1,
                            w0Lo,
                            w1Lo,
                            w0Hi,
                            w1Hi,
                            ds0,
                            ds1,
                            dm0,
                            dm1);
            if (activeRows > 1) {
                r1 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                1,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 2) {
                r2 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                2,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 3) {
                r3 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                3,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 4) {
                r4 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                4,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 5) {
                r5 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                5,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 6) {
                r6 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                6,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 7) {
                r7 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                7,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 8) {
                r8 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                8,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 9) {
                r9 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                9,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 10) {
                r10 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                10,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 11) {
                r11 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                11,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 12) {
                r12 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                12,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 13) {
                r13 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                13,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 14) {
                r14 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                14,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 15) {
                r15 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                15,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
        }

        r0 = reduceWave32(ctx, r0);
        if (localId == 0) {
            out.set(rowId, r0);
        }
        if (activeRows > 1) {
            r1 = reduceWave32(ctx, r1);
            if (localId == 0) {
                out.set(d + rowId, r1);
            }
        }
        if (activeRows > 2) {
            r2 = reduceWave32(ctx, r2);
            if (localId == 0) {
                out.set(2 * d + rowId, r2);
            }
        }
        if (activeRows > 3) {
            r3 = reduceWave32(ctx, r3);
            if (localId == 0) {
                out.set(3 * d + rowId, r3);
            }
        }
        if (activeRows > 4) {
            r4 = reduceWave32(ctx, r4);
            if (localId == 0) {
                out.set(4 * d + rowId, r4);
            }
        }
        if (activeRows > 5) {
            r5 = reduceWave32(ctx, r5);
            if (localId == 0) {
                out.set(5 * d + rowId, r5);
            }
        }
        if (activeRows > 6) {
            r6 = reduceWave32(ctx, r6);
            if (localId == 0) {
                out.set(6 * d + rowId, r6);
            }
        }
        if (activeRows > 7) {
            r7 = reduceWave32(ctx, r7);
            if (localId == 0) {
                out.set(7 * d + rowId, r7);
            }
        }
        if (activeRows > 8) {
            r8 = reduceWave32(ctx, r8);
            if (localId == 0) {
                out.set(8 * d + rowId, r8);
            }
        }
        if (activeRows > 9) {
            r9 = reduceWave32(ctx, r9);
            if (localId == 0) {
                out.set(9 * d + rowId, r9);
            }
        }
        if (activeRows > 10) {
            r10 = reduceWave32(ctx, r10);
            if (localId == 0) {
                out.set(10 * d + rowId, r10);
            }
        }
        if (activeRows > 11) {
            r11 = reduceWave32(ctx, r11);
            if (localId == 0) {
                out.set(11 * d + rowId, r11);
            }
        }
        if (activeRows > 12) {
            r12 = reduceWave32(ctx, r12);
            if (localId == 0) {
                out.set(12 * d + rowId, r12);
            }
        }
        if (activeRows > 13) {
            r13 = reduceWave32(ctx, r13);
            if (localId == 0) {
                out.set(13 * d + rowId, r13);
            }
        }
        if (activeRows > 14) {
            r14 = reduceWave32(ctx, r14);
            if (localId == 0) {
                out.set(14 * d + rowId, r14);
            }
        }
        if (activeRows > 15) {
            r15 = reduceWave32(ctx, r15);
            if (localId == 0) {
                out.set(15 * d + rowId, r15);
            }
        }
    }

    /**
     * Multi-token fused up + SwiGLU: {@code hb[r * d + row] = silu(hb[r * d + row]) * (w3[row] ·
     * x[r])} for {@code r in [0, batchInfo[1])}, where {@code hb} already holds {@code w1 · x}.
     * Keeps register pressure at 16 accumulators and avoids an extra {@code hb2} buffer.
     *
     * <p>Worker: {@code d * 32} global, {@code 32} local; {@code n} a multiple of 256.
     */
    public static void matrixVectorBatchSwiGLUQ4_KDP4A(
            KernelContext ctx,
            IntArray xQuants,
            FloatArray xScales,
            IntArray xSums,
            FloatArray hb,
            ByteArray w3,
            IntArray batchInfo,
            int n,
            int d) {
        int rowId = ctx.groupIdx;
        int localId = ctx.localIdx;
        int activeRows = batchInfo.get(1);
        if (rowId >= d || activeRows <= 0) {
            return;
        }

        int superBlocksPerRow = n / QK_K;
        int rowByteOffset = rowId * superBlocksPerRow * BLOCK_BYTES;
        int unitsPerRow = n >> 4;
        int qIntsPerRow = n >> 2;
        int blocksPerRow = n >> 5;

        float r0 = 0.0f;
        float r1 = 0.0f;
        float r2 = 0.0f;
        float r3 = 0.0f;
        float r4 = 0.0f;
        float r5 = 0.0f;
        float r6 = 0.0f;
        float r7 = 0.0f;
        float r8 = 0.0f;
        float r9 = 0.0f;
        float r10 = 0.0f;
        float r11 = 0.0f;
        float r12 = 0.0f;
        float r13 = 0.0f;
        float r14 = 0.0f;
        float r15 = 0.0f;

        for (int unit = localId; unit < unitsPerRow; unit += WAVE_LOCAL) {
            int superBlock = unit >> 4;
            int inBlock = unit & 15;
            int pair = inBlock >> 2;
            int quarter = inBlock & 3;
            int base = rowByteOffset + superBlock * BLOCK_BYTES;
            float dAll = w3.getHalfFloat(base).getFloat32();
            float dMin = w3.getHalfFloat(base + 2).getFloat32();

            int high = pair >> 1;
            int j0 = (pair << 1) & 3;
            int sc = base + SCALES_OFFSET;
            int lo = w3.getHalfFloat(sc + j0).getHalfFloatValue();
            int mid = w3.getHalfFloat(sc + j0 + 4).getHalfFloatValue();
            int hi = w3.getHalfFloat(sc + j0 + 8).getHalfFloatValue();
            int lo0 = lo & 0xFF;
            int mid0 = mid & 0xFF;
            int hi0 = hi & 0xFF;
            int lo1 = (lo >>> 8) & 0xFF;
            int mid1 = (mid >>> 8) & 0xFF;
            int hi1 = (hi >>> 8) & 0xFF;
            int scale0 = (lo0 & 63) + high * (((hi0 & 15) | ((lo0 >> 6) << 4)) - (lo0 & 63));
            int min0 = (mid0 & 63) + high * (((hi0 >> 4) | ((mid0 >> 6) << 4)) - (mid0 & 63));
            int scale1 = (lo1 & 63) + high * (((hi1 & 15) | ((lo1 >> 6) << 4)) - (lo1 & 63));
            int min1 = (mid1 & 63) + high * (((hi1 >> 4) | ((mid1 >> 6) << 4)) - (mid1 & 63));

            int qs = base + QS_OFFSET + pair * 32 + quarter * 8;
            int word0 = w3.getInt(qs);
            int word1 = w3.getInt(qs + 4);
            int w0Lo = word0 & 0x0F0F0F0F;
            int w1Lo = word1 & 0x0F0F0F0F;
            int w0Hi = (word0 >>> 4) & 0x0F0F0F0F;
            int w1Hi = (word1 >>> 4) & 0x0F0F0F0F;

            int block0 = superBlock * 8 + pair * 2;
            int block1 = block0 + 1;
            int a0 = block0 * 8 + quarter * 2;
            int a1 = block1 * 8 + quarter * 2;

            float first = 1 - Math.min(quarter, 1);
            float ds0 = dAll * scale0;
            float ds1 = dAll * scale1;
            float dm0 = first * dMin * min0;
            float dm1 = first * dMin * min1;

            r0 +=
                    stepDP4A(
                            xQuants,
                            xScales,
                            xSums,
                            0,
                            qIntsPerRow,
                            blocksPerRow,
                            a0,
                            a1,
                            block0,
                            block1,
                            w0Lo,
                            w1Lo,
                            w0Hi,
                            w1Hi,
                            ds0,
                            ds1,
                            dm0,
                            dm1);
            if (activeRows > 1) {
                r1 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                1,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 2) {
                r2 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                2,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 3) {
                r3 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                3,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 4) {
                r4 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                4,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 5) {
                r5 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                5,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 6) {
                r6 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                6,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 7) {
                r7 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                7,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 8) {
                r8 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                8,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 9) {
                r9 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                9,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 10) {
                r10 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                10,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 11) {
                r11 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                11,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 12) {
                r12 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                12,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 13) {
                r13 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                13,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 14) {
                r14 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                14,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
            if (activeRows > 15) {
                r15 +=
                        stepDP4A(
                                xQuants,
                                xScales,
                                xSums,
                                15,
                                qIntsPerRow,
                                blocksPerRow,
                                a0,
                                a1,
                                block0,
                                block1,
                                w0Lo,
                                w1Lo,
                                w0Hi,
                                w1Hi,
                                ds0,
                                ds1,
                                dm0,
                                dm1);
            }
        }

        r0 = reduceWave32(ctx, r0);
        if (localId == 0) {
            hb.set(rowId, silu(hb.get(rowId)) * r0);
        }
        if (activeRows > 1) {
            r1 = reduceWave32(ctx, r1);
            if (localId == 0) {
                int idx = d + rowId;
                hb.set(idx, silu(hb.get(idx)) * r1);
            }
        }
        if (activeRows > 2) {
            r2 = reduceWave32(ctx, r2);
            if (localId == 0) {
                int idx = 2 * d + rowId;
                hb.set(idx, silu(hb.get(idx)) * r2);
            }
        }
        if (activeRows > 3) {
            r3 = reduceWave32(ctx, r3);
            if (localId == 0) {
                int idx = 3 * d + rowId;
                hb.set(idx, silu(hb.get(idx)) * r3);
            }
        }
        if (activeRows > 4) {
            r4 = reduceWave32(ctx, r4);
            if (localId == 0) {
                int idx = 4 * d + rowId;
                hb.set(idx, silu(hb.get(idx)) * r4);
            }
        }
        if (activeRows > 5) {
            r5 = reduceWave32(ctx, r5);
            if (localId == 0) {
                int idx = 5 * d + rowId;
                hb.set(idx, silu(hb.get(idx)) * r5);
            }
        }
        if (activeRows > 6) {
            r6 = reduceWave32(ctx, r6);
            if (localId == 0) {
                int idx = 6 * d + rowId;
                hb.set(idx, silu(hb.get(idx)) * r6);
            }
        }
        if (activeRows > 7) {
            r7 = reduceWave32(ctx, r7);
            if (localId == 0) {
                int idx = 7 * d + rowId;
                hb.set(idx, silu(hb.get(idx)) * r7);
            }
        }
        if (activeRows > 8) {
            r8 = reduceWave32(ctx, r8);
            if (localId == 0) {
                int idx = 8 * d + rowId;
                hb.set(idx, silu(hb.get(idx)) * r8);
            }
        }
        if (activeRows > 9) {
            r9 = reduceWave32(ctx, r9);
            if (localId == 0) {
                int idx = 9 * d + rowId;
                hb.set(idx, silu(hb.get(idx)) * r9);
            }
        }
        if (activeRows > 10) {
            r10 = reduceWave32(ctx, r10);
            if (localId == 0) {
                int idx = 10 * d + rowId;
                hb.set(idx, silu(hb.get(idx)) * r10);
            }
        }
        if (activeRows > 11) {
            r11 = reduceWave32(ctx, r11);
            if (localId == 0) {
                int idx = 11 * d + rowId;
                hb.set(idx, silu(hb.get(idx)) * r11);
            }
        }
        if (activeRows > 12) {
            r12 = reduceWave32(ctx, r12);
            if (localId == 0) {
                int idx = 12 * d + rowId;
                hb.set(idx, silu(hb.get(idx)) * r12);
            }
        }
        if (activeRows > 13) {
            r13 = reduceWave32(ctx, r13);
            if (localId == 0) {
                int idx = 13 * d + rowId;
                hb.set(idx, silu(hb.get(idx)) * r13);
            }
        }
        if (activeRows > 14) {
            r14 = reduceWave32(ctx, r14);
            if (localId == 0) {
                int idx = 14 * d + rowId;
                hb.set(idx, silu(hb.get(idx)) * r14);
            }
        }
        if (activeRows > 15) {
            r15 = reduceWave32(ctx, r15);
            if (localId == 0) {
                int idx = 15 * d + rowId;
                hb.set(idx, silu(hb.get(idx)) * r15);
            }
        }
    }

    /**
     * Multi-token {@code out[r * d + row] = w[row] · x[(xRowOffset + r) * n ..]} for FP16 weights
     * (used for {@code attn_conv_proj}, {@code ffn_conv_proj}, and {@code selector_hidden}).
     *
     * <p>Reads each {@code Half2} weight pair once across all {@code activeRows = batchInfo[1]}
     * tokens (or {@code batchInfo[1] - xRowOffset} when {@code xRowOffset > 0}). Worker: {@code d *
     * 32} global, {@code 32} local; {@code n} even.
     */
    public static void matrixVectorBatchFP16(
            KernelContext ctx,
            FloatArray x,
            FloatArray out,
            HalfFloatArray w,
            IntArray batchInfo,
            int n,
            int d,
            int xRowOffset) {
        int rowId = ctx.groupIdx;
        int localId = ctx.localIdx;
        int activeRows = batchInfo.get(1);
        if (rowId >= d || activeRows <= 0) {
            return;
        }

        int wBase = rowId * n;
        int xBase = xRowOffset * n;

        float r0 = 0.0f;
        float r1 = 0.0f;
        float r2 = 0.0f;
        float r3 = 0.0f;
        float r4 = 0.0f;
        float r5 = 0.0f;
        float r6 = 0.0f;
        float r7 = 0.0f;
        float r8 = 0.0f;
        float r9 = 0.0f;
        float r10 = 0.0f;
        float r11 = 0.0f;
        float r12 = 0.0f;
        float r13 = 0.0f;
        float r14 = 0.0f;
        float r15 = 0.0f;

        for (int j = localId * 2; j < n; j += WAVE_LOCAL * 2) {
            Half2 wp = w.getHalf2(wBase + j);
            float w0 = Half2.lowFloat(wp);
            float w1 = Half2.highFloat(wp);
            int xi = xBase + j;

            r0 += w0 * x.get(xi) + w1 * x.get(xi + 1);
            if (activeRows > 1) {
                r1 += w0 * x.get(xi + n) + w1 * x.get(xi + n + 1);
            }
            if (activeRows > 2) {
                r2 += w0 * x.get(xi + 2 * n) + w1 * x.get(xi + 2 * n + 1);
            }
            if (activeRows > 3) {
                r3 += w0 * x.get(xi + 3 * n) + w1 * x.get(xi + 3 * n + 1);
            }
            if (activeRows > 4) {
                r4 += w0 * x.get(xi + 4 * n) + w1 * x.get(xi + 4 * n + 1);
            }
            if (activeRows > 5) {
                r5 += w0 * x.get(xi + 5 * n) + w1 * x.get(xi + 5 * n + 1);
            }
            if (activeRows > 6) {
                r6 += w0 * x.get(xi + 6 * n) + w1 * x.get(xi + 6 * n + 1);
            }
            if (activeRows > 7) {
                r7 += w0 * x.get(xi + 7 * n) + w1 * x.get(xi + 7 * n + 1);
            }
            if (activeRows > 8) {
                r8 += w0 * x.get(xi + 8 * n) + w1 * x.get(xi + 8 * n + 1);
            }
            if (activeRows > 9) {
                r9 += w0 * x.get(xi + 9 * n) + w1 * x.get(xi + 9 * n + 1);
            }
            if (activeRows > 10) {
                r10 += w0 * x.get(xi + 10 * n) + w1 * x.get(xi + 10 * n + 1);
            }
            if (activeRows > 11) {
                r11 += w0 * x.get(xi + 11 * n) + w1 * x.get(xi + 11 * n + 1);
            }
            if (activeRows > 12) {
                r12 += w0 * x.get(xi + 12 * n) + w1 * x.get(xi + 12 * n + 1);
            }
            if (activeRows > 13) {
                r13 += w0 * x.get(xi + 13 * n) + w1 * x.get(xi + 13 * n + 1);
            }
            if (activeRows > 14) {
                r14 += w0 * x.get(xi + 14 * n) + w1 * x.get(xi + 14 * n + 1);
            }
            if (activeRows > 15) {
                r15 += w0 * x.get(xi + 15 * n) + w1 * x.get(xi + 15 * n + 1);
            }
        }

        r0 = reduceWave32(ctx, r0);
        if (localId == 0) {
            out.set(rowId, r0);
        }
        if (activeRows > 1) {
            r1 = reduceWave32(ctx, r1);
            if (localId == 0) {
                out.set(d + rowId, r1);
            }
        }
        if (activeRows > 2) {
            r2 = reduceWave32(ctx, r2);
            if (localId == 0) {
                out.set(2 * d + rowId, r2);
            }
        }
        if (activeRows > 3) {
            r3 = reduceWave32(ctx, r3);
            if (localId == 0) {
                out.set(3 * d + rowId, r3);
            }
        }
        if (activeRows > 4) {
            r4 = reduceWave32(ctx, r4);
            if (localId == 0) {
                out.set(4 * d + rowId, r4);
            }
        }
        if (activeRows > 5) {
            r5 = reduceWave32(ctx, r5);
            if (localId == 0) {
                out.set(5 * d + rowId, r5);
            }
        }
        if (activeRows > 6) {
            r6 = reduceWave32(ctx, r6);
            if (localId == 0) {
                out.set(6 * d + rowId, r6);
            }
        }
        if (activeRows > 7) {
            r7 = reduceWave32(ctx, r7);
            if (localId == 0) {
                out.set(7 * d + rowId, r7);
            }
        }
        if (activeRows > 8) {
            r8 = reduceWave32(ctx, r8);
            if (localId == 0) {
                out.set(8 * d + rowId, r8);
            }
        }
        if (activeRows > 9) {
            r9 = reduceWave32(ctx, r9);
            if (localId == 0) {
                out.set(9 * d + rowId, r9);
            }
        }
        if (activeRows > 10) {
            r10 = reduceWave32(ctx, r10);
            if (localId == 0) {
                out.set(10 * d + rowId, r10);
            }
        }
        if (activeRows > 11) {
            r11 = reduceWave32(ctx, r11);
            if (localId == 0) {
                out.set(11 * d + rowId, r11);
            }
        }
        if (activeRows > 12) {
            r12 = reduceWave32(ctx, r12);
            if (localId == 0) {
                out.set(12 * d + rowId, r12);
            }
        }
        if (activeRows > 13) {
            r13 = reduceWave32(ctx, r13);
            if (localId == 0) {
                out.set(13 * d + rowId, r13);
            }
        }
        if (activeRows > 14) {
            r14 = reduceWave32(ctx, r14);
            if (localId == 0) {
                out.set(14 * d + rowId, r14);
            }
        }
        if (activeRows > 15) {
            r15 = reduceWave32(ctx, r15);
            if (localId == 0) {
                out.set(15 * d + rowId, r15);
            }
        }
    }
}

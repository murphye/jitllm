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

import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentA;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentAcc;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentB;
import uk.ac.manchester.tornado.api.types.vectors.Half4;

// @formatter:off
/**
 * Grouped expert GEMMs for a batched mixture-of-experts prefill on matrix fragments ({@link
 * KernelContext#fragmentMultiplyAccumulate}), the device's own matrix instructions in their own
 * register layout, where {@link GroupedExpertMmaKernels} rebuilds the PTX {@code m16n8k16} layout
 * around them. One work-group per expert tile of {@code Qwen35MoeBatchKernels.groupByExpert} (at
 * most 64 rows) and 128 outputs: eight 32-lane fragment groups, each 32 rows by 32 outputs, two by
 * two accumulators, in 32-deep steps over two local-memory stages, as {@link FragmentGemmKernels}
 * steps. Each step is one Q8_0 block per weight row: its codes enter the multiplies as halves,
 * which hold them exactly, and each block's sums are scaled in FP32 by the row's scale.
 */
// @formatter:on
public final class FragmentExpertKernels {

    /** Rows of an expert tile, outputs of a work-group, the depth of a step, local row halves. */
    private static final int TILE_ROWS = 64;

    private static final int TILE_COLS = 128;
    private static final int STEP = 32;
    private static final int ROW_HALVES = STEP + 8;

    /** Halves of one stage of A (64 rows) and of B (128 rows). */
    private static final int A_STAGE = TILE_ROWS * ROW_HALVES;

    private static final int B_STAGE = TILE_COLS * ROW_HALVES;

    /** The fragment edge. */
    private static final int F = 16;

    /** Lanes of a work-group: eight fragment groups of 32. */
    public static final int LOCAL = 256;

    private FragmentExpertKernels() {}

    /** Whether {@link #groupedQ8} takes {@code n} inputs to {@code d} outputs. */
    public static boolean fits(int n, int d) {
        return n % STEP == 0 && d % TILE_COLS == 0;
    }

    /** Whether this class has a matrix-fragment grouped expert GEMM for {@code type}. */
    public static boolean supports(DataType type) {
        return switch (type) {
            case Q8_0, Q4_0, Q4_1, IQ4_XS, Q4_K, Q5_K, Q6_K -> true;
            default -> false;
        };
    }

    /** Whether the grouped expert kernel for {@code type} accepts depth {@code n}. */
    public static boolean fits(DataType type, int n) {
        return switch (type) {
            case Q8_0, Q4_0, Q4_1 -> n % STEP == 0;
            case IQ4_XS, Q4_K, Q5_K, Q6_K -> n % 256 == 0;
            default -> false;
        };
    }

    /**
     * Work-groups of {@link #groupedQ8} and {@link #groupedMXFP4} over {@code maxTiles} tiles and
     * {@code d} outputs.
     */
    public static int workgroups(int maxTiles, int d) {
        return maxTiles * ((d + TILE_COLS - 1) / TILE_COLS);
    }

    private static void put4(HalfFloat[] tile, int dst, Half4 h) {
        tile[dst] = h.getX();
        tile[dst + 1] = h.getY();
        tile[dst + 2] = h.getZ();
        tile[dst + 3] = h.getW();
    }

    // @formatter:off
    /**
     * The grouped expert GEMM over stacked Q8_0 experts {@code w} ({@code [experts][d][n]}): for
     * tile {@code t} of {@code tiles} ({@code count, (expert, first, rows)...}), output row {@code
     * first + i} ({@code i < rows}) is {@code w[expert] . input16[src]}, {@code src =
     * sortedToken[first + i]} when {@code gather} is 1, {@code first + i} otherwise. Rows of a tile
     * past {@code rows} repeat its last row and are not stored. With {@code accumulate} 1 the
     * products are added to the output rows, else they replace them. Requires {@code n % 32 == 0};
     * a last work-group past {@code d} reads the last weight row again and stores nothing past it.
     * Worker: {@link #workgroups} work-groups of {@link #LOCAL} lanes.
     */
    // @formatter:on
    public static void groupedQ8(
            KernelContext ctx,
            HalfFloatArray input16,
            FloatArray outputBatch,
            ByteArray w,
            IntArray tiles,
            IntArray sortedToken,
            int gather,
            int n,
            int d,
            int accumulate) {
        int colBlocks = (d + TILE_COLS - 1) / TILE_COLS;
        int tile = ctx.groupIdx / colBlocks;
        if (tile < tiles.get(0)) {
            int tid = ctx.localIdx;
            int blockCol = (ctx.groupIdx - tile * colBlocks) * TILE_COLS;
            int expert = tiles.get(1 + 3 * tile);
            int first = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * A_STAGE);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * B_STAGE);
            float[] colScale = ctx.allocateFloatLocalArray(2 * TILE_COLS);
            int r0 = tid >> 2;
            int r1 = r0 + 64;
            int chunk = (tid & 3) << 3;
            int local = TornadoMath.min(r0, rows - 1);
            int src = gather != 0 ? sortedToken.get(first + local) : first + local;
            int gA = src * n + chunk;
            int blocksPerRow = n >> 5;
            int wRow = expert * d;
            int blk0 = (wRow + TornadoMath.min(blockCol + r0, d - 1)) * blocksPerRow;
            int blk1 = (wRow + TornadoMath.min(blockCol + r1, d - 1)) * blocksPerRow;
            int s0 = r0 * ROW_HALVES + chunk;
            int s1 = r1 * ROW_HALVES + chunk;
            float sc0 = 0.0f;
            float sc1 = 0.0f;
            int q00 = 0;
            int q01 = 0;
            int q02 = 0;
            int q03 = 0;
            int q04 = 0;
            int q05 = 0;
            int q06 = 0;
            int q07 = 0;
            int q10 = 0;
            int q11 = 0;
            int q12 = 0;
            int q13 = 0;
            int q14 = 0;
            int q15 = 0;
            int q16 = 0;
            int q17 = 0;
            // The first step into stage 0.
            put4(aTile, s0, input16.getHalf4(gA));
            put4(aTile, s0 + 4, input16.getHalf4(gA + 4));
            int o0 = blk0 * 34;
            int o1 = blk1 * 34;
            sc0 = w.getHalfFloat(o0).getFloat32();
            q00 = w.get(o0 + 2 + chunk + 0);
            q01 = w.get(o0 + 2 + chunk + 1);
            q02 = w.get(o0 + 2 + chunk + 2);
            q03 = w.get(o0 + 2 + chunk + 3);
            q04 = w.get(o0 + 2 + chunk + 4);
            q05 = w.get(o0 + 2 + chunk + 5);
            q06 = w.get(o0 + 2 + chunk + 6);
            q07 = w.get(o0 + 2 + chunk + 7);
            sc1 = w.getHalfFloat(o1).getFloat32();
            q10 = w.get(o1 + 2 + chunk + 0);
            q11 = w.get(o1 + 2 + chunk + 1);
            q12 = w.get(o1 + 2 + chunk + 2);
            q13 = w.get(o1 + 2 + chunk + 3);
            q14 = w.get(o1 + 2 + chunk + 4);
            q15 = w.get(o1 + 2 + chunk + 5);
            q16 = w.get(o1 + 2 + chunk + 6);
            q17 = w.get(o1 + 2 + chunk + 7);
            bTile[s0 + 0] = new HalfFloat((float) q00);
            bTile[s0 + 1] = new HalfFloat((float) q01);
            bTile[s0 + 2] = new HalfFloat((float) q02);
            bTile[s0 + 3] = new HalfFloat((float) q03);
            bTile[s0 + 4] = new HalfFloat((float) q04);
            bTile[s0 + 5] = new HalfFloat((float) q05);
            bTile[s0 + 6] = new HalfFloat((float) q06);
            bTile[s0 + 7] = new HalfFloat((float) q07);
            bTile[s1 + 0] = new HalfFloat((float) q10);
            bTile[s1 + 1] = new HalfFloat((float) q11);
            bTile[s1 + 2] = new HalfFloat((float) q12);
            bTile[s1 + 3] = new HalfFloat((float) q13);
            bTile[s1 + 4] = new HalfFloat((float) q14);
            bTile[s1 + 5] = new HalfFloat((float) q15);
            bTile[s1 + 6] = new HalfFloat((float) q16);
            bTile[s1 + 7] = new HalfFloat((float) q17);
            if ((tid & 3) == 0) {
                colScale[r0] = sc0;
                colScale[r1] = sc1;
            }
            ctx.localBarrier();

            int g = ctx.fragmentGroupId();
            int gr = (g >> 2) * 32;
            int gc = (g & 3) * 32;
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            int steps = n / STEP;
            for (int step = 0; step < steps; step++) {
                int stage = step & 1;
                // The next step's operands, in registers while this step multiplies. The last step
                // loads its own again and stores them into a stage nothing reads afterwards.
                int nextStep = TornadoMath.min(step + 1, steps - 1);
                int kOff = nextStep * STEP;
                Half4 pa0 = input16.getHalf4(gA + kOff);
                Half4 pa1 = input16.getHalf4(gA + kOff + 4);
                o0 = (blk0 + nextStep) * 34;
                o1 = (blk1 + nextStep) * 34;
                sc0 = w.getHalfFloat(o0).getFloat32();
                q00 = w.get(o0 + 2 + chunk + 0);
                q01 = w.get(o0 + 2 + chunk + 1);
                q02 = w.get(o0 + 2 + chunk + 2);
                q03 = w.get(o0 + 2 + chunk + 3);
                q04 = w.get(o0 + 2 + chunk + 4);
                q05 = w.get(o0 + 2 + chunk + 5);
                q06 = w.get(o0 + 2 + chunk + 6);
                q07 = w.get(o0 + 2 + chunk + 7);
                sc1 = w.getHalfFloat(o1).getFloat32();
                q10 = w.get(o1 + 2 + chunk + 0);
                q11 = w.get(o1 + 2 + chunk + 1);
                q12 = w.get(o1 + 2 + chunk + 2);
                q13 = w.get(o1 + 2 + chunk + 3);
                q14 = w.get(o1 + 2 + chunk + 4);
                q15 = w.get(o1 + 2 + chunk + 5);
                q16 = w.get(o1 + 2 + chunk + 6);
                q17 = w.get(o1 + 2 + chunk + 7);
                ctx.schedulingBarrier();
                int aBase = stage * TILE_ROWS;
                int bBase = stage * TILE_COLS;
                MatrixFragmentAcc s00 = ctx.fragmentZero();
                MatrixFragmentAcc s01 = ctx.fragmentZero();
                MatrixFragmentAcc s10 = ctx.fragmentZero();
                MatrixFragmentAcc s11 = ctx.fragmentZero();
                for (int kk = 0; kk < STEP; kk += F) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(aTile, aBase + gr, kk, ROW_HALVES);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(aTile, aBase + gr + F, kk, ROW_HALVES);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(bTile, bBase + gc, kk, ROW_HALVES);
                    MatrixFragmentB b1 =
                            ctx.fragmentLoadBKMajor(bTile, bBase + gc + F, kk, ROW_HALVES);
                    s00 = ctx.fragmentMultiplyAccumulate(a0, b0, s00);
                    s01 = ctx.fragmentMultiplyAccumulate(a0, b1, s01);
                    s10 = ctx.fragmentMultiplyAccumulate(a1, b0, s10);
                    s11 = ctx.fragmentMultiplyAccumulate(a1, b1, s11);
                }
                // The block's sums, scaled in FP32 by each column's scale.
                int sBase = stage * TILE_COLS + gc;
                for (int e = 0; e < ctx.fragmentElements(); e++) {
                    float scl0 = colScale[sBase + ctx.fragmentColOf(e)];
                    float scl1 = colScale[sBase + F + ctx.fragmentColOf(e)];
                    c00 =
                            ctx.fragmentSet(
                                    c00,
                                    e,
                                    ctx.fragmentGet(c00, e) + scl0 * ctx.fragmentGet(s00, e));
                    c01 =
                            ctx.fragmentSet(
                                    c01,
                                    e,
                                    ctx.fragmentGet(c01, e) + scl1 * ctx.fragmentGet(s01, e));
                    c10 =
                            ctx.fragmentSet(
                                    c10,
                                    e,
                                    ctx.fragmentGet(c10, e) + scl0 * ctx.fragmentGet(s10, e));
                    c11 =
                            ctx.fragmentSet(
                                    c11,
                                    e,
                                    ctx.fragmentGet(c11, e) + scl1 * ctx.fragmentGet(s11, e));
                }
                // The other stage was last read in the previous step, before its closing barrier.
                int nextA = (1 - stage) * A_STAGE;
                int nextB = (1 - stage) * B_STAGE;
                put4(aTile, nextA + s0, pa0);
                put4(aTile, nextA + s0 + 4, pa1);
                bTile[nextB + s0 + 0] = new HalfFloat((float) q00);
                bTile[nextB + s0 + 1] = new HalfFloat((float) q01);
                bTile[nextB + s0 + 2] = new HalfFloat((float) q02);
                bTile[nextB + s0 + 3] = new HalfFloat((float) q03);
                bTile[nextB + s0 + 4] = new HalfFloat((float) q04);
                bTile[nextB + s0 + 5] = new HalfFloat((float) q05);
                bTile[nextB + s0 + 6] = new HalfFloat((float) q06);
                bTile[nextB + s0 + 7] = new HalfFloat((float) q07);
                bTile[nextB + s1 + 0] = new HalfFloat((float) q10);
                bTile[nextB + s1 + 1] = new HalfFloat((float) q11);
                bTile[nextB + s1 + 2] = new HalfFloat((float) q12);
                bTile[nextB + s1 + 3] = new HalfFloat((float) q13);
                bTile[nextB + s1 + 4] = new HalfFloat((float) q14);
                bTile[nextB + s1 + 5] = new HalfFloat((float) q15);
                bTile[nextB + s1 + 6] = new HalfFloat((float) q16);
                bTile[nextB + s1 + 7] = new HalfFloat((float) q17);
                if ((tid & 3) == 0) {
                    colScale[(1 - stage) * TILE_COLS + r0] = sc0;
                    colScale[(1 - stage) * TILE_COLS + r1] = sc1;
                }
                ctx.localBarrier();
            }
            // Only the tile's own rows: the rows past it belong to the next tile.
            int col = blockCol + gc;
            for (int e = 0; e < ctx.fragmentElements(); e++) {
                int r = gr + ctx.fragmentRowOf(e);
                int c = col + ctx.fragmentColOf(e);
                if (r < rows && c < d) {
                    int i0 = (first + r) * d + c;
                    float p0 = accumulate != 0 ? outputBatch.get(i0) : 0.0f;
                    outputBatch.set(i0, p0 + ctx.fragmentGet(c00, e));
                }
                if (r < rows && c + F < d) {
                    int i0 = (first + r) * d + c + F;
                    float p1 = accumulate != 0 ? outputBatch.get(i0) : 0.0f;
                    outputBatch.set(i0, p1 + ctx.fragmentGet(c01, e));
                }
                if (r + F < rows && c < d) {
                    int i1 = (first + r + F) * d + c;
                    float p2 = accumulate != 0 ? outputBatch.get(i1) : 0.0f;
                    outputBatch.set(i1, p2 + ctx.fragmentGet(c10, e));
                }
                if (r + F < rows && c + F < d) {
                    int i1 = (first + r + F) * d + c + F;
                    float p3 = accumulate != 0 ? outputBatch.get(i1) : 0.0f;
                    outputBatch.set(i1, p3 + ctx.fragmentGet(c11, e));
                }
            }
        }
    }

    /** Byte {@code b} of {@code w} (read as ints). */
    private static int byteAt(IntArray w, int b) {
        return (w.get(b >> 2) >>> ((b & 3) << 3)) & 0xFF;
    }

    /**
     * Four MXFP4 codes into {@code tile} from {@code dst}: the nibbles at bit {@code shift} of the
     * bytes of {@code word}, through {@code lut}, twice their E2M1 values as halves.
     */
    private static void putFp4(HalfFloat[] tile, int dst, HalfFloat[] lut, int word, int shift) {
        tile[dst] = lut[(word >>> shift) & 15];
        tile[dst + 1] = lut[(word >>> (8 + shift)) & 15];
        tile[dst + 2] = lut[(word >>> (16 + shift)) & 15];
        tile[dst + 3] = lut[(word >>> (24 + shift)) & 15];
    }

    // @formatter:off
    /**
     * {@link #groupedQ8} over stacked MXFP4 experts {@code w} ({@code [experts][d][n]} in 17-byte
     * blocks of 32: the E8M0 exponent, then sixteen bytes whose low nibbles are the block's first
     * sixteen codes and high nibbles the rest, read as ints), with each output's bias {@code
     * bias[expert][c]} added. A step is one block per weight row: its codes enter the multiplies as
     * twice their E2M1 values, exactly, and each block's sums are scaled in FP32 by half its scale.
     * With {@code swiglu} 1 an output is gpt-oss's clamped SwiGLU of {@code gate} at the same index
     * and the biased product, else the biased product. Requires {@code n % 32 == 0}. Worker: {@link
     * #workgroups} work-groups of {@link #LOCAL} lanes.
     */
    // @formatter:on
    public static void groupedMXFP4(
            KernelContext ctx,
            HalfFloatArray input16,
            FloatArray outputBatch,
            IntArray w,
            FloatArray bias,
            IntArray tiles,
            IntArray sortedToken,
            int gather,
            int n,
            int d,
            FloatArray gate,
            int swiglu) {
        int colBlocks = (d + TILE_COLS - 1) / TILE_COLS;
        int tile = ctx.groupIdx / colBlocks;
        if (tile < tiles.get(0)) {
            int tid = ctx.localIdx;
            int blockCol = (ctx.groupIdx - tile * colBlocks) * TILE_COLS;
            int expert = tiles.get(1 + 3 * tile);
            int first = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * A_STAGE);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * B_STAGE);
            float[] colScale = ctx.allocateFloatLocalArray(2 * TILE_COLS);
            // Twice the E2M1 value of each nibble, which halves hold exactly.
            HalfFloat[] lut = ctx.allocateHalfFloatLocalArray(16);
            if (tid < 16) {
                lut[tid] = new HalfFloat(GptOssKernels.fp4(tid));
            }
            ctx.localBarrier();
            int r0 = tid >> 2;
            int r1 = r0 + 64;
            int chunk = (tid & 3) << 3;
            int local = TornadoMath.min(r0, rows - 1);
            int src = gather != 0 ? sortedToken.get(first + local) : first + local;
            int gA = src * n + chunk;
            int blocksPerRow = n >> 5;
            int wRow = expert * d;
            int blk0 = (wRow + TornadoMath.min(blockCol + r0, d - 1)) * blocksPerRow;
            int blk1 = (wRow + TornadoMath.min(blockCol + r1, d - 1)) * blocksPerRow;
            // A lane's eight codes: bytes (chunk & 15) .. + 7 of the block, low nibbles for the
            // block's first sixteen, high ones for the rest.
            int codeByte = 1 + (chunk & 15);
            int shift = chunk < 16 ? 0 : 4;
            int last = w.getSize() - 1;
            int s0 = r0 * ROW_HALVES + chunk;
            int s1 = r1 * ROW_HALVES + chunk;
            // The first step into stage 0.
            put4(aTile, s0, input16.getHalf4(gA));
            put4(aTile, s0 + 4, input16.getHalf4(gA + 4));
            int o0 = blk0 * 17;
            int o1 = blk1 * 17;
            int i0 = (o0 + codeByte) >> 2;
            int i1 = (o1 + codeByte) >> 2;
            int f0 = ((o0 + codeByte) & 3) << 3;
            int f1 = ((o1 + codeByte) & 3) << 3;
            int u0 = w.get(i0);
            int u1 = w.get(i0 + 1);
            int u2 = w.get(TornadoMath.min(i0 + 2, last));
            int v0 = w.get(i1);
            int v1 = w.get(i1 + 1);
            int v2 = w.get(TornadoMath.min(i1 + 2, last));
            int x0 = GptOssKernels.funnel(u0, u1, f0);
            int x1 = GptOssKernels.funnel(u1, u2, f0);
            int y0 = GptOssKernels.funnel(v0, v1, f1);
            int y1 = GptOssKernels.funnel(v1, v2, f1);
            float sc0 = GptOssKernels.e8m0Half(byteAt(w, o0));
            float sc1 = GptOssKernels.e8m0Half(byteAt(w, o1));
            putFp4(bTile, s0, lut, x0, shift);
            putFp4(bTile, s0 + 4, lut, x1, shift);
            putFp4(bTile, s1, lut, y0, shift);
            putFp4(bTile, s1 + 4, lut, y1, shift);
            if ((tid & 3) == 0) {
                colScale[r0] = sc0;
                colScale[r1] = sc1;
            }
            ctx.localBarrier();

            int g = ctx.fragmentGroupId();
            int gr = (g >> 2) * 32;
            int gc = (g & 3) * 32;
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            int steps = n / STEP;
            for (int step = 0; step < steps; step++) {
                int stage = step & 1;
                int nextStep = TornadoMath.min(step + 1, steps - 1);
                int kOff = nextStep * STEP;
                Half4 pa0 = input16.getHalf4(gA + kOff);
                Half4 pa1 = input16.getHalf4(gA + kOff + 4);
                o0 = (blk0 + nextStep) * 17;
                o1 = (blk1 + nextStep) * 17;
                i0 = (o0 + codeByte) >> 2;
                i1 = (o1 + codeByte) >> 2;
                f0 = ((o0 + codeByte) & 3) << 3;
                f1 = ((o1 + codeByte) & 3) << 3;
                u0 = w.get(i0);
                u1 = w.get(i0 + 1);
                u2 = w.get(TornadoMath.min(i0 + 2, last));
                v0 = w.get(i1);
                v1 = w.get(i1 + 1);
                v2 = w.get(TornadoMath.min(i1 + 2, last));
                x0 = GptOssKernels.funnel(u0, u1, f0);
                x1 = GptOssKernels.funnel(u1, u2, f0);
                y0 = GptOssKernels.funnel(v0, v1, f1);
                y1 = GptOssKernels.funnel(v1, v2, f1);
                sc0 = GptOssKernels.e8m0Half(byteAt(w, o0));
                sc1 = GptOssKernels.e8m0Half(byteAt(w, o1));
                ctx.schedulingBarrier();
                int aBase = stage * TILE_ROWS;
                int bBase = stage * TILE_COLS;
                MatrixFragmentAcc s00 = ctx.fragmentZero();
                MatrixFragmentAcc s01 = ctx.fragmentZero();
                MatrixFragmentAcc s10 = ctx.fragmentZero();
                MatrixFragmentAcc s11 = ctx.fragmentZero();
                for (int kk = 0; kk < STEP; kk += F) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(aTile, aBase + gr, kk, ROW_HALVES);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(aTile, aBase + gr + F, kk, ROW_HALVES);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(bTile, bBase + gc, kk, ROW_HALVES);
                    MatrixFragmentB b1 =
                            ctx.fragmentLoadBKMajor(bTile, bBase + gc + F, kk, ROW_HALVES);
                    s00 = ctx.fragmentMultiplyAccumulate(a0, b0, s00);
                    s01 = ctx.fragmentMultiplyAccumulate(a0, b1, s01);
                    s10 = ctx.fragmentMultiplyAccumulate(a1, b0, s10);
                    s11 = ctx.fragmentMultiplyAccumulate(a1, b1, s11);
                }
                int sBase = stage * TILE_COLS + gc;
                for (int e = 0; e < ctx.fragmentElements(); e++) {
                    float scl0 = colScale[sBase + ctx.fragmentColOf(e)];
                    float scl1 = colScale[sBase + F + ctx.fragmentColOf(e)];
                    c00 =
                            ctx.fragmentSet(
                                    c00,
                                    e,
                                    ctx.fragmentGet(c00, e) + scl0 * ctx.fragmentGet(s00, e));
                    c01 =
                            ctx.fragmentSet(
                                    c01,
                                    e,
                                    ctx.fragmentGet(c01, e) + scl1 * ctx.fragmentGet(s01, e));
                    c10 =
                            ctx.fragmentSet(
                                    c10,
                                    e,
                                    ctx.fragmentGet(c10, e) + scl0 * ctx.fragmentGet(s10, e));
                    c11 =
                            ctx.fragmentSet(
                                    c11,
                                    e,
                                    ctx.fragmentGet(c11, e) + scl1 * ctx.fragmentGet(s11, e));
                }
                int nextA = (1 - stage) * A_STAGE;
                int nextB = (1 - stage) * B_STAGE;
                put4(aTile, nextA + s0, pa0);
                put4(aTile, nextA + s0 + 4, pa1);
                putFp4(bTile, nextB + s0, lut, x0, shift);
                putFp4(bTile, nextB + s0 + 4, lut, x1, shift);
                putFp4(bTile, nextB + s1, lut, y0, shift);
                putFp4(bTile, nextB + s1 + 4, lut, y1, shift);
                if ((tid & 3) == 0) {
                    colScale[(1 - stage) * TILE_COLS + r0] = sc0;
                    colScale[(1 - stage) * TILE_COLS + r1] = sc1;
                }
                ctx.localBarrier();
            }
            int col = blockCol + gc;
            for (int e = 0; e < ctx.fragmentElements(); e++) {
                int r = gr + ctx.fragmentRowOf(e);
                int c = col + ctx.fragmentColOf(e);
                if (r < rows && c < d) {
                    storeMx(
                            outputBatch,
                            gate,
                            swiglu,
                            (first + r) * d + c,
                            ctx.fragmentGet(c00, e) + bias.get(wRow + c));
                }
                if (r < rows && c + F < d) {
                    storeMx(
                            outputBatch,
                            gate,
                            swiglu,
                            (first + r) * d + c + F,
                            ctx.fragmentGet(c01, e) + bias.get(wRow + c + F));
                }
                if (r + F < rows && c < d) {
                    storeMx(
                            outputBatch,
                            gate,
                            swiglu,
                            (first + r + F) * d + c,
                            ctx.fragmentGet(c10, e) + bias.get(wRow + c));
                }
                if (r + F < rows && c + F < d) {
                    storeMx(
                            outputBatch,
                            gate,
                            swiglu,
                            (first + r + F) * d + c + F,
                            ctx.fragmentGet(c11, e) + bias.get(wRow + c + F));
                }
            }
        }
    }

    /**
     * {@code v}, or with {@code swiglu} 1 the SwiGLU of {@code gate[i]} and {@code v}, at {@code
     * i}.
     */
    private static void storeMx(FloatArray out, FloatArray gate, int swiglu, int i, float v) {
        out.set(i, swiglu != 0 ? GptOssKernels.swiglu(gate.get(i), v) : v);
    }

    /**
     * {@code out16[i] = fp16(silu(gate[i]) * up[i])} for every active assignment element, zeroing
     * padded tail rows up to {@code maxElements} so subsequent dense/grouped fragment GEMMs never
     * read uninitialized lanes. Worker: {@code maxElements} lanes, local 256.
     */
    public static void siluMultiplyToFP16(
            KernelContext ctx,
            IntArray batchInfo,
            FloatArray gate,
            FloatArray up,
            HalfFloatArray out16,
            int hidden,
            int used,
            int maxElements) {
        int i = ctx.globalIdx;
        if (i < maxElements) {
            if (i < batchInfo.get(1) * used * hidden) {
                float g = gate.get(i);
                out16.set(i, new HalfFloat(g / (1.0f + TornadoMath.exp(-g)) * up.get(i)));
            } else {
                out16.set(i, new HalfFloat(0.0f));
            }
        }
    }

    private static void putAffine4(
            HalfFloat[] tile, int dst, int word, int shift, float sc, float off) {
        tile[dst] = new HalfFloat(sc * ((word >>> shift) & 15) + off);
        tile[dst + 1] = new HalfFloat(sc * ((word >>> (8 + shift)) & 15) + off);
        tile[dst + 2] = new HalfFloat(sc * ((word >>> (16 + shift)) & 15) + off);
        tile[dst + 3] = new HalfFloat(sc * ((word >>> (24 + shift)) & 15) + off);
    }

    private static void putQ5K4(
            HalfFloat[] tile,
            int dst,
            int qsWord,
            int qhWord,
            int shift,
            int qhBit,
            float sc,
            float off) {
        int q0 = ((qsWord >>> shift) & 15) | (((qhWord >>> qhBit) & 1) << 4);
        int q1 = ((qsWord >>> (8 + shift)) & 15) | (((qhWord >>> (8 + qhBit)) & 1) << 4);
        int q2 = ((qsWord >>> (16 + shift)) & 15) | (((qhWord >>> (16 + qhBit)) & 1) << 4);
        int q3 = ((qsWord >>> (24 + shift)) & 15) | (((qhWord >>> (24 + qhBit)) & 1) << 4);
        tile[dst] = new HalfFloat(sc * q0 + off);
        tile[dst + 1] = new HalfFloat(sc * q1 + off);
        tile[dst + 2] = new HalfFloat(sc * q2 + off);
        tile[dst + 3] = new HalfFloat(sc * q3 + off);
    }

    private static int qkScale(ByteArray w, int superOff, int grp) {
        int sBase = superOff + 4;
        if (grp < 4) {
            return w.get(sBase + grp) & 63;
        }
        int lo = w.get(sBase + grp + 4) & 0xFF;
        int hi = w.get(sBase + grp - 4) & 0xFF;
        return (lo & 15) | ((hi >>> 6) << 4);
    }

    private static int qkMin(ByteArray w, int superOff, int grp) {
        int sBase = superOff + 4;
        if (grp < 4) {
            return w.get(sBase + grp + 4) & 63;
        }
        int lo = w.get(sBase + grp + 4) & 0xFF;
        int hi = w.get(sBase + grp) & 0xFF;
        return ((lo >>> 4) & 15) | ((hi >>> 6) << 4);
    }

    private static void storeTile(
            KernelContext ctx,
            FloatArray outputBatch,
            int first,
            int rows,
            int d,
            int gr,
            int col,
            int accumulate,
            MatrixFragmentAcc c00,
            MatrixFragmentAcc c01,
            MatrixFragmentAcc c10,
            MatrixFragmentAcc c11) {
        for (int e = 0; e < ctx.fragmentElements(); e++) {
            int r = gr + ctx.fragmentRowOf(e);
            int c = col + ctx.fragmentColOf(e);
            if (r < rows && c < d) {
                int i0 = (first + r) * d + c;
                float p0 = accumulate != 0 ? outputBatch.get(i0) : 0.0f;
                outputBatch.set(i0, p0 + ctx.fragmentGet(c00, e));
            }
            if (r < rows && c + F < d) {
                int i0 = (first + r) * d + c + F;
                float p1 = accumulate != 0 ? outputBatch.get(i0) : 0.0f;
                outputBatch.set(i0, p1 + ctx.fragmentGet(c01, e));
            }
            if (r + F < rows && c < d) {
                int i1 = (first + r + F) * d + c;
                float p2 = accumulate != 0 ? outputBatch.get(i1) : 0.0f;
                outputBatch.set(i1, p2 + ctx.fragmentGet(c10, e));
            }
            if (r + F < rows && c + F < d) {
                int i1 = (first + r + F) * d + c + F;
                float p3 = accumulate != 0 ? outputBatch.get(i1) : 0.0f;
                outputBatch.set(i1, p3 + ctx.fragmentGet(c11, e));
            }
        }
    }

    /**
     * {@link #groupedQ8} over stacked {@code IQ4_XS} experts ({@code 136} bytes per 256 weights).
     * Non-linear codebook values enter the matrix fragments directly as exact halves via a 16-entry
     * local LUT, and each 32-weight group's FP32 scale multiplies the block's sums after the two
     * 16x16x16 multiplies. Requires {@code n % 256 == 0}.
     */
    public static void groupedIQ4_XS(
            KernelContext ctx,
            HalfFloatArray input16,
            FloatArray outputBatch,
            ByteArray w,
            IntArray tiles,
            IntArray sortedToken,
            int gather,
            int n,
            int d,
            int accumulate) {
        int colBlocks = (d + TILE_COLS - 1) / TILE_COLS;
        int tile = ctx.groupIdx / colBlocks;
        if (tile < tiles.get(0)) {
            int tid = ctx.localIdx;
            int blockCol = (ctx.groupIdx - tile * colBlocks) * TILE_COLS;
            int expert = tiles.get(1 + 3 * tile);
            int first = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * A_STAGE);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * B_STAGE);
            float[] colScale = ctx.allocateFloatLocalArray(2 * TILE_COLS);
            HalfFloat[] lut = ctx.allocateHalfFloatLocalArray(16);
            if (tid < 16) {
                lut[tid] = new HalfFloat((float) TransformerComputeKernelsIQ4_XS.kvalue(tid));
            }
            ctx.localBarrier();

            int r0 = tid >> 2;
            int r1 = r0 + 64;
            int chunk = (tid & 3) << 3;
            int local = TornadoMath.min(r0, rows - 1);
            int src = gather != 0 ? sortedToken.get(first + local) : first + local;
            int gA = src * n + chunk;
            int rowBytes = (n >> 8) * 136;
            int wRow = expert * d;
            int base0 = (wRow + TornadoMath.min(blockCol + r0, d - 1)) * rowBytes;
            int base1 = (wRow + TornadoMath.min(blockCol + r1, d - 1)) * rowBytes;
            int shift = chunk < 16 ? 0 : 4;
            int cOff = chunk & 15;
            int s0 = r0 * ROW_HALVES + chunk;
            int s1 = r1 * ROW_HALVES + chunk;

            // Step 0 into stage 0.
            put4(aTile, s0, input16.getHalf4(gA));
            put4(aTile, s0 + 4, input16.getHalf4(gA + 4));
            int q0a = w.getInt(base0 + 8 + cOff);
            int q0b = w.getInt(base0 + 8 + cOff + 4);
            int q1a = w.getInt(base1 + 8 + cOff);
            int q1b = w.getInt(base1 + 8 + cOff + 4);
            float sc0 = TransformerComputeKernelsIQ4_XS.groupScale(w, base0, 0);
            float sc1 = TransformerComputeKernelsIQ4_XS.groupScale(w, base1, 0);
            putFp4(bTile, s0, lut, q0a, shift);
            putFp4(bTile, s0 + 4, lut, q0b, shift);
            putFp4(bTile, s1, lut, q1a, shift);
            putFp4(bTile, s1 + 4, lut, q1b, shift);
            if ((tid & 3) == 0) {
                colScale[r0] = sc0;
                colScale[r1] = sc1;
            }
            ctx.localBarrier();

            int g = ctx.fragmentGroupId();
            int gr = (g >> 2) * 32;
            int gc = (g & 3) * 32;
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            int steps = n / STEP;
            for (int step = 0; step < steps; step++) {
                int stage = step & 1;
                int nextStep = TornadoMath.min(step + 1, steps - 1);
                int kOff = nextStep * STEP;
                Half4 pa0 = input16.getHalf4(gA + kOff);
                Half4 pa1 = input16.getHalf4(gA + kOff + 4);
                int nextSb = (nextStep >> 3) * 136;
                int nextGrp = nextStep & 7;
                int qByte = 8 + (nextGrp << 4) + cOff;
                q0a = w.getInt(base0 + nextSb + qByte);
                q0b = w.getInt(base0 + nextSb + qByte + 4);
                q1a = w.getInt(base1 + nextSb + qByte);
                q1b = w.getInt(base1 + nextSb + qByte + 4);
                sc0 = TransformerComputeKernelsIQ4_XS.groupScale(w, base0 + nextSb, nextGrp);
                sc1 = TransformerComputeKernelsIQ4_XS.groupScale(w, base1 + nextSb, nextGrp);
                ctx.schedulingBarrier();

                int aBase = stage * TILE_ROWS;
                int bBase = stage * TILE_COLS;
                MatrixFragmentAcc s00 = ctx.fragmentZero();
                MatrixFragmentAcc s01 = ctx.fragmentZero();
                MatrixFragmentAcc s10 = ctx.fragmentZero();
                MatrixFragmentAcc s11 = ctx.fragmentZero();
                for (int kk = 0; kk < STEP; kk += F) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(aTile, aBase + gr, kk, ROW_HALVES);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(aTile, aBase + gr + F, kk, ROW_HALVES);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(bTile, bBase + gc, kk, ROW_HALVES);
                    MatrixFragmentB b1 =
                            ctx.fragmentLoadBKMajor(bTile, bBase + gc + F, kk, ROW_HALVES);
                    s00 = ctx.fragmentMultiplyAccumulate(a0, b0, s00);
                    s01 = ctx.fragmentMultiplyAccumulate(a0, b1, s01);
                    s10 = ctx.fragmentMultiplyAccumulate(a1, b0, s10);
                    s11 = ctx.fragmentMultiplyAccumulate(a1, b1, s11);
                }
                int sBase = stage * TILE_COLS + gc;
                for (int e = 0; e < ctx.fragmentElements(); e++) {
                    float scl0 = colScale[sBase + ctx.fragmentColOf(e)];
                    float scl1 = colScale[sBase + F + ctx.fragmentColOf(e)];
                    c00 =
                            ctx.fragmentSet(
                                    c00,
                                    e,
                                    ctx.fragmentGet(c00, e) + scl0 * ctx.fragmentGet(s00, e));
                    c01 =
                            ctx.fragmentSet(
                                    c01,
                                    e,
                                    ctx.fragmentGet(c01, e) + scl1 * ctx.fragmentGet(s01, e));
                    c10 =
                            ctx.fragmentSet(
                                    c10,
                                    e,
                                    ctx.fragmentGet(c10, e) + scl0 * ctx.fragmentGet(s10, e));
                    c11 =
                            ctx.fragmentSet(
                                    c11,
                                    e,
                                    ctx.fragmentGet(c11, e) + scl1 * ctx.fragmentGet(s11, e));
                }
                int nextA = (1 - stage) * A_STAGE;
                int nextB = (1 - stage) * B_STAGE;
                put4(aTile, nextA + s0, pa0);
                put4(aTile, nextA + s0 + 4, pa1);
                putFp4(bTile, nextB + s0, lut, q0a, shift);
                putFp4(bTile, nextB + s0 + 4, lut, q0b, shift);
                putFp4(bTile, nextB + s1, lut, q1a, shift);
                putFp4(bTile, nextB + s1 + 4, lut, q1b, shift);
                if ((tid & 3) == 0) {
                    colScale[(1 - stage) * TILE_COLS + r0] = sc0;
                    colScale[(1 - stage) * TILE_COLS + r1] = sc1;
                }
                ctx.localBarrier();
            }
            storeTile(
                    ctx,
                    outputBatch,
                    first,
                    rows,
                    d,
                    gr,
                    blockCol + gc,
                    accumulate,
                    c00,
                    c01,
                    c10,
                    c11);
        }
    }

    /**
     * {@link #groupedQ8} over stacked {@code Q4_0} experts ({@code 18} bytes per 32 weights).
     * Requires {@code n % 32 == 0}.
     */
    public static void groupedQ4_0(
            KernelContext ctx,
            HalfFloatArray input16,
            FloatArray outputBatch,
            ByteArray w,
            IntArray tiles,
            IntArray sortedToken,
            int gather,
            int n,
            int d,
            int accumulate) {
        int colBlocks = (d + TILE_COLS - 1) / TILE_COLS;
        int tile = ctx.groupIdx / colBlocks;
        if (tile < tiles.get(0)) {
            int tid = ctx.localIdx;
            int blockCol = (ctx.groupIdx - tile * colBlocks) * TILE_COLS;
            int expert = tiles.get(1 + 3 * tile);
            int first = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * A_STAGE);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * B_STAGE);
            float[] colScale = ctx.allocateFloatLocalArray(2 * TILE_COLS);
            HalfFloat[] lut = ctx.allocateHalfFloatLocalArray(16);
            if (tid < 16) {
                lut[tid] = new HalfFloat((float) (tid - 8));
            }
            ctx.localBarrier();

            int r0 = tid >> 2;
            int r1 = r0 + 64;
            int chunk = (tid & 3) << 3;
            int local = TornadoMath.min(r0, rows - 1);
            int src = gather != 0 ? sortedToken.get(first + local) : first + local;
            int gA = src * n + chunk;
            int blocksPerRow = n >> 5;
            int wRow = expert * d;
            int blk0 = (wRow + TornadoMath.min(blockCol + r0, d - 1)) * blocksPerRow;
            int blk1 = (wRow + TornadoMath.min(blockCol + r1, d - 1)) * blocksPerRow;
            int shift = chunk < 16 ? 0 : 4;
            int cOff = 2 + (chunk & 15);
            int s0 = r0 * ROW_HALVES + chunk;
            int s1 = r1 * ROW_HALVES + chunk;

            put4(aTile, s0, input16.getHalf4(gA));
            put4(aTile, s0 + 4, input16.getHalf4(gA + 4));
            int o0 = blk0 * 18;
            int o1 = blk1 * 18;
            float sc0 = w.getHalfFloat(o0).getFloat32();
            float sc1 = w.getHalfFloat(o1).getFloat32();
            int b00 = w.get(o0 + cOff + 0) & 0xFF;
            int b01 = w.get(o0 + cOff + 1) & 0xFF;
            int b02 = w.get(o0 + cOff + 2) & 0xFF;
            int b03 = w.get(o0 + cOff + 3) & 0xFF;
            int b04 = w.get(o0 + cOff + 4) & 0xFF;
            int b05 = w.get(o0 + cOff + 5) & 0xFF;
            int b06 = w.get(o0 + cOff + 6) & 0xFF;
            int b07 = w.get(o0 + cOff + 7) & 0xFF;
            int b10 = w.get(o1 + cOff + 0) & 0xFF;
            int b11 = w.get(o1 + cOff + 1) & 0xFF;
            int b12 = w.get(o1 + cOff + 2) & 0xFF;
            int b13 = w.get(o1 + cOff + 3) & 0xFF;
            int b14 = w.get(o1 + cOff + 4) & 0xFF;
            int b15 = w.get(o1 + cOff + 5) & 0xFF;
            int b16 = w.get(o1 + cOff + 6) & 0xFF;
            int b17 = w.get(o1 + cOff + 7) & 0xFF;
            bTile[s0 + 0] = lut[(b00 >>> shift) & 15];
            bTile[s0 + 1] = lut[(b01 >>> shift) & 15];
            bTile[s0 + 2] = lut[(b02 >>> shift) & 15];
            bTile[s0 + 3] = lut[(b03 >>> shift) & 15];
            bTile[s0 + 4] = lut[(b04 >>> shift) & 15];
            bTile[s0 + 5] = lut[(b05 >>> shift) & 15];
            bTile[s0 + 6] = lut[(b06 >>> shift) & 15];
            bTile[s0 + 7] = lut[(b07 >>> shift) & 15];
            bTile[s1 + 0] = lut[(b10 >>> shift) & 15];
            bTile[s1 + 1] = lut[(b11 >>> shift) & 15];
            bTile[s1 + 2] = lut[(b12 >>> shift) & 15];
            bTile[s1 + 3] = lut[(b13 >>> shift) & 15];
            bTile[s1 + 4] = lut[(b14 >>> shift) & 15];
            bTile[s1 + 5] = lut[(b15 >>> shift) & 15];
            bTile[s1 + 6] = lut[(b16 >>> shift) & 15];
            bTile[s1 + 7] = lut[(b17 >>> shift) & 15];
            if ((tid & 3) == 0) {
                colScale[r0] = sc0;
                colScale[r1] = sc1;
            }
            ctx.localBarrier();

            int g = ctx.fragmentGroupId();
            int gr = (g >> 2) * 32;
            int gc = (g & 3) * 32;
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            int steps = n / STEP;
            for (int step = 0; step < steps; step++) {
                int stage = step & 1;
                int nextStep = TornadoMath.min(step + 1, steps - 1);
                int kOff = nextStep * STEP;
                Half4 pa0 = input16.getHalf4(gA + kOff);
                Half4 pa1 = input16.getHalf4(gA + kOff + 4);
                o0 = (blk0 + nextStep) * 18;
                o1 = (blk1 + nextStep) * 18;
                sc0 = w.getHalfFloat(o0).getFloat32();
                sc1 = w.getHalfFloat(o1).getFloat32();
                b00 = w.get(o0 + cOff + 0) & 0xFF;
                b01 = w.get(o0 + cOff + 1) & 0xFF;
                b02 = w.get(o0 + cOff + 2) & 0xFF;
                b03 = w.get(o0 + cOff + 3) & 0xFF;
                b04 = w.get(o0 + cOff + 4) & 0xFF;
                b05 = w.get(o0 + cOff + 5) & 0xFF;
                b06 = w.get(o0 + cOff + 6) & 0xFF;
                b07 = w.get(o0 + cOff + 7) & 0xFF;
                b10 = w.get(o1 + cOff + 0) & 0xFF;
                b11 = w.get(o1 + cOff + 1) & 0xFF;
                b12 = w.get(o1 + cOff + 2) & 0xFF;
                b13 = w.get(o1 + cOff + 3) & 0xFF;
                b14 = w.get(o1 + cOff + 4) & 0xFF;
                b15 = w.get(o1 + cOff + 5) & 0xFF;
                b16 = w.get(o1 + cOff + 6) & 0xFF;
                b17 = w.get(o1 + cOff + 7) & 0xFF;
                ctx.schedulingBarrier();

                int aBase = stage * TILE_ROWS;
                int bBase = stage * TILE_COLS;
                MatrixFragmentAcc s00 = ctx.fragmentZero();
                MatrixFragmentAcc s01 = ctx.fragmentZero();
                MatrixFragmentAcc s10 = ctx.fragmentZero();
                MatrixFragmentAcc s11 = ctx.fragmentZero();
                for (int kk = 0; kk < STEP; kk += F) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(aTile, aBase + gr, kk, ROW_HALVES);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(aTile, aBase + gr + F, kk, ROW_HALVES);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(bTile, bBase + gc, kk, ROW_HALVES);
                    MatrixFragmentB b1 =
                            ctx.fragmentLoadBKMajor(bTile, bBase + gc + F, kk, ROW_HALVES);
                    s00 = ctx.fragmentMultiplyAccumulate(a0, b0, s00);
                    s01 = ctx.fragmentMultiplyAccumulate(a0, b1, s01);
                    s10 = ctx.fragmentMultiplyAccumulate(a1, b0, s10);
                    s11 = ctx.fragmentMultiplyAccumulate(a1, b1, s11);
                }
                int sBase = stage * TILE_COLS + gc;
                for (int e = 0; e < ctx.fragmentElements(); e++) {
                    float scl0 = colScale[sBase + ctx.fragmentColOf(e)];
                    float scl1 = colScale[sBase + F + ctx.fragmentColOf(e)];
                    c00 =
                            ctx.fragmentSet(
                                    c00,
                                    e,
                                    ctx.fragmentGet(c00, e) + scl0 * ctx.fragmentGet(s00, e));
                    c01 =
                            ctx.fragmentSet(
                                    c01,
                                    e,
                                    ctx.fragmentGet(c01, e) + scl1 * ctx.fragmentGet(s01, e));
                    c10 =
                            ctx.fragmentSet(
                                    c10,
                                    e,
                                    ctx.fragmentGet(c10, e) + scl0 * ctx.fragmentGet(s10, e));
                    c11 =
                            ctx.fragmentSet(
                                    c11,
                                    e,
                                    ctx.fragmentGet(c11, e) + scl1 * ctx.fragmentGet(s11, e));
                }
                int nextA = (1 - stage) * A_STAGE;
                int nextB = (1 - stage) * B_STAGE;
                put4(aTile, nextA + s0, pa0);
                put4(aTile, nextA + s0 + 4, pa1);
                bTile[nextB + s0 + 0] = lut[(b00 >>> shift) & 15];
                bTile[nextB + s0 + 1] = lut[(b01 >>> shift) & 15];
                bTile[nextB + s0 + 2] = lut[(b02 >>> shift) & 15];
                bTile[nextB + s0 + 3] = lut[(b03 >>> shift) & 15];
                bTile[nextB + s0 + 4] = lut[(b04 >>> shift) & 15];
                bTile[nextB + s0 + 5] = lut[(b05 >>> shift) & 15];
                bTile[nextB + s0 + 6] = lut[(b06 >>> shift) & 15];
                bTile[nextB + s0 + 7] = lut[(b07 >>> shift) & 15];
                bTile[nextB + s1 + 0] = lut[(b10 >>> shift) & 15];
                bTile[nextB + s1 + 1] = lut[(b11 >>> shift) & 15];
                bTile[nextB + s1 + 2] = lut[(b12 >>> shift) & 15];
                bTile[nextB + s1 + 3] = lut[(b13 >>> shift) & 15];
                bTile[nextB + s1 + 4] = lut[(b14 >>> shift) & 15];
                bTile[nextB + s1 + 5] = lut[(b15 >>> shift) & 15];
                bTile[nextB + s1 + 6] = lut[(b16 >>> shift) & 15];
                bTile[nextB + s1 + 7] = lut[(b17 >>> shift) & 15];
                if ((tid & 3) == 0) {
                    colScale[(1 - stage) * TILE_COLS + r0] = sc0;
                    colScale[(1 - stage) * TILE_COLS + r1] = sc1;
                }
                ctx.localBarrier();
            }
            storeTile(
                    ctx,
                    outputBatch,
                    first,
                    rows,
                    d,
                    gr,
                    blockCol + gc,
                    accumulate,
                    c00,
                    c01,
                    c10,
                    c11);
        }
    }

    /**
     * {@link #groupedQ8} over stacked {@code Q4_1} experts ({@code 20} bytes per 32 weights).
     * Decoded halves enter the matrix fragments directly so accumulators stay live across all K
     * steps. Requires {@code n % 32 == 0}.
     */
    public static void groupedQ4_1(
            KernelContext ctx,
            HalfFloatArray input16,
            FloatArray outputBatch,
            ByteArray w,
            IntArray tiles,
            IntArray sortedToken,
            int gather,
            int n,
            int d,
            int accumulate) {
        int colBlocks = (d + TILE_COLS - 1) / TILE_COLS;
        int tile = ctx.groupIdx / colBlocks;
        if (tile < tiles.get(0)) {
            int tid = ctx.localIdx;
            int blockCol = (ctx.groupIdx - tile * colBlocks) * TILE_COLS;
            int expert = tiles.get(1 + 3 * tile);
            int first = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * A_STAGE);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * B_STAGE);

            int r0 = tid >> 2;
            int r1 = r0 + 64;
            int chunk = (tid & 3) << 3;
            int local = TornadoMath.min(r0, rows - 1);
            int src = gather != 0 ? sortedToken.get(first + local) : first + local;
            int gA = src * n + chunk;
            int blocksPerRow = n >> 5;
            int wRow = expert * d;
            int blk0 = (wRow + TornadoMath.min(blockCol + r0, d - 1)) * blocksPerRow;
            int blk1 = (wRow + TornadoMath.min(blockCol + r1, d - 1)) * blocksPerRow;
            int shift = chunk < 16 ? 0 : 4;
            int cOff = 4 + (chunk & 15);
            int s0 = r0 * ROW_HALVES + chunk;
            int s1 = r1 * ROW_HALVES + chunk;

            put4(aTile, s0, input16.getHalf4(gA));
            put4(aTile, s0 + 4, input16.getHalf4(gA + 4));
            int o0 = blk0 * 20;
            int o1 = blk1 * 20;
            float sc0 = w.getHalfFloat(o0).getFloat32();
            float mn0 = w.getHalfFloat(o0 + 2).getFloat32();
            float sc1 = w.getHalfFloat(o1).getFloat32();
            float mn1 = w.getHalfFloat(o1 + 2).getFloat32();
            int q0a = w.getInt(o0 + cOff);
            int q0b = w.getInt(o0 + cOff + 4);
            int q1a = w.getInt(o1 + cOff);
            int q1b = w.getInt(o1 + cOff + 4);
            putAffine4(bTile, s0, q0a, shift, sc0, mn0);
            putAffine4(bTile, s0 + 4, q0b, shift, sc0, mn0);
            putAffine4(bTile, s1, q1a, shift, sc1, mn1);
            putAffine4(bTile, s1 + 4, q1b, shift, sc1, mn1);
            ctx.localBarrier();

            int g = ctx.fragmentGroupId();
            int gr = (g >> 2) * 32;
            int gc = (g & 3) * 32;
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            int steps = n / STEP;
            for (int step = 0; step < steps; step++) {
                int stage = step & 1;
                int nextStep = TornadoMath.min(step + 1, steps - 1);
                int kOff = nextStep * STEP;
                Half4 pa0 = input16.getHalf4(gA + kOff);
                Half4 pa1 = input16.getHalf4(gA + kOff + 4);
                o0 = (blk0 + nextStep) * 20;
                o1 = (blk1 + nextStep) * 20;
                sc0 = w.getHalfFloat(o0).getFloat32();
                mn0 = w.getHalfFloat(o0 + 2).getFloat32();
                sc1 = w.getHalfFloat(o1).getFloat32();
                mn1 = w.getHalfFloat(o1 + 2).getFloat32();
                q0a = w.getInt(o0 + cOff);
                q0b = w.getInt(o0 + cOff + 4);
                q1a = w.getInt(o1 + cOff);
                q1b = w.getInt(o1 + cOff + 4);
                ctx.schedulingBarrier();

                int aBase = stage * TILE_ROWS;
                int bBase = stage * TILE_COLS;
                for (int kk = 0; kk < STEP; kk += F) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(aTile, aBase + gr, kk, ROW_HALVES);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(aTile, aBase + gr + F, kk, ROW_HALVES);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(bTile, bBase + gc, kk, ROW_HALVES);
                    MatrixFragmentB b1 =
                            ctx.fragmentLoadBKMajor(bTile, bBase + gc + F, kk, ROW_HALVES);
                    c00 = ctx.fragmentMultiplyAccumulate(a0, b0, c00);
                    c01 = ctx.fragmentMultiplyAccumulate(a0, b1, c01);
                    c10 = ctx.fragmentMultiplyAccumulate(a1, b0, c10);
                    c11 = ctx.fragmentMultiplyAccumulate(a1, b1, c11);
                }
                int nextA = (1 - stage) * A_STAGE;
                int nextB = (1 - stage) * B_STAGE;
                put4(aTile, nextA + s0, pa0);
                put4(aTile, nextA + s0 + 4, pa1);
                putAffine4(bTile, nextB + s0, q0a, shift, sc0, mn0);
                putAffine4(bTile, nextB + s0 + 4, q0b, shift, sc0, mn0);
                putAffine4(bTile, nextB + s1, q1a, shift, sc1, mn1);
                putAffine4(bTile, nextB + s1 + 4, q1b, shift, sc1, mn1);
                ctx.localBarrier();
            }
            storeTile(
                    ctx,
                    outputBatch,
                    first,
                    rows,
                    d,
                    gr,
                    blockCol + gc,
                    accumulate,
                    c00,
                    c01,
                    c10,
                    c11);
        }
    }

    /**
     * {@link #groupedQ8} over stacked {@code Q4_K} experts ({@code 144} bytes per 256 weights).
     * Requires {@code n % 256 == 0}.
     */
    public static void groupedQ4_K(
            KernelContext ctx,
            HalfFloatArray input16,
            FloatArray outputBatch,
            ByteArray w,
            IntArray tiles,
            IntArray sortedToken,
            int gather,
            int n,
            int d,
            int accumulate) {
        int colBlocks = (d + TILE_COLS - 1) / TILE_COLS;
        int tile = ctx.groupIdx / colBlocks;
        if (tile < tiles.get(0)) {
            int tid = ctx.localIdx;
            int blockCol = (ctx.groupIdx - tile * colBlocks) * TILE_COLS;
            int expert = tiles.get(1 + 3 * tile);
            int first = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * A_STAGE);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * B_STAGE);

            int r0 = tid >> 2;
            int r1 = r0 + 64;
            int chunk = (tid & 3) << 3;
            int local = TornadoMath.min(r0, rows - 1);
            int src = gather != 0 ? sortedToken.get(first + local) : first + local;
            int gA = src * n + chunk;
            int rowBytes = (n >> 8) * 144;
            int wRow = expert * d;
            int base0 = (wRow + TornadoMath.min(blockCol + r0, d - 1)) * rowBytes;
            int base1 = (wRow + TornadoMath.min(blockCol + r1, d - 1)) * rowBytes;
            int s0 = r0 * ROW_HALVES + chunk;
            int s1 = r1 * ROW_HALVES + chunk;

            put4(aTile, s0, input16.getHalf4(gA));
            put4(aTile, s0 + 4, input16.getHalf4(gA + 4));
            float sc0 = w.getHalfFloat(base0).getFloat32() * qkScale(w, base0, 0);
            float off0 = -(w.getHalfFloat(base0 + 2).getFloat32() * qkMin(w, base0, 0));
            float sc1 = w.getHalfFloat(base1).getFloat32() * qkScale(w, base1, 0);
            float off1 = -(w.getHalfFloat(base1 + 2).getFloat32() * qkMin(w, base1, 0));
            int q0a = w.getInt(base0 + 16 + chunk);
            int q0b = w.getInt(base0 + 16 + chunk + 4);
            int q1a = w.getInt(base1 + 16 + chunk);
            int q1b = w.getInt(base1 + 16 + chunk + 4);
            putAffine4(bTile, s0, q0a, 0, sc0, off0);
            putAffine4(bTile, s0 + 4, q0b, 0, sc0, off0);
            putAffine4(bTile, s1, q1a, 0, sc1, off1);
            putAffine4(bTile, s1 + 4, q1b, 0, sc1, off1);
            ctx.localBarrier();

            int g = ctx.fragmentGroupId();
            int gr = (g >> 2) * 32;
            int gc = (g & 3) * 32;
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            int steps = n / STEP;
            for (int step = 0; step < steps; step++) {
                int stage = step & 1;
                int nextStep = TornadoMath.min(step + 1, steps - 1);
                int kOff = nextStep * STEP;
                Half4 pa0 = input16.getHalf4(gA + kOff);
                Half4 pa1 = input16.getHalf4(gA + kOff + 4);
                int nextSb = (nextStep >> 3) * 144;
                int nextGrp = nextStep & 7;
                int nextShift = (nextGrp & 1) << 2;
                int qsOff = 16 + ((nextGrp >> 1) << 5) + chunk;
                int sb0 = base0 + nextSb;
                int sb1 = base1 + nextSb;
                sc0 = w.getHalfFloat(sb0).getFloat32() * qkScale(w, sb0, nextGrp);
                off0 = -(w.getHalfFloat(sb0 + 2).getFloat32() * qkMin(w, sb0, nextGrp));
                sc1 = w.getHalfFloat(sb1).getFloat32() * qkScale(w, sb1, nextGrp);
                off1 = -(w.getHalfFloat(sb1 + 2).getFloat32() * qkMin(w, sb1, nextGrp));
                q0a = w.getInt(sb0 + qsOff);
                q0b = w.getInt(sb0 + qsOff + 4);
                q1a = w.getInt(sb1 + qsOff);
                q1b = w.getInt(sb1 + qsOff + 4);
                ctx.schedulingBarrier();

                int aBase = stage * TILE_ROWS;
                int bBase = stage * TILE_COLS;
                for (int kk = 0; kk < STEP; kk += F) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(aTile, aBase + gr, kk, ROW_HALVES);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(aTile, aBase + gr + F, kk, ROW_HALVES);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(bTile, bBase + gc, kk, ROW_HALVES);
                    MatrixFragmentB b1 =
                            ctx.fragmentLoadBKMajor(bTile, bBase + gc + F, kk, ROW_HALVES);
                    c00 = ctx.fragmentMultiplyAccumulate(a0, b0, c00);
                    c01 = ctx.fragmentMultiplyAccumulate(a0, b1, c01);
                    c10 = ctx.fragmentMultiplyAccumulate(a1, b0, c10);
                    c11 = ctx.fragmentMultiplyAccumulate(a1, b1, c11);
                }
                int nextA = (1 - stage) * A_STAGE;
                int nextB = (1 - stage) * B_STAGE;
                put4(aTile, nextA + s0, pa0);
                put4(aTile, nextA + s0 + 4, pa1);
                putAffine4(bTile, nextB + s0, q0a, nextShift, sc0, off0);
                putAffine4(bTile, nextB + s0 + 4, q0b, nextShift, sc0, off0);
                putAffine4(bTile, nextB + s1, q1a, nextShift, sc1, off1);
                putAffine4(bTile, nextB + s1 + 4, q1b, nextShift, sc1, off1);
                ctx.localBarrier();
            }
            storeTile(
                    ctx,
                    outputBatch,
                    first,
                    rows,
                    d,
                    gr,
                    blockCol + gc,
                    accumulate,
                    c00,
                    c01,
                    c10,
                    c11);
        }
    }

    /**
     * {@link #groupedQ8} over stacked {@code Q5_K} experts ({@code 176} bytes per 256 weights).
     * Requires {@code n % 256 == 0}.
     */
    public static void groupedQ5_K(
            KernelContext ctx,
            HalfFloatArray input16,
            FloatArray outputBatch,
            ByteArray w,
            IntArray tiles,
            IntArray sortedToken,
            int gather,
            int n,
            int d,
            int accumulate) {
        int colBlocks = (d + TILE_COLS - 1) / TILE_COLS;
        int tile = ctx.groupIdx / colBlocks;
        if (tile < tiles.get(0)) {
            int tid = ctx.localIdx;
            int blockCol = (ctx.groupIdx - tile * colBlocks) * TILE_COLS;
            int expert = tiles.get(1 + 3 * tile);
            int first = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * A_STAGE);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * B_STAGE);

            int r0 = tid >> 2;
            int r1 = r0 + 64;
            int chunk = (tid & 3) << 3;
            int local = TornadoMath.min(r0, rows - 1);
            int src = gather != 0 ? sortedToken.get(first + local) : first + local;
            int gA = src * n + chunk;
            int rowBytes = (n >> 8) * 176;
            int wRow = expert * d;
            int base0 = (wRow + TornadoMath.min(blockCol + r0, d - 1)) * rowBytes;
            int base1 = (wRow + TornadoMath.min(blockCol + r1, d - 1)) * rowBytes;
            int s0 = r0 * ROW_HALVES + chunk;
            int s1 = r1 * ROW_HALVES + chunk;

            put4(aTile, s0, input16.getHalf4(gA));
            put4(aTile, s0 + 4, input16.getHalf4(gA + 4));
            float sc0 = w.getHalfFloat(base0).getFloat32() * qkScale(w, base0, 0);
            float off0 = -(w.getHalfFloat(base0 + 2).getFloat32() * qkMin(w, base0, 0));
            float sc1 = w.getHalfFloat(base1).getFloat32() * qkScale(w, base1, 0);
            float off1 = -(w.getHalfFloat(base1 + 2).getFloat32() * qkMin(w, base1, 0));
            int qs0a = w.getInt(base0 + 48 + chunk);
            int qs0b = w.getInt(base0 + 48 + chunk + 4);
            int qh0a = w.getInt(base0 + 16 + chunk);
            int qh0b = w.getInt(base0 + 16 + chunk + 4);
            int qs1a = w.getInt(base1 + 48 + chunk);
            int qs1b = w.getInt(base1 + 48 + chunk + 4);
            int qh1a = w.getInt(base1 + 16 + chunk);
            int qh1b = w.getInt(base1 + 16 + chunk + 4);
            putQ5K4(bTile, s0, qs0a, qh0a, 0, 0, sc0, off0);
            putQ5K4(bTile, s0 + 4, qs0b, qh0b, 0, 0, sc0, off0);
            putQ5K4(bTile, s1, qs1a, qh1a, 0, 0, sc1, off1);
            putQ5K4(bTile, s1 + 4, qs1b, qh1b, 0, 0, sc1, off1);
            ctx.localBarrier();

            int g = ctx.fragmentGroupId();
            int gr = (g >> 2) * 32;
            int gc = (g & 3) * 32;
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            int steps = n / STEP;
            for (int step = 0; step < steps; step++) {
                int stage = step & 1;
                int nextStep = TornadoMath.min(step + 1, steps - 1);
                int kOff = nextStep * STEP;
                Half4 pa0 = input16.getHalf4(gA + kOff);
                Half4 pa1 = input16.getHalf4(gA + kOff + 4);
                int nextSb = (nextStep >> 3) * 176;
                int nextGrp = nextStep & 7;
                int nextShift = (nextGrp & 1) << 2;
                int qsOff = 48 + ((nextGrp >> 1) << 5) + chunk;
                int qhOff = 16 + chunk;
                int sb0 = base0 + nextSb;
                int sb1 = base1 + nextSb;
                sc0 = w.getHalfFloat(sb0).getFloat32() * qkScale(w, sb0, nextGrp);
                off0 = -(w.getHalfFloat(sb0 + 2).getFloat32() * qkMin(w, sb0, nextGrp));
                sc1 = w.getHalfFloat(sb1).getFloat32() * qkScale(w, sb1, nextGrp);
                off1 = -(w.getHalfFloat(sb1 + 2).getFloat32() * qkMin(w, sb1, nextGrp));
                qs0a = w.getInt(sb0 + qsOff);
                qs0b = w.getInt(sb0 + qsOff + 4);
                qh0a = w.getInt(sb0 + qhOff);
                qh0b = w.getInt(sb0 + qhOff + 4);
                qs1a = w.getInt(sb1 + qsOff);
                qs1b = w.getInt(sb1 + qsOff + 4);
                qh1a = w.getInt(sb1 + qhOff);
                qh1b = w.getInt(sb1 + qhOff + 4);
                ctx.schedulingBarrier();

                int aBase = stage * TILE_ROWS;
                int bBase = stage * TILE_COLS;
                for (int kk = 0; kk < STEP; kk += F) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(aTile, aBase + gr, kk, ROW_HALVES);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(aTile, aBase + gr + F, kk, ROW_HALVES);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(bTile, bBase + gc, kk, ROW_HALVES);
                    MatrixFragmentB b1 =
                            ctx.fragmentLoadBKMajor(bTile, bBase + gc + F, kk, ROW_HALVES);
                    c00 = ctx.fragmentMultiplyAccumulate(a0, b0, c00);
                    c01 = ctx.fragmentMultiplyAccumulate(a0, b1, c01);
                    c10 = ctx.fragmentMultiplyAccumulate(a1, b0, c10);
                    c11 = ctx.fragmentMultiplyAccumulate(a1, b1, c11);
                }
                int nextA = (1 - stage) * A_STAGE;
                int nextB = (1 - stage) * B_STAGE;
                put4(aTile, nextA + s0, pa0);
                put4(aTile, nextA + s0 + 4, pa1);
                putQ5K4(bTile, nextB + s0, qs0a, qh0a, nextShift, nextGrp, sc0, off0);
                putQ5K4(bTile, nextB + s0 + 4, qs0b, qh0b, nextShift, nextGrp, sc0, off0);
                putQ5K4(bTile, nextB + s1, qs1a, qh1a, nextShift, nextGrp, sc1, off1);
                putQ5K4(bTile, nextB + s1 + 4, qs1b, qh1b, nextShift, nextGrp, sc1, off1);
                ctx.localBarrier();
            }
            storeTile(
                    ctx,
                    outputBatch,
                    first,
                    rows,
                    d,
                    gr,
                    blockCol + gc,
                    accumulate,
                    c00,
                    c01,
                    c10,
                    c11);
        }
    }

    /**
     * {@link #groupedQ8} over stacked {@code Q6_K} experts ({@code 210} bytes per 256 weights).
     * Requires {@code n % 256 == 0}.
     */
    public static void groupedQ6_K(
            KernelContext ctx,
            HalfFloatArray input16,
            FloatArray outputBatch,
            ByteArray w,
            IntArray tiles,
            IntArray sortedToken,
            int gather,
            int n,
            int d,
            int accumulate) {
        int colBlocks = (d + TILE_COLS - 1) / TILE_COLS;
        int tile = ctx.groupIdx / colBlocks;
        if (tile < tiles.get(0)) {
            int tid = ctx.localIdx;
            int blockCol = (ctx.groupIdx - tile * colBlocks) * TILE_COLS;
            int expert = tiles.get(1 + 3 * tile);
            int first = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * A_STAGE);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * B_STAGE);

            int r0 = tid >> 2;
            int r1 = r0 + 64;
            int chunk = (tid & 3) << 3;
            int is = chunk >> 4;
            int local = TornadoMath.min(r0, rows - 1);
            int src = gather != 0 ? sortedToken.get(first + local) : first + local;
            int gA = src * n + chunk;
            int rowBytes = (n >> 8) * 210;
            int wRow = expert * d;
            int base0 = (wRow + TornadoMath.min(blockCol + r0, d - 1)) * rowBytes;
            int base1 = (wRow + TornadoMath.min(blockCol + r1, d - 1)) * rowBytes;
            int s0 = r0 * ROW_HALVES + chunk;
            int s1 = r1 * ROW_HALVES + chunk;

            put4(aTile, s0, input16.getHalf4(gA));
            put4(aTile, s0 + 4, input16.getHalf4(gA + 4));
            float sc0 = w.getHalfFloat(base0 + 208).getFloat32() * w.get(base0 + 192 + is);
            float sc1 = w.getHalfFloat(base1 + 208).getFloat32() * w.get(base1 + 192 + is);
            for (int j = 0; j < 8; j++) {
                int ql0 = w.get(base0 + chunk + j) & 0xFF;
                int qh0 = w.get(base0 + 128 + chunk + j) & 0xFF;
                int v0 = ((ql0 & 15) | ((qh0 & 3) << 4)) - 32;
                bTile[s0 + j] = new HalfFloat(sc0 * v0);
                int ql1 = w.get(base1 + chunk + j) & 0xFF;
                int qh1 = w.get(base1 + 128 + chunk + j) & 0xFF;
                int v1 = ((ql1 & 15) | ((qh1 & 3) << 4)) - 32;
                bTile[s1 + j] = new HalfFloat(sc1 * v1);
            }
            ctx.localBarrier();

            int g = ctx.fragmentGroupId();
            int gr = (g >> 2) * 32;
            int gc = (g & 3) * 32;
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            int steps = n / STEP;
            for (int step = 0; step < steps; step++) {
                int stage = step & 1;
                int nextStep = TornadoMath.min(step + 1, steps - 1);
                int kOff = nextStep * STEP;
                Half4 pa0 = input16.getHalf4(gA + kOff);
                Half4 pa1 = input16.getHalf4(gA + kOff + 4);
                int nextSb = (nextStep >> 3) * 210;
                int nextGrp = nextStep & 7;
                int half128 = nextGrp >> 2;
                int gInHalf = nextGrp & 3;
                int qlOff = half128 * 64 + (gInHalf & 1) * 32 + chunk;
                int qhOff = 128 + half128 * 32 + chunk;
                int lowShift = (gInHalf >> 1) << 2;
                int highShift = gInHalf << 1;
                int scOff = 192 + half128 * 8 + gInHalf * 2 + is;
                int sb0 = base0 + nextSb;
                int sb1 = base1 + nextSb;
                sc0 = w.getHalfFloat(sb0 + 208).getFloat32() * w.get(sb0 + scOff);
                sc1 = w.getHalfFloat(sb1 + 208).getFloat32() * w.get(sb1 + scOff);
                int v00 =
                        ((((w.get(sb0 + qlOff + 0) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb0 + qhOff + 0) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                int v01 =
                        ((((w.get(sb0 + qlOff + 1) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb0 + qhOff + 1) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                int v02 =
                        ((((w.get(sb0 + qlOff + 2) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb0 + qhOff + 2) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                int v03 =
                        ((((w.get(sb0 + qlOff + 3) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb0 + qhOff + 3) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                int v04 =
                        ((((w.get(sb0 + qlOff + 4) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb0 + qhOff + 4) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                int v05 =
                        ((((w.get(sb0 + qlOff + 5) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb0 + qhOff + 5) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                int v06 =
                        ((((w.get(sb0 + qlOff + 6) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb0 + qhOff + 6) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                int v07 =
                        ((((w.get(sb0 + qlOff + 7) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb0 + qhOff + 7) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                int v10 =
                        ((((w.get(sb1 + qlOff + 0) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb1 + qhOff + 0) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                int v11 =
                        ((((w.get(sb1 + qlOff + 1) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb1 + qhOff + 1) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                int v12 =
                        ((((w.get(sb1 + qlOff + 2) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb1 + qhOff + 2) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                int v13 =
                        ((((w.get(sb1 + qlOff + 3) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb1 + qhOff + 3) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                int v14 =
                        ((((w.get(sb1 + qlOff + 4) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb1 + qhOff + 4) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                int v15 =
                        ((((w.get(sb1 + qlOff + 5) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb1 + qhOff + 5) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                int v16 =
                        ((((w.get(sb1 + qlOff + 6) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb1 + qhOff + 6) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                int v17 =
                        ((((w.get(sb1 + qlOff + 7) & 0xFF) >>> lowShift) & 15)
                                        | ((((w.get(sb1 + qhOff + 7) & 0xFF) >>> highShift) & 3)
                                                << 4))
                                - 32;
                ctx.schedulingBarrier();

                int aBase = stage * TILE_ROWS;
                int bBase = stage * TILE_COLS;
                for (int kk = 0; kk < STEP; kk += F) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(aTile, aBase + gr, kk, ROW_HALVES);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(aTile, aBase + gr + F, kk, ROW_HALVES);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(bTile, bBase + gc, kk, ROW_HALVES);
                    MatrixFragmentB b1 =
                            ctx.fragmentLoadBKMajor(bTile, bBase + gc + F, kk, ROW_HALVES);
                    c00 = ctx.fragmentMultiplyAccumulate(a0, b0, c00);
                    c01 = ctx.fragmentMultiplyAccumulate(a0, b1, c01);
                    c10 = ctx.fragmentMultiplyAccumulate(a1, b0, c10);
                    c11 = ctx.fragmentMultiplyAccumulate(a1, b1, c11);
                }
                int nextA = (1 - stage) * A_STAGE;
                int nextB = (1 - stage) * B_STAGE;
                put4(aTile, nextA + s0, pa0);
                put4(aTile, nextA + s0 + 4, pa1);
                bTile[nextB + s0 + 0] = new HalfFloat(sc0 * v00);
                bTile[nextB + s0 + 1] = new HalfFloat(sc0 * v01);
                bTile[nextB + s0 + 2] = new HalfFloat(sc0 * v02);
                bTile[nextB + s0 + 3] = new HalfFloat(sc0 * v03);
                bTile[nextB + s0 + 4] = new HalfFloat(sc0 * v04);
                bTile[nextB + s0 + 5] = new HalfFloat(sc0 * v05);
                bTile[nextB + s0 + 6] = new HalfFloat(sc0 * v06);
                bTile[nextB + s0 + 7] = new HalfFloat(sc0 * v07);
                bTile[nextB + s1 + 0] = new HalfFloat(sc1 * v10);
                bTile[nextB + s1 + 1] = new HalfFloat(sc1 * v11);
                bTile[nextB + s1 + 2] = new HalfFloat(sc1 * v12);
                bTile[nextB + s1 + 3] = new HalfFloat(sc1 * v13);
                bTile[nextB + s1 + 4] = new HalfFloat(sc1 * v14);
                bTile[nextB + s1 + 5] = new HalfFloat(sc1 * v15);
                bTile[nextB + s1 + 6] = new HalfFloat(sc1 * v16);
                bTile[nextB + s1 + 7] = new HalfFloat(sc1 * v17);
                ctx.localBarrier();
            }
            storeTile(
                    ctx,
                    outputBatch,
                    first,
                    rows,
                    d,
                    gr,
                    blockCol + gc,
                    accumulate,
                    c00,
                    c01,
                    c10,
                    c11);
        }
    }
}

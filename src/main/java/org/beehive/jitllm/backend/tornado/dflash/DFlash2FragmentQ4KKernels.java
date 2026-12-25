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
import uk.ac.manchester.tornado.api.types.vectors.Half2;
import uk.ac.manchester.tornado.api.types.vectors.Half4;

/**
 * Fused on-the-fly {@code Q4_K} / {@code FP16} dequantization + hardware 16x16x16 matrix-fragment
 * (RDNA 4 WMMA) GEMM kernels for DFlash2 speculative decoding ({@code B <= 16}).
 *
 * <p>Each workgroup consists of 2 wave32 fragment groups ({@link #LOCAL} = 64 lanes) computing a
 * {@code 16 x 32} output tile of {@code C = A · B^T} directly from the file's {@code Q4_K}
 * super-blocks. Each lane owns 1 weight row (2 lanes per row, reading a 32-byte coalesced nibble
 * pair), loads each 256-weight super-block's {@code (d, dmin, scales)} header once per super-block,
 * unpacks 64 weights (low + high nibbles) into double-buffered LDS ({@code 13.8 KB} total per
 * workgroup), and issues four {@code 16x16x16} matrix-fragment instructions per wave.
 */
public final class DFlash2FragmentQ4KKernels {

    /** Workgroup output width (2 wave32 fragment groups x 16 columns). */
    public static final int TILE_N = 32;

    /** Fragment height: covers up to 16 tokens in one fragment row. */
    public static final int TILE_M = 16;

    /** Workgroup lanes: 2 fragment groups of 32 lanes. */
    public static final int LOCAL = 64;

    private static final int F = 16;
    private static final int STEP32 = 32;
    private static final int STEP64 = 64;
    private static final int ROW_HALVES32 = STEP32 + 8; // 40 (bank-conflict-free)
    private static final int ROW_HALVES64 = STEP64 + 8; // 72 (bank-conflict-free)
    private static final int A_STAGE32 = TILE_M * ROW_HALVES32;
    private static final int B_STAGE32 = TILE_N * ROW_HALVES32;
    private static final int A_STAGE64 = TILE_M * ROW_HALVES64;
    private static final int B_STAGE64 = TILE_N * ROW_HALVES64;
    private static final int BLOCK_BYTES = 144;
    private static final int SCALES_OFFSET = 4;
    private static final int QS_OFFSET = 16;

    private DFlash2FragmentQ4KKernels() {}

    /**
     * Converts {@code batchInfo[1]} rows of FP32 activations (starting at {@code xRowOffset}) into
     * a 16-row FP16 matrix {@code dst16}, zeroing inactive rows {@code [activeRows .. 15]}.
     *
     * <p>Worker: {@code (16 * n / 2)} global (rounded up to 256), {@code 256} local; {@code n}
     * even.
     */
    public static void floatRowsToFP16Pad16(
            KernelContext ctx,
            FloatArray src,
            HalfFloatArray dst16,
            IntArray batchInfo,
            int n,
            int xRowOffset) {
        int pairIdx = ctx.globalIdx;
        int totalPairs = (TILE_M * n) >> 1;
        if (pairIdx < totalPairs) {
            int elem = pairIdx << 1;
            int row = elem / n;
            if (row < batchInfo.get(1)) {
                int srcOff = xRowOffset * n + elem;
                dst16.setHalf2(elem, Half2.fromFloats(src.get(srcOff), src.get(srcOff + 1)));
            } else {
                dst16.setHalf2(elem, Half2.fromFloats(0.0f, 0.0f));
            }
        }
    }

    /**
     * Same as {@link #floatRowsToFP16Pad16}, reading {@code xRowOffset} dynamically from {@code
     * batchInfo[3]} for zero-copy prompt prefill feature injection.
     */
    public static void floatRowsToFP16Pad16DynamicOffset(
            KernelContext ctx,
            FloatArray src,
            HalfFloatArray dst16,
            IntArray batchInfo,
            int n) {
        floatRowsToFP16Pad16(ctx, src, dst16, batchInfo, n, batchInfo.get(3));
    }

    /**
     * Weighted RMSNorm directly into a 16-row padded FP16 matrix {@code out16}, eliminating a
     * separate FP32->FP16 pass before QKV / FFN / lm_head projections.
     *
     * <p>Worker: {@code 16 * 256} global, {@code 256} local; {@code dim} even.
     */
    public static void rmsNormRowsToFP16Pad16(
            KernelContext ctx,
            HalfFloatArray out16,
            FloatArray x,
            FloatArray weight,
            IntArray batchInfo,
            int dim,
            float eps,
            int xRowOffset) {
        int row = ctx.groupIdx;
        int lane = ctx.localIdx;
        int size = ctx.localGroupSizeX;
        float[] local = ctx.allocateFloatLocalArray(256);
        if (row < TILE_M) {
            int outBase = row * dim;
            if (row < batchInfo.get(1)) {
                int inBase = (xRowOffset + row) * dim;
                float partial = 0.0f;
                for (int j = lane; j < dim; j += size) {
                    float v = x.get(inBase + j);
                    partial += v * v;
                }
                local[lane] = partial;
                ctx.localBarrier();
                for (int stride = size / 2; stride > 0; stride >>= 1) {
                    if (lane < stride) {
                        local[lane] = local[lane] + local[lane + stride];
                    }
                    ctx.localBarrier();
                }
                float scale = 1.0f / TornadoMath.sqrt(local[0] / dim + eps);
                for (int j = lane * 2; j < dim; j += size * 2) {
                    float v0 = weight.get(j) * (scale * x.get(inBase + j));
                    float v1 = weight.get(j + 1) * (scale * x.get(inBase + j + 1));
                    out16.setHalf2(outBase + j, Half2.fromFloats(v0, v1));
                }
            } else {
                for (int j = lane * 2; j < dim; j += size * 2) {
                    out16.setHalf2(outBase + j, Half2.fromFloats(0.0f, 0.0f));
                }
            }
        }
    }

    private static void put4(HalfFloat[] tile, int dst, Half4 h) {
        tile[dst] = h.getX();
        tile[dst + 1] = h.getY();
        tile[dst + 2] = h.getZ();
        tile[dst + 3] = h.getW();
    }

    private static void decodePairWord(
            HalfFloat[] bTile,
            int dstLow,
            float s0,
            float o0,
            float s1,
            float o1,
            int word) {
        bTile[dstLow + 0] = new HalfFloat(s0 * (word & 0xF) - o0);
        bTile[dstLow + 1] = new HalfFloat(s0 * ((word >>> 8) & 0xF) - o0);
        bTile[dstLow + 2] = new HalfFloat(s0 * ((word >>> 16) & 0xF) - o0);
        bTile[dstLow + 3] = new HalfFloat(s0 * ((word >>> 24) & 0xF) - o0);
        bTile[dstLow + 32] = new HalfFloat(s1 * ((word >>> 4) & 0xF) - o1);
        bTile[dstLow + 33] = new HalfFloat(s1 * ((word >>> 12) & 0xF) - o1);
        bTile[dstLow + 34] = new HalfFloat(s1 * ((word >>> 20) & 0xF) - o1);
        bTile[dstLow + 35] = new HalfFloat(s1 * ((word >>> 28) & 0xF) - o1);
    }

    private static void unpack4WordsFromWords(
            HalfFloat[] bTile,
            int dstLow,
            float dVal,
            float dMin,
            int aW,
            int bW,
            int cW,
            int pair,
            int q0,
            int q1,
            int q2,
            int q3) {
        int shift = 16 * (pair & 1);
        int high = pair >> 1;
        int a = aW >>> shift;
        int b = bW >>> shift;
        int c = cW >>> shift;
        int lo0 = a & 0xFF;
        int mid0 = b & 0xFF;
        int hi0 = c & 0xFF;
        int lo1 = (a >>> 8) & 0xFF;
        int mid1 = (b >>> 8) & 0xFF;
        int hi1 = (c >>> 8) & 0xFF;
        int sc0 = (lo0 & 63) + high * (((hi0 & 15) | ((lo0 >> 6) << 4)) - (lo0 & 63));
        int m0 = (mid0 & 63) + high * (((hi0 >> 4) | ((mid0 >> 6) << 4)) - (mid0 & 63));
        int sc1 = (lo1 & 63) + high * (((hi1 & 15) | ((lo1 >> 6) << 4)) - (lo1 & 63));
        int m1 = (mid1 & 63) + high * (((hi1 >> 4) | ((mid1 >> 6) << 4)) - (mid1 & 63));
        float s0 = dVal * sc0;
        float o0 = dMin * m0;
        float s1 = dVal * sc1;
        float o1 = dMin * m1;
        decodePairWord(bTile, dstLow + 0, s0, o0, s1, o1, q0);
        decodePairWord(bTile, dstLow + 4, s0, o0, s1, o1, q1);
        decodePairWord(bTile, dstLow + 8, s0, o0, s1, o1, q2);
        decodePairWord(bTile, dstLow + 12, s0, o0, s1, o1, q3);
    }

    /**
     * Fused {@code Q4_K} on-the-fly dequantize + 16x16x16 matrix-fragment GEMM ({@code TILE_N = 32,
     * LOCAL = 64, STEP = 64}): {@code C[0..15, 0..d-1] = A16[0..15, 0..n-1] · W_Q4K[0..d-1,
     * 0..n-1]^T}.
     *
     * <p>Requires {@code n % 256 == 0} and {@code d % 32 == 0}. Worker: {@code (d / 32) * 64}
     * global, {@code 64} local.
     */
    public static void gemm16Q4K(
            KernelContext ctx,
            HalfFloatArray a16,
            FloatArray out,
            ByteArray w,
            int n,
            int d) {
        int blockCol = ctx.groupIdx * TILE_N;
        if (blockCol < d) {
            int tid = ctx.localIdx;
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * A_STAGE64);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * B_STAGE64);

            // A: 16 x 64 -> 64 lanes x 16 halves (4 x Half4, 128B coalesced per 4 lanes).
            int aRow = tid >> 2; // 0..15
            int aCol = (tid & 3) << 4; // 0, 16, 32, 48
            int gA = aRow * n + aCol;
            int aS = aRow * ROW_HALVES64 + aCol;

            // B: 32 rows x 64 weights -> 2 lanes per row (16 bytes = 4 ints each = 32B/row).
            int bRow = tid >> 1; // 0..31
            int bHalf = (tid & 1) << 4; // 0 or 16
            int superBlocksPerRow = n >> 8;
            int rowBase = (blockCol + bRow) * superBlocksPerRow * BLOCK_BYTES;
            int bS = bRow * ROW_HALVES64 + bHalf;
            int qLaneOff = QS_OFFSET + bHalf;

            int g = ctx.fragmentGroupId(); // 0 or 1
            int gc = g * F;
            MatrixFragmentAcc acc = ctx.fragmentZero();

            // Preload super-block 0 header + pair 0 into stage 0.
            float dVal = w.getHalfFloat(rowBase).getFloat32();
            float dMin = w.getHalfFloat(rowBase + 2).getFloat32();
            int aW = w.getInt(rowBase + SCALES_OFFSET);
            int bW = w.getInt(rowBase + SCALES_OFFSET + 4);
            int cW = w.getInt(rowBase + SCALES_OFFSET + 8);

            put4(aTile, aS + 0, a16.getHalf4(gA + 0));
            put4(aTile, aS + 4, a16.getHalf4(gA + 4));
            put4(aTile, aS + 8, a16.getHalf4(gA + 8));
            put4(aTile, aS + 12, a16.getHalf4(gA + 12));
            unpack4WordsFromWords(
                    bTile,
                    bS,
                    dVal,
                    dMin,
                    aW,
                    bW,
                    cW,
                    0,
                    w.getInt(rowBase + qLaneOff),
                    w.getInt(rowBase + qLaneOff + 4),
                    w.getInt(rowBase + qLaneOff + 8),
                    w.getInt(rowBase + qLaneOff + 12));
            ctx.localBarrier();

            for (int sb = 0; sb < superBlocksPerRow; sb++) {
                int sbOff = sb * BLOCK_BYTES;
                int kSb = sb << 8;

                for (int pair = 0; pair < 3; pair++) {
                    int stage = pair & 1;
                    int nextPair = pair + 1;
                    int kNext = kSb + (nextPair << 6);
                    Half4 pa0 = a16.getHalf4(gA + kNext + 0);
                    Half4 pa1 = a16.getHalf4(gA + kNext + 4);
                    Half4 pa2 = a16.getHalf4(gA + kNext + 8);
                    Half4 pa3 = a16.getHalf4(gA + kNext + 12);
                    int qOff = rowBase + sbOff + (nextPair << 5) + qLaneOff;
                    int q0 = w.getInt(qOff);
                    int q1 = w.getInt(qOff + 4);
                    int q2 = w.getInt(qOff + 8);
                    int q3 = w.getInt(qOff + 12);
                    ctx.schedulingBarrier();

                    int aBase = stage * TILE_M;
                    int bBase = stage * TILE_N + gc;
                    for (int kk = 0; kk < STEP64; kk += F) {
                        MatrixFragmentA fa = ctx.fragmentLoadA(aTile, aBase, kk, ROW_HALVES64);
                        MatrixFragmentB fb = ctx.fragmentLoadBKMajor(bTile, bBase, kk, ROW_HALVES64);
                        acc = ctx.fragmentMultiplyAccumulate(fa, fb, acc);
                    }

                    int nextStage = 1 - stage;
                    int dstA = nextStage * A_STAGE64 + aS;
                    put4(aTile, dstA + 0, pa0);
                    put4(aTile, dstA + 4, pa1);
                    put4(aTile, dstA + 8, pa2);
                    put4(aTile, dstA + 12, pa3);
                    unpack4WordsFromWords(
                            bTile,
                            nextStage * B_STAGE64 + bS,
                            dVal,
                            dMin,
                            aW,
                            bW,
                            cW,
                            nextPair,
                            q0,
                            q1,
                            q2,
                            q3);
                    ctx.localBarrier();
                }

                // Pair 3 (stage 1) -> prefetch next super-block header + pair 0 into stage 0.
                int nextSb = TornadoMath.min(sb + 1, superBlocksPerRow - 1);
                int nextBase = rowBase + nextSb * BLOCK_BYTES;
                int kNext = nextSb << 8;
                Half4 pa0 = a16.getHalf4(gA + kNext + 0);
                Half4 pa1 = a16.getHalf4(gA + kNext + 4);
                Half4 pa2 = a16.getHalf4(gA + kNext + 8);
                Half4 pa3 = a16.getHalf4(gA + kNext + 12);
                dVal = w.getHalfFloat(nextBase).getFloat32();
                dMin = w.getHalfFloat(nextBase + 2).getFloat32();
                aW = w.getInt(nextBase + SCALES_OFFSET);
                bW = w.getInt(nextBase + SCALES_OFFSET + 4);
                cW = w.getInt(nextBase + SCALES_OFFSET + 8);
                int q0 = w.getInt(nextBase + qLaneOff);
                int q1 = w.getInt(nextBase + qLaneOff + 4);
                int q2 = w.getInt(nextBase + qLaneOff + 8);
                int q3 = w.getInt(nextBase + qLaneOff + 12);
                ctx.schedulingBarrier();

                int aBase = TILE_M;
                int bBase = TILE_N + gc;
                for (int kk = 0; kk < STEP64; kk += F) {
                    MatrixFragmentA fa = ctx.fragmentLoadA(aTile, aBase, kk, ROW_HALVES64);
                    MatrixFragmentB fb = ctx.fragmentLoadBKMajor(bTile, bBase, kk, ROW_HALVES64);
                    acc = ctx.fragmentMultiplyAccumulate(fa, fb, acc);
                }

                put4(aTile, aS + 0, pa0);
                put4(aTile, aS + 4, pa1);
                put4(aTile, aS + 8, pa2);
                put4(aTile, aS + 12, pa3);
                unpack4WordsFromWords(bTile, bS, dVal, dMin, aW, bW, cW, 0, q0, q1, q2, q3);
                ctx.localBarrier();
            }

            ctx.fragmentStore(acc, out, 0, blockCol + gc, d);
        }
    }

    /**
     * Fused {@code Q4_K} up projection + SwiGLU directly into 16-row FP16 output {@code hb16}:
     * {@code hb16[r, c] = fp16(silu(gate[r, c]) * (w3[c] · a16[r]))}, eliminating both an extra
     * SwiGLU launch and an FP32->FP16 cast before {@code w2}.
     *
     * <p>Requires {@code n % 256 == 0} and {@code d % 32 == 0}. Worker: {@code (d / 32) * 64}
     * global, {@code 64} local.
     */
    public static void gemm16Q4KSwiGLUToFP16(
            KernelContext ctx,
            HalfFloatArray a16,
            FloatArray gate,
            HalfFloatArray hb16,
            ByteArray w3,
            IntArray batchInfo,
            int n,
            int d) {
        int blockCol = ctx.groupIdx * TILE_N;
        if (blockCol < d) {
            int tid = ctx.localIdx;
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * A_STAGE64);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * B_STAGE64);

            int aRow = tid >> 2;
            int aCol = (tid & 3) << 4;
            int gA = aRow * n + aCol;
            int aS = aRow * ROW_HALVES64 + aCol;

            int bRow = tid >> 1;
            int bHalf = (tid & 1) << 4;
            int superBlocksPerRow = n >> 8;
            int rowBase = (blockCol + bRow) * superBlocksPerRow * BLOCK_BYTES;
            int bS = bRow * ROW_HALVES64 + bHalf;
            int qLaneOff = QS_OFFSET + bHalf;

            int g = ctx.fragmentGroupId();
            int gc = g * F;
            MatrixFragmentAcc acc = ctx.fragmentZero();

            float dVal = w3.getHalfFloat(rowBase).getFloat32();
            float dMin = w3.getHalfFloat(rowBase + 2).getFloat32();
            int aW = w3.getInt(rowBase + SCALES_OFFSET);
            int bW = w3.getInt(rowBase + SCALES_OFFSET + 4);
            int cW = w3.getInt(rowBase + SCALES_OFFSET + 8);

            put4(aTile, aS + 0, a16.getHalf4(gA + 0));
            put4(aTile, aS + 4, a16.getHalf4(gA + 4));
            put4(aTile, aS + 8, a16.getHalf4(gA + 8));
            put4(aTile, aS + 12, a16.getHalf4(gA + 12));
            unpack4WordsFromWords(
                    bTile,
                    bS,
                    dVal,
                    dMin,
                    aW,
                    bW,
                    cW,
                    0,
                    w3.getInt(rowBase + qLaneOff),
                    w3.getInt(rowBase + qLaneOff + 4),
                    w3.getInt(rowBase + qLaneOff + 8),
                    w3.getInt(rowBase + qLaneOff + 12));
            ctx.localBarrier();

            for (int sb = 0; sb < superBlocksPerRow; sb++) {
                int sbOff = sb * BLOCK_BYTES;
                int kSb = sb << 8;

                for (int pair = 0; pair < 3; pair++) {
                    int stage = pair & 1;
                    int nextPair = pair + 1;
                    int kNext = kSb + (nextPair << 6);
                    Half4 pa0 = a16.getHalf4(gA + kNext + 0);
                    Half4 pa1 = a16.getHalf4(gA + kNext + 4);
                    Half4 pa2 = a16.getHalf4(gA + kNext + 8);
                    Half4 pa3 = a16.getHalf4(gA + kNext + 12);
                    int qOff = rowBase + sbOff + (nextPair << 5) + qLaneOff;
                    int q0 = w3.getInt(qOff);
                    int q1 = w3.getInt(qOff + 4);
                    int q2 = w3.getInt(qOff + 8);
                    int q3 = w3.getInt(qOff + 12);
                    ctx.schedulingBarrier();

                    int aBase = stage * TILE_M;
                    int bBase = stage * TILE_N + gc;
                    for (int kk = 0; kk < STEP64; kk += F) {
                        MatrixFragmentA fa = ctx.fragmentLoadA(aTile, aBase, kk, ROW_HALVES64);
                        MatrixFragmentB fb = ctx.fragmentLoadBKMajor(bTile, bBase, kk, ROW_HALVES64);
                        acc = ctx.fragmentMultiplyAccumulate(fa, fb, acc);
                    }

                    int nextStage = 1 - stage;
                    int dstA = nextStage * A_STAGE64 + aS;
                    put4(aTile, dstA + 0, pa0);
                    put4(aTile, dstA + 4, pa1);
                    put4(aTile, dstA + 8, pa2);
                    put4(aTile, dstA + 12, pa3);
                    unpack4WordsFromWords(
                            bTile,
                            nextStage * B_STAGE64 + bS,
                            dVal,
                            dMin,
                            aW,
                            bW,
                            cW,
                            nextPair,
                            q0,
                            q1,
                            q2,
                            q3);
                    ctx.localBarrier();
                }

                int nextSb = TornadoMath.min(sb + 1, superBlocksPerRow - 1);
                int nextBase = rowBase + nextSb * BLOCK_BYTES;
                int kNext = nextSb << 8;
                Half4 pa0 = a16.getHalf4(gA + kNext + 0);
                Half4 pa1 = a16.getHalf4(gA + kNext + 4);
                Half4 pa2 = a16.getHalf4(gA + kNext + 8);
                Half4 pa3 = a16.getHalf4(gA + kNext + 12);
                dVal = w3.getHalfFloat(nextBase).getFloat32();
                dMin = w3.getHalfFloat(nextBase + 2).getFloat32();
                aW = w3.getInt(nextBase + SCALES_OFFSET);
                bW = w3.getInt(nextBase + SCALES_OFFSET + 4);
                cW = w3.getInt(nextBase + SCALES_OFFSET + 8);
                int q0 = w3.getInt(nextBase + qLaneOff);
                int q1 = w3.getInt(nextBase + qLaneOff + 4);
                int q2 = w3.getInt(nextBase + qLaneOff + 8);
                int q3 = w3.getInt(nextBase + qLaneOff + 12);
                ctx.schedulingBarrier();

                int aBase = TILE_M;
                int bBase = TILE_N + gc;
                for (int kk = 0; kk < STEP64; kk += F) {
                    MatrixFragmentA fa = ctx.fragmentLoadA(aTile, aBase, kk, ROW_HALVES64);
                    MatrixFragmentB fb = ctx.fragmentLoadBKMajor(bTile, bBase, kk, ROW_HALVES64);
                    acc = ctx.fragmentMultiplyAccumulate(fa, fb, acc);
                }

                put4(aTile, aS + 0, pa0);
                put4(aTile, aS + 4, pa1);
                put4(aTile, aS + 8, pa2);
                put4(aTile, aS + 12, pa3);
                unpack4WordsFromWords(bTile, bS, dVal, dMin, aW, bW, cW, 0, q0, q1, q2, q3);
                ctx.localBarrier();
            }

            int activeRows = batchInfo.get(1);
            int col = blockCol + gc;
            for (int e = 0; e < ctx.fragmentElements(); e++) {
                int r = ctx.fragmentRowOf(e);
                int c = col + ctx.fragmentColOf(e);
                int idx = r * d + c;
                if (r < activeRows) {
                    float gv = gate.get(idx);
                    float sv = (gv / (1.0f + TornadoMath.exp(-gv))) * ctx.fragmentGet(acc, e);
                    hb16.set(idx, new HalfFloat(sv));
                } else {
                    hb16.set(idx, new HalfFloat(0.0f));
                }
            }
        }
    }

    /**
     * 16x16x16 matrix-fragment GEMM ({@code TILE_N = 32, LOCAL = 64, STEP = 32}) for FP16 weights
     * ({@code attn_conv_proj}, {@code ffn_conv_proj}, {@code selector_hidden}).
     *
     * <p>Requires {@code n % 32 == 0} and {@code d % 32 == 0}. Worker: {@code (d / 32) * 64}
     * global, {@code 64} local.
     */
    public static void gemm16FP16(
            KernelContext ctx,
            HalfFloatArray a16,
            FloatArray out,
            HalfFloatArray w16,
            int n,
            int d) {
        int blockCol = ctx.groupIdx * TILE_N;
        if (blockCol < d) {
            int tid = ctx.localIdx;
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * A_STAGE32);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * B_STAGE32);

            // A: 16 x 32 = 512 halves -> 64 lanes x 8 halves (2 x Half4).
            int aRow = tid >> 2; // 0..15
            int aCol = (tid & 3) << 3; // 0, 8, 16, 24
            int gA = aRow * n + aCol;
            int aS = aRow * ROW_HALVES32 + aCol;

            // B: 32 x 32 = 1024 halves -> 64 lanes x 16 halves (4 x Half4, 2 lanes per row).
            int bRow = tid >> 1; // 0..31
            int bCol = (tid & 1) << 4; // 0 or 16
            int gB = (blockCol + bRow) * n + bCol;
            int bS = bRow * ROW_HALVES32 + bCol;

            put4(aTile, aS + 0, a16.getHalf4(gA + 0));
            put4(aTile, aS + 4, a16.getHalf4(gA + 4));
            put4(bTile, bS + 0, w16.getHalf4(gB + 0));
            put4(bTile, bS + 4, w16.getHalf4(gB + 4));
            put4(bTile, bS + 8, w16.getHalf4(gB + 8));
            put4(bTile, bS + 12, w16.getHalf4(gB + 12));
            ctx.localBarrier();

            int g = ctx.fragmentGroupId();
            int gc = g * F;
            MatrixFragmentAcc acc = ctx.fragmentZero();

            int steps = n / STEP32;
            for (int step = 0; step < steps; step++) {
                int stage = step & 1;
                int nextOff = TornadoMath.min(step + 1, steps - 1) * STEP32;

                Half4 pa0 = a16.getHalf4(gA + nextOff + 0);
                Half4 pa1 = a16.getHalf4(gA + nextOff + 4);
                Half4 pb0 = w16.getHalf4(gB + nextOff + 0);
                Half4 pb1 = w16.getHalf4(gB + nextOff + 4);
                Half4 pb2 = w16.getHalf4(gB + nextOff + 8);
                Half4 pb3 = w16.getHalf4(gB + nextOff + 12);
                ctx.schedulingBarrier();

                int aBase = stage * TILE_M;
                int bBase = stage * TILE_N + gc;
                MatrixFragmentA fa0 = ctx.fragmentLoadA(aTile, aBase, 0, ROW_HALVES32);
                MatrixFragmentB fb0 = ctx.fragmentLoadBKMajor(bTile, bBase, 0, ROW_HALVES32);
                acc = ctx.fragmentMultiplyAccumulate(fa0, fb0, acc);

                MatrixFragmentA fa1 = ctx.fragmentLoadA(aTile, aBase, F, ROW_HALVES32);
                MatrixFragmentB fb1 = ctx.fragmentLoadBKMajor(bTile, bBase, F, ROW_HALVES32);
                acc = ctx.fragmentMultiplyAccumulate(fa1, fb1, acc);

                int nextStage = 1 - stage;
                int dstA = nextStage * A_STAGE32 + aS;
                put4(aTile, dstA + 0, pa0);
                put4(aTile, dstA + 4, pa1);
                int dstB = nextStage * B_STAGE32 + bS;
                put4(bTile, dstB + 0, pb0);
                put4(bTile, dstB + 4, pb1);
                put4(bTile, dstB + 8, pb2);
                put4(bTile, dstB + 12, pb3);
                ctx.localBarrier();
            }

            ctx.fragmentStore(acc, out, 0, blockCol + gc, d);
        }
    }
}

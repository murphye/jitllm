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

import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Random;
import org.beehive.jitllm.backend.tornado.layers.PrefillFragments;
import org.beehive.jitllm.backend.tornado.layers.Qwen35MoeBatchFeedForward;
import org.beehive.jitllm.backend.tornado.tensor.FP32TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.IQ4_XSTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q8_0TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.state.Qwen35MoeState;
import org.beehive.jitllm.inference.state.Qwen35State;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.beehive.jitllm.tensor.standard.IQ4_XSFloatTensor;
import org.beehive.jitllm.tensor.standard.Q4_0FloatTensor;
import org.beehive.jitllm.tensor.standard.Q4_1FloatTensor;
import org.beehive.jitllm.tensor.standard.Q4_KFloatTensor;
import org.beehive.jitllm.tensor.standard.Q5_KFloatTensor;
import org.beehive.jitllm.tensor.standard.Q6_KFloatTensor;
import org.beehive.jitllm.tensor.standard.Q8_0FloatTensor;
import org.junit.Test;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * On-hardware parity tests for {@link FragmentExpertKernels} across all quantized grouped expert
 * formats ({@code IQ4_XS}, {@code Q4_0}, {@code Q4_1}, {@code Q4_K}, {@code Q5_K}, {@code Q6_K},
 * {@code Q8_0}) and {@link FragmentExpertKernels#siluMultiplyToFP16}, comparing GPU matrix-fragment
 * execution against exact host {@link FloatTensor} decoding on partial tiles ({@code rows < 64}),
 * both {@code gather = 1} and {@code gather = 0}, and {@code accumulate = 0 / 1}.
 */
public class FragmentExpertKernelsAccelTest {

    private static final int EXPERTS = 4;
    private static final int N = 512;
    private static final int D = 256;
    private static final int TOKENS = 80;
    private static final int ASSIGNMENTS = 95; // exercises partial tiles: 19, 64, 12

    private static short smallFp16(Random rng, boolean allowNegative) {
        // Exponent 10..12 => magnitude ~0.03 .. 0.25 (well-conditioned for Q4_0/Q4_1/Q8_0).
        int exp = 10 + rng.nextInt(3);
        int mant = rng.nextInt(1024);
        int sign = (allowNegative && rng.nextBoolean()) ? 1 : 0;
        return (short) ((sign << 15) | (exp << 10) | mant);
    }

    private static short tinyFp16(Random rng, boolean allowNegative) {
        // Exponent 3..5 => magnitude ~2.4e-4 .. 1.9e-3 (realistic IQ4_XS/Q6_K superblock d so
        // d * (ls - 32) * kvalue stays in ~[-1, +1] and never overflows FP16 intermediates).
        int exp = 3 + rng.nextInt(3);
        int mant = rng.nextInt(1024);
        int sign = (allowNegative && rng.nextBoolean()) ? 1 : 0;
        return (short) ((sign << 15) | (exp << 10) | mant);
    }

    private static void putShort(byte[] raw, int off, short v) {
        raw[off] = (byte) (v & 0xFF);
        raw[off + 1] = (byte) ((v >>> 8) & 0xFF);
    }

    private static byte[] randomQuantized(DataType type, int totalRows, int cols, long seed) {
        Random rng = new Random(seed);
        int blockSize;
        int blockBytes;
        switch (type) {
            case Q8_0 -> {
                blockSize = 32;
                blockBytes = 34;
            }
            case Q4_0 -> {
                blockSize = 32;
                blockBytes = 18;
            }
            case Q4_1 -> {
                blockSize = 32;
                blockBytes = 20;
            }
            case IQ4_XS -> {
                blockSize = 256;
                blockBytes = 136;
            }
            case Q4_K -> {
                blockSize = 256;
                blockBytes = 144;
            }
            case Q5_K -> {
                blockSize = 256;
                blockBytes = 176;
            }
            case Q6_K -> {
                blockSize = 256;
                blockBytes = 210;
            }
            default -> throw new IllegalArgumentException("Unsupported: " + type);
        }
        int blocks = totalRows * (cols / blockSize);
        byte[] raw = new byte[blocks * blockBytes];
        rng.nextBytes(raw);
        for (int b = 0; b < blocks; b++) {
            int o = b * blockBytes;
            switch (type) {
                case Q8_0 -> putShort(raw, o, tinyFp16(rng, true));
                case Q4_0 -> putShort(raw, o, smallFp16(rng, true));
                case Q4_1 -> {
                    putShort(raw, o, smallFp16(rng, true));
                    putShort(raw, o + 2, smallFp16(rng, true));
                }
                case IQ4_XS -> putShort(raw, o, tinyFp16(rng, true));
                case Q4_K, Q5_K -> {
                    putShort(raw, o, tinyFp16(rng, false));
                    putShort(raw, o + 2, tinyFp16(rng, false));
                }
                case Q6_K -> putShort(raw, o + 208, tinyFp16(rng, true));
                default -> {}
            }
        }
        return raw;
    }

    private static FloatTensor hostTensor(DataType type, byte[] raw, int elements) {
        MemorySegment seg = Arena.ofAuto().allocate(raw.length);
        MemorySegment.copy(MemorySegment.ofArray(raw), 0, seg, 0, raw.length);
        return switch (type) {
            case Q8_0 -> new Q8_0FloatTensor(elements, seg);
            case Q4_0 -> new Q4_0FloatTensor(elements, seg);
            case Q4_1 -> new Q4_1FloatTensor(elements, seg);
            case IQ4_XS -> new IQ4_XSFloatTensor(elements, seg);
            case Q4_K -> new Q4_KFloatTensor(elements, seg);
            case Q5_K -> new Q5_KFloatTensor(elements, seg);
            case Q6_K -> new Q6_KFloatTensor(elements, seg);
            default -> throw new IllegalArgumentException("Unsupported: " + type);
        };
    }

    private void verifyFormat(DataType type, int gather, int accumulate, long seed)
            throws Exception {
        assumeTrue("Requires HIP matrix fragments", PrefillFragments.enabled());
        Random rng = new Random(seed);
        byte[] raw = randomQuantized(type, EXPERTS * D, N, seed + 1);
        ByteArray devW = new ByteArray(raw.length);
        for (int i = 0; i < raw.length; i++) {
            devW.set(i, raw[i]);
        }
        FloatTensor refW = hostTensor(type, raw, EXPERTS * D * N);

        int inputRows = gather != 0 ? TOKENS : ASSIGNMENTS;
        HalfFloatArray in16 = new HalfFloatArray(inputRows * N);
        float[] inHost = new float[inputRows * N];
        for (int i = 0; i < inHost.length; i++) {
            HalfFloat hf = new HalfFloat((float) (rng.nextGaussian() * 0.25));
            in16.set(i, hf);
            inHost[i] = hf.getFloat32();
        }

        // Three tiles exercising partial (<64), full (64), and tail (12) rows across 3 experts.
        IntArray tiles = new IntArray(1 + 3 * 3);
        tiles.set(0, 3);
        tiles.set(1, 0);
        tiles.set(2, 0);
        tiles.set(3, 19);
        tiles.set(4, 2);
        tiles.set(5, 19);
        tiles.set(6, 64);
        tiles.set(7, 3);
        tiles.set(8, 83);
        tiles.set(9, 12);

        IntArray sortedToken = new IntArray(ASSIGNMENTS);
        for (int i = 0; i < ASSIGNMENTS; i++) {
            sortedToken.set(i, rng.nextInt(TOKENS));
        }

        FloatArray out = new FloatArray(ASSIGNMENTS * D);
        float[] initOut = new float[ASSIGNMENTS * D];
        for (int i = 0; i < initOut.length; i++) {
            float v = accumulate != 0 ? (float) (rng.nextGaussian() * 0.5) : 1234.5f;
            initOut[i] = v;
            out.set(i, v);
        }

        KernelContext ctx = new KernelContext();
        TaskGraph graph = new TaskGraph("frag_" + type.name() + "_" + gather + "_" + accumulate);
        graph.transferToDevice(DataTransferMode.EVERY_EXECUTION, in16, devW, tiles, sortedToken);
        if (accumulate != 0) {
            graph.transferToDevice(DataTransferMode.EVERY_EXECUTION, out);
        }
        switch (type) {
            case Q8_0 ->
                    graph.task(
                            "gemm",
                            FragmentExpertKernels::groupedQ8,
                            ctx,
                            in16,
                            out,
                            devW,
                            tiles,
                            sortedToken,
                            gather,
                            N,
                            D,
                            accumulate);
            case Q4_0 ->
                    graph.task(
                            "gemm",
                            FragmentExpertKernels::groupedQ4_0,
                            ctx,
                            in16,
                            out,
                            devW,
                            tiles,
                            sortedToken,
                            gather,
                            N,
                            D,
                            accumulate);
            case Q4_1 ->
                    graph.task(
                            "gemm",
                            FragmentExpertKernels::groupedQ4_1,
                            ctx,
                            in16,
                            out,
                            devW,
                            tiles,
                            sortedToken,
                            gather,
                            N,
                            D,
                            accumulate);
            case IQ4_XS ->
                    graph.task(
                            "gemm",
                            FragmentExpertKernels::groupedIQ4_XS,
                            ctx,
                            in16,
                            out,
                            devW,
                            tiles,
                            sortedToken,
                            gather,
                            N,
                            D,
                            accumulate);
            case Q4_K ->
                    graph.task(
                            "gemm",
                            FragmentExpertKernels::groupedQ4_K,
                            ctx,
                            in16,
                            out,
                            devW,
                            tiles,
                            sortedToken,
                            gather,
                            N,
                            D,
                            accumulate);
            case Q5_K ->
                    graph.task(
                            "gemm",
                            FragmentExpertKernels::groupedQ5_K,
                            ctx,
                            in16,
                            out,
                            devW,
                            tiles,
                            sortedToken,
                            gather,
                            N,
                            D,
                            accumulate);
            case Q6_K ->
                    graph.task(
                            "gemm",
                            FragmentExpertKernels::groupedQ6_K,
                            ctx,
                            in16,
                            out,
                            devW,
                            tiles,
                            sortedToken,
                            gather,
                            N,
                            D,
                            accumulate);
            default -> throw new IllegalArgumentException("Unsupported: " + type);
        }
        graph.transferToHost(DataTransferMode.EVERY_EXECUTION, out);

        int wg = FragmentExpertKernels.workgroups(3, D);
        WorkerGrid grid = new WorkerGrid1D(wg * FragmentExpertKernels.LOCAL);
        grid.setLocalWork(FragmentExpertKernels.LOCAL, 1, 1);
        GridScheduler sched = new GridScheduler();
        sched.addWorkerGrid(graph.getTaskGraphName() + ".gemm", grid);

        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(sched).execute();
        }

        double maxAbs = 0.0;
        double maxRef = 0.0;
        for (int t = 0; t < 3; t++) {
            int expert = tiles.get(1 + 3 * t);
            int first = tiles.get(2 + 3 * t);
            int rows = tiles.get(3 + 3 * t);
            for (int r = 0; r < rows; r++) {
                int outRow = first + r;
                int srcRow = gather != 0 ? sortedToken.get(outRow) : outRow;
                for (int c = 0; c < D; c++) {
                    double acc = accumulate != 0 ? initOut[outRow * D + c] : 0.0;
                    int wBase = (expert * D + c) * N;
                    for (int k = 0; k < N; k++) {
                        acc += (double) inHost[srcRow * N + k] * (double) refW.getFloat(wBase + k);
                    }
                    double got = out.get(outRow * D + c);
                    assertTrue(
                            type + " non-finite output at (" + outRow + "," + c + "): " + got,
                            Double.isFinite(got));
                    double err = Math.abs(got - acc);
                    if (err > maxAbs) {
                        maxAbs = err;
                    }
                    if (Math.abs(acc) > maxRef) {
                        maxRef = Math.abs(acc);
                    }
                }
            }
        }
        double rel = maxAbs / Math.max(1.0, maxRef);
        System.out.printf(
                "[FragmentExpertKernelsAccelTest] %s gather=%d acc=%d maxAbs=%.5f maxRef=%.3f"
                        + " rel=%.5f%n",
                type, gather, accumulate, maxAbs, maxRef, rel);
        assertTrue(
                type + " parity failed: maxAbs=" + maxAbs + " maxRef=" + maxRef + " rel=" + rel,
                rel < 1.5e-2);
    }

    @Test
    public void groupedIQ4_XSParity() throws Exception {
        verifyFormat(DataType.IQ4_XS, 1, 0, 101L);
        verifyFormat(DataType.IQ4_XS, 0, 1, 102L);
    }

    @Test
    public void groupedQ4_0AndQ4_1Parity() throws Exception {
        verifyFormat(DataType.Q4_0, 1, 0, 201L);
        verifyFormat(DataType.Q4_1, 0, 0, 202L);
    }

    @Test
    public void groupedKQuantsParity() throws Exception {
        verifyFormat(DataType.Q4_K, 1, 0, 301L);
        verifyFormat(DataType.Q5_K, 1, 0, 302L);
        verifyFormat(DataType.Q6_K, 0, 1, 303L);
    }

    @Test
    public void groupedQ8AndSiluToFP16Parity() throws Exception {
        assumeTrue("Requires HIP matrix fragments", PrefillFragments.enabled());
        verifyFormat(DataType.Q8_0, 1, 0, 401L);

        int hidden = 256;
        int used = 4;
        int maxBatch = 8;
        int active = 5;
        int maxElems = maxBatch * used * hidden;
        FloatArray gate = new FloatArray(maxElems);
        FloatArray up = new FloatArray(maxElems);
        HalfFloatArray out16 = new HalfFloatArray(maxElems);
        IntArray batchInfo = new IntArray(3);
        batchInfo.set(0, 0);
        batchInfo.set(1, active);
        batchInfo.set(2, 0);
        Random rng = new Random(501L);
        for (int i = 0; i < maxElems; i++) {
            gate.set(i, (float) (rng.nextGaussian() * 2.0));
            up.set(i, (float) (rng.nextGaussian() * 2.0));
            out16.set(i, new HalfFloat(99.0f));
        }

        KernelContext ctx = new KernelContext();
        TaskGraph graph = new TaskGraph("frag_silu");
        graph.transferToDevice(DataTransferMode.EVERY_EXECUTION, batchInfo, gate, up, out16)
                .task(
                        "silu",
                        FragmentExpertKernels::siluMultiplyToFP16,
                        ctx,
                        batchInfo,
                        gate,
                        up,
                        out16,
                        hidden,
                        used,
                        maxElems)
                .transferToHost(DataTransferMode.EVERY_EXECUTION, out16);
        WorkerGrid grid = new WorkerGrid1D(((maxElems + 255) / 256) * 256);
        grid.setLocalWork(256, 1, 1);
        GridScheduler sched = new GridScheduler();
        sched.addWorkerGrid("frag_silu.silu", grid);
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(sched).execute();
        }
        for (int i = 0; i < maxElems; i++) {
            float got = out16.get(i).getFloat32();
            if (i < active * used * hidden) {
                float g = gate.get(i);
                float ref = (float) (g / (1.0 + Math.exp(-g)) * up.get(i));
                float tol = Math.max(2e-3f, Math.abs(ref) * 3e-3f);
                assertTrue(
                        "mismatch at " + i + ": got=" + got + " ref=" + ref,
                        Math.abs(got - ref) <= tol);
            } else {
                assertTrue("tail not zeroed at " + i + ": got=" + got, got == 0.0f);
            }
        }
    }

    @Test
    public void fullFragmentMoeFeedForwardParity() throws Exception {
        assumeTrue("Requires HIP matrix fragments", PrefillFragments.enabled());
        int dim = 256;
        int hidden = 256;
        int shared = 256;
        int expertsCount = 64;
        int used = 8;
        int batchSize = 128;
        int active = 77;

        Qwen35Configuration cfg =
                new Qwen35Configuration(
                        "Q8_0", dim, hidden, 4, 0, 4, 2, 128, 128, 4, 4, 128, 4, 4, 512, 64, 256,
                        256, 256, 1e-6f, 10000f);
        Qwen35Experts experts = new Qwen35Experts(expertsCount, used, hidden, shared);
        Qwen35MoeState state =
                State.withPrefillBatchSize(
                        batchSize,
                        () ->
                                Qwen35State.withDeviceArrays(
                                        true, () -> new Qwen35MoeState(cfg, experts, batchSize)));
        var ws = state.workspace;
        Random rng = new Random(701L);

        float[] normedHost = new float[batchSize * dim];
        float[] residHost = new float[batchSize * dim];
        for (int i = 0; i < normedHost.length; i++) {
            float v = (float) (rng.nextGaussian() * 0.25);
            HalfFloat hf = new HalfFloat(v);
            ws.wrapNormedBatch.set(i, hf.getFloat32());
            ws.wrapNormedFP16Batch.set(i, hf);
            normedHost[i] = hf.getFloat32();
            float r = (float) (rng.nextGaussian() * 0.5);
            ws.wrapXBatch.set(i, r);
            residHost[i] = r;
        }
        ws.batchStartPosHolder.set(0, 0);
        ws.batchStartPosHolder.set(1, active);
        ws.batchStartPosHolder.set(2, 0);

        FloatArray routerArr = new FloatArray(expertsCount * dim);
        float[] routerHost = new float[expertsCount * dim];
        for (int i = 0; i < routerHost.length; i++) {
            float v = (float) (rng.nextGaussian() * 0.15);
            routerArr.set(i, v);
            routerHost[i] = v;
        }
        FloatArray shGateInArr = new FloatArray(dim);
        float[] shGateInHost = new float[dim];
        for (int i = 0; i < dim; i++) {
            float v = (float) (rng.nextGaussian() * 0.15);
            shGateInArr.set(i, v);
            shGateInHost[i] = v;
        }

        byte[] gateRaw = randomQuantized(DataType.IQ4_XS, expertsCount * hidden, dim, 702L);
        byte[] upRaw = randomQuantized(DataType.IQ4_XS, expertsCount * hidden, dim, 703L);
        byte[] downRaw = randomQuantized(DataType.IQ4_XS, expertsCount * dim, hidden, 704L);
        byte[] shGateRaw = randomQuantized(DataType.Q8_0, shared, dim, 705L);
        byte[] shUpRaw = randomQuantized(DataType.Q8_0, shared, dim, 706L);
        byte[] shDownRaw = randomQuantized(DataType.Q8_0, dim, shared, 707L);

        ByteArray gateDev = new ByteArray(gateRaw.length);
        ByteArray upDev = new ByteArray(upRaw.length);
        ByteArray downDev = new ByteArray(downRaw.length);
        ByteArray shGateDev = new ByteArray(shGateRaw.length);
        ByteArray shUpDev = new ByteArray(shUpRaw.length);
        ByteArray shDownDev = new ByteArray(shDownRaw.length);
        for (int i = 0; i < gateRaw.length; i++) gateDev.set(i, gateRaw[i]);
        for (int i = 0; i < upRaw.length; i++) upDev.set(i, upRaw[i]);
        for (int i = 0; i < downRaw.length; i++) downDev.set(i, downRaw[i]);
        for (int i = 0; i < shGateRaw.length; i++) shGateDev.set(i, shGateRaw[i]);
        for (int i = 0; i < shUpRaw.length; i++) shUpDev.set(i, shUpRaw[i]);
        for (int i = 0; i < shDownRaw.length; i++) shDownDev.set(i, shDownRaw[i]);

        Qwen35ExpertWeights<TornadoTensor> weights =
                new Qwen35ExpertWeights<>(
                        new TornadoTensor[] {
                            new FP32TornadoTensor(routerArr, Shape.of(expertsCount, dim))
                        },
                        new TornadoTensor[] {
                            new IQ4_XSTornadoTensor(gateDev, Shape.of(expertsCount, hidden, dim))
                        },
                        new TornadoTensor[] {
                            new IQ4_XSTornadoTensor(upDev, Shape.of(expertsCount, hidden, dim))
                        },
                        new TornadoTensor[] {
                            new IQ4_XSTornadoTensor(downDev, Shape.of(expertsCount, dim, hidden))
                        },
                        new TornadoTensor[] {
                            new Q8_0TornadoTensor(shGateDev, Shape.of(shared, dim))
                        },
                        new TornadoTensor[] {new Q8_0TornadoTensor(shUpDev, Shape.of(shared, dim))},
                        new TornadoTensor[] {
                            new Q8_0TornadoTensor(shDownDev, Shape.of(dim, shared))
                        },
                        new TornadoTensor[] {new FP32TornadoTensor(shGateInArr, Shape.of(dim))});

        Qwen35MoeBatchFeedForward ff =
                new Qwen35MoeBatchFeedForward(ws, experts, weights, dim, batchSize);
        KernelContext ctx = new KernelContext();
        TaskGraph graph = new TaskGraph("moe_frag_e2e");
        graph.transferToDevice(
                DataTransferMode.EVERY_EXECUTION,
                ws.batchStartPosHolder,
                ws.wrapNormedBatch,
                ws.wrapNormedFP16Batch,
                ws.wrapXBatch,
                routerArr,
                shGateInArr,
                gateDev,
                upDev,
                downDev,
                shGateDev,
                shUpDev,
                shDownDev);
        graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, ff.scratch());
        ff.appendTasks(graph, ctx, 0);
        graph.transferToHost(DataTransferMode.EVERY_EXECUTION, ws.wrapXBatch);

        GridScheduler sched = new GridScheduler();
        ff.addWorkerGrids(sched, "moe_frag_e2e.", 0);
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(sched).execute();
        }

        // Exact host reference evaluation for all active tokens.
        FloatTensor gateRef = hostTensor(DataType.IQ4_XS, gateRaw, expertsCount * hidden * dim);
        FloatTensor upRef = hostTensor(DataType.IQ4_XS, upRaw, expertsCount * hidden * dim);
        FloatTensor downRef = hostTensor(DataType.IQ4_XS, downRaw, expertsCount * dim * hidden);
        FloatTensor shGateRef = hostTensor(DataType.Q8_0, shGateRaw, shared * dim);
        FloatTensor shUpRef = hostTensor(DataType.Q8_0, shUpRaw, shared * dim);
        FloatTensor shDownRef = hostTensor(DataType.Q8_0, shDownRaw, dim * shared);

        double maxAbs = 0.0;
        double maxRef = 0.0;
        for (int t = 0; t < active; t++) {
            float[] scores = new float[expertsCount];
            for (int e = 0; e < expertsCount; e++) {
                double s = 0;
                for (int k = 0; k < dim; k++) {
                    s += routerHost[e * dim + k] * normedHost[t * dim + k];
                }
                scores[e] = (float) s;
            }
            int[] topIds = new int[used];
            float[] topW = new float[used];
            boolean[] taken = new boolean[expertsCount];
            float topMax = 0f;
            float wSum = 0f;
            for (int slot = 0; slot < used; slot++) {
                int best = -1;
                float bestVal = Float.NEGATIVE_INFINITY;
                for (int e = 0; e < expertsCount; e++) {
                    if (!taken[e] && scores[e] > bestVal) {
                        bestVal = scores[e];
                        best = e;
                    }
                }
                taken[best] = true;
                topIds[slot] = best;
                if (slot == 0) topMax = bestVal;
                topW[slot] = (float) Math.exp(bestVal - topMax);
                wSum += topW[slot];
            }
            for (int slot = 0; slot < used; slot++) topW[slot] /= wSum;

            double shGateDot = 0;
            for (int k = 0; k < dim; k++) shGateDot += shGateInHost[k] * normedHost[t * dim + k];
            double shGate = 1.0 / (1.0 + Math.exp(-shGateDot));

            double[] shHidden = new double[shared];
            for (int j = 0; j < shared; j++) {
                double g = 0;
                double u = 0;
                for (int k = 0; k < dim; k++) {
                    double x = normedHost[t * dim + k];
                    g += shGateRef.getFloat(j * dim + k) * x;
                    u += shUpRef.getFloat(j * dim + k) * x;
                }
                shHidden[j] = (g / (1.0 + Math.exp(-g))) * u;
            }

            double[] outRef = new double[dim];
            for (int c = 0; c < dim; c++) {
                double shOut = 0;
                for (int j = 0; j < shared; j++)
                    shOut += shDownRef.getFloat(c * shared + j) * shHidden[j];
                outRef[c] = residHost[t * dim + c] + shGate * shOut;
            }
            for (int slot = 0; slot < used; slot++) {
                int e = topIds[slot];
                double[] eh = new double[hidden];
                for (int j = 0; j < hidden; j++) {
                    double g = 0;
                    double u = 0;
                    int base = (e * hidden + j) * dim;
                    for (int k = 0; k < dim; k++) {
                        double x = normedHost[t * dim + k];
                        g += gateRef.getFloat(base + k) * x;
                        u += upRef.getFloat(base + k) * x;
                    }
                    eh[j] = (g / (1.0 + Math.exp(-g))) * u;
                }
                for (int c = 0; c < dim; c++) {
                    double dVal = 0;
                    int base = (e * dim + c) * hidden;
                    for (int j = 0; j < hidden; j++) dVal += downRef.getFloat(base + j) * eh[j];
                    outRef[c] += topW[slot] * dVal;
                }
            }
            for (int c = 0; c < dim; c++) {
                double got = ws.wrapXBatch.get(t * dim + c);
                assertTrue(
                        "Non-finite MoE output at token=" + t + " col=" + c + ": " + got,
                        Double.isFinite(got));
                double err = Math.abs(got - outRef[c]);
                if (err > maxAbs) maxAbs = err;
                if (Math.abs(outRef[c]) > maxRef) maxRef = Math.abs(outRef[c]);
            }
        }
        double rel = maxAbs / Math.max(1.0, maxRef);
        System.out.printf(
                "[FragmentExpertKernelsAccelTest] FULL_MOE_FFN active=%d/%d maxAbs=%.5f"
                        + " maxRef=%.3f rel=%.5f%n",
                active, batchSize, maxAbs, maxRef, rel);
        assertTrue("Full MoE FFN parity failed: rel=" + rel, rel < 2.0e-2);
    }
}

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
package org.beehive.jitllm.backend.tornado;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteOrder;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35Q8KvKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen4ExpIndexerKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsLayered;
import org.beehive.jitllm.backend.tornado.plan.ExecutionMode;
import org.beehive.jitllm.backend.tornado.plan.Qwen4ExpPlanProvider;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.FP32TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.IQ4_XSTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q8_0TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.golden.TupleInfo;
import org.beehive.jitllm.inference.Logits;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen35MoeTornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen35TornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.model.format.ChatFormat;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.model.qwen4exp.Qwen4Exp;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.runtime.backend.DeviceSplit;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.policy.StorageOptions;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.LongIndexedTensor;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.runtime.TornadoRuntimeProvider;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Class B hardware tests on physical GPU (Radeon AI PRO R9700) for PR 9:
 *
 * <ol>
 *   <li>Multi-tile {@link Qwen4ExpIndexerKernels#scoresBatchTile} + {@link
 *       Qwen4ExpIndexerKernels#selectBatchTile} parity against untiled selection across 128 query
 *       rows (2 tiles of 64 rows).
 *   <li>{@link Qwen35Q8KvKernels} batched dense/sparse prefill and split-KV decode attention parity
 *       against exact FP32 reference attention.
 *   <li>End-to-end 8-layer {@code qwen4exp} parity between FP16 KV and Q8_0 KV across dual R9700
 *       GPUs with 128-row batched prefill (2 indexer score tiles + sparse selection + decode).
 * </ol>
 */
public class Qwen4ExpLongContextKvAccelTest {

    private final Map<String, String> previous = new HashMap<>();

    @Before
    public void saveProperties() {
        assumeTrue("no TornadoVM device", TupleInfo.acceleratorPresent());
        for (String key :
                new String[] {
                    "use.tornadovm",
                    "jitllm.withPrefillDecode",
                    "jitllm.prefillBatchSize",
                    "jitllm.deviceSample",
                    StorageOptions.FP32_PROPERTY,
                    StorageOptions.Q8_0_PROPERTY,
                    DeviceSplit.DEVICES_PROPERTY,
                    DeviceSplit.TRANSPORT_PROPERTY
                }) {
            previous.put(key, System.getProperty(key));
        }
        System.setProperty("use.tornadovm", "true");
        System.setProperty("jitllm.deviceSample", "false");
    }

    @After
    public void restoreProperties() {
        previous.forEach(
                (k, v) -> {
                    if (v == null) {
                        System.clearProperty(k);
                    } else {
                        System.setProperty(k, v);
                    }
                });
    }

    @Test
    public void tiledIndexerMatchesUntiledReferenceAcrossTwoTiles() throws Exception {
        Random rng = new Random(42L);
        int rows = 128; // 2 tiles of 64 rows
        int tileRows = Qwen4ExpIndexerKernels.SCORE_TILE_ROWS;
        int heads = 4;
        int headDim = 64;
        int ratio = 4;
        int budget = 8;
        // Odd block count (like 262,145 at 1M context): 64 * 97 = 6,208, rounded up to 256-thread
        // workgroups (6,400) launches 192 extra threads with localRow >= 64 that must not write
        // past tiledScores on tile 0!
        int blocks = 97;
        int startPos = 40; // positions 40..167 -> complete blocks 10..42 > budget=8
        int kvDim = 512;
        int kvBlockSize = 16;
        int blocksPerSeq = 64;
        int blockCfg = kvBlockSize | (blocksPerSeq << 16);
        int blockStride = kvBlockSize * kvDim;

        FloatArray query = new FloatArray(rows * heads * headDim);
        FloatArray blockKeys = new FloatArray(blocks * headDim);
        for (int i = 0; i < query.getSize(); i++) {
            query.set(i, (float) (rng.nextGaussian() * 0.5));
        }
        for (int i = 0; i < blockKeys.getSize(); i++) {
            blockKeys.set(i, (float) (rng.nextGaussian() * 0.5));
        }
        IntArray blockTable = new IntArray(blocksPerSeq);
        for (int i = 0; i < blocksPerSeq; i++) {
            blockTable.set(i, i);
        }
        IntArray batchInfo = new IntArray(3);
        batchInfo.set(0, startPos);
        batchInfo.set(1, rows);
        batchInfo.set(2, 0);
        IntArray denseInfo = new IntArray(3);
        denseInfo.set(0, startPos);
        denseInfo.set(1, 0);
        denseInfo.set(2, 0);

        // Untiled GPU run.
        FloatArray untiledScores = new FloatArray(rows * blocks);
        IntArray untiledTable = new IntArray(rows * (budget + 1));
        IntArray untiledSelected = new IntArray(rows);
        KernelContext ctx0 = new KernelContext();
        TaskGraph g0 =
                new TaskGraph("untiled")
                        .transferToDevice(
                                DataTransferMode.FIRST_EXECUTION,
                                ctx0,
                                query,
                                blockKeys,
                                untiledScores,
                                batchInfo,
                                denseInfo,
                                blockTable,
                                untiledTable,
                                untiledSelected)
                        .task(
                                "scores",
                                Qwen4ExpIndexerKernels::scoresBatch,
                                ctx0,
                                query,
                                blockKeys,
                                untiledScores,
                                batchInfo,
                                denseInfo,
                                heads,
                                headDim,
                                ratio,
                                budget,
                                blocks,
                                0)
                        .task(
                                "select",
                                Qwen4ExpIndexerKernels::selectBatch,
                                ctx0,
                                untiledScores,
                                batchInfo,
                                denseInfo,
                                blockTable,
                                untiledTable,
                                untiledSelected,
                                ratio,
                                budget,
                                blocks,
                                0,
                                kvDim,
                                blockCfg,
                                blockStride)
                        .transferToHost(
                                DataTransferMode.EVERY_EXECUTION, untiledTable, untiledSelected);
        GridScheduler s0 = new GridScheduler();
        int paddedUntiledThreads = ((rows * blocks + 255) / 256) * 256;
        s0.addWorkerGrid(
                "untiled.scores", WorkerGridFactory.genericWorker(paddedUntiledThreads, 256));
        s0.addWorkerGrid(
                "untiled.select",
                WorkerGridFactory.genericWorker(
                        rows * Qwen4ExpIndexerKernels.LOCAL, Qwen4ExpIndexerKernels.LOCAL));
        try (TornadoExecutionPlan p0 = new TornadoExecutionPlan(g0.snapshot())) {
            p0.withGridScheduler(s0).execute();
        }

        // Tiled GPU run with score scratch sized strictly to tileRows * blocks (half the memory).
        FloatArray tiledScores = new FloatArray(tileRows * blocks);
        IntArray tiledTable = new IntArray(rows * (budget + 1));
        IntArray tiledSelected = new IntArray(rows);
        KernelContext ctx1 = new KernelContext();
        TaskGraph g1 =
                new TaskGraph("tiled")
                        .transferToDevice(
                                DataTransferMode.FIRST_EXECUTION,
                                ctx1,
                                query,
                                blockKeys,
                                tiledScores,
                                batchInfo,
                                denseInfo,
                                blockTable,
                                tiledTable,
                                tiledSelected);
        GridScheduler s1 = new GridScheduler();
        // Pad launch grid to 256-thread workgroups (matching Qwen4ExpTasks.elementwise(128)
        // rounding)
        // so odd block counts launch threads past tileRows * blocks and verify the localRow guard.
        int paddedTileThreads = ((tileRows * blocks + 255) / 256) * 256;
        for (int t = 0; t < rows / tileRows; t++) {
            int rowBase = t * tileRows;
            g1.task(
                            "scores_t" + t,
                            Qwen4ExpIndexerKernels::scoresBatchTile,
                            ctx1,
                            query,
                            blockKeys,
                            tiledScores,
                            batchInfo,
                            denseInfo,
                            heads,
                            headDim,
                            ratio,
                            budget,
                            blocks,
                            0,
                            rowBase)
                    .task(
                            "select_t" + t,
                            Qwen4ExpIndexerKernels::selectBatchTile,
                            ctx1,
                            tiledScores,
                            batchInfo,
                            denseInfo,
                            blockTable,
                            tiledTable,
                            tiledSelected,
                            ratio,
                            budget,
                            blocks,
                            0,
                            kvDim,
                            blockCfg,
                            blockStride,
                            rowBase);
            s1.addWorkerGrid(
                    "tiled.scores_t" + t, WorkerGridFactory.genericWorker(paddedTileThreads, 256));
            s1.addWorkerGrid(
                    "tiled.select_t" + t,
                    WorkerGridFactory.genericWorker(
                            tileRows * Qwen4ExpIndexerKernels.LOCAL, Qwen4ExpIndexerKernels.LOCAL));
        }
        g1.transferToHost(DataTransferMode.EVERY_EXECUTION, tiledTable, tiledSelected);
        try (TornadoExecutionPlan p1 = new TornadoExecutionPlan(g1.snapshot())) {
            p1.withGridScheduler(s1).execute();
        }

        assertArrayEquals(untiledSelected.toHeapArray(), tiledSelected.toHeapArray());
        assertArrayEquals(untiledTable.toHeapArray(), tiledTable.toHeapArray());
        System.out.println(
                "[qwen4exp-1m] tiled indexer (128 rows = 2x64 tiles): exact bit-for-bit match");
    }

    @Test
    public void q8KvKernelsMatchFp32ReferenceOnGpu() throws Exception {
        assumeTrue(
                "Q8_0 KV unsupported on current backend",
                new Qwen4ExpPlanProvider()
                        .q8_0KeyValueUnsupported(
                                new Fp16KeyValueSupport.Combination(
                                        "qwen4exp",
                                        DataType.Q8_0,
                                        ExecutionMode.BATCH_PREFILL_DECODE,
                                        TornadoDevices.current().backend(),
                                        false,
                                        TensorCoreSupport.isTensorCoreCapableBackend(),
                                        Fp16KeyValueSupport.nvidiaDevice()))
                        .isEmpty());
        Random rng = new Random(77L);
        int batch = 48;
        int nHeads = 4;
        int kvHeads = 2;
        int headSize = 256;
        int kvDim = kvHeads * headSize;
        int kvMul = nHeads / kvHeads;
        int blockSize = 16;
        int blocksPerSeq = 8;
        int blockCfg = blockSize | (blocksPerSeq << 16);
        int blockStride = blockSize * kvDim;
        int splits = 8;

        FloatArray qBatch = new FloatArray(batch * nHeads * headSize);
        FloatArray kBatch = new FloatArray(batch * kvDim);
        FloatArray vBatch = new FloatArray(batch * kvDim);
        for (int i = 0; i < qBatch.getSize(); i++) {
            qBatch.set(i, (float) (rng.nextGaussian() * 0.25));
        }
        for (int i = 0; i < kBatch.getSize(); i++) {
            kBatch.set(i, (float) (rng.nextGaussian() * 0.25));
            vBatch.set(i, (float) (rng.nextGaussian() * 0.25));
        }

        // Extra single token at position = batch.
        FloatArray qTok = new FloatArray(nHeads * headSize);
        FloatArray kTok = new FloatArray(kvDim);
        FloatArray vTok = new FloatArray(kvDim);
        for (int i = 0; i < qTok.getSize(); i++) {
            qTok.set(i, (float) (rng.nextGaussian() * 0.25));
        }
        for (int i = 0; i < kvDim; i++) {
            kTok.set(i, (float) (rng.nextGaussian() * 0.25));
            vTok.set(i, (float) (rng.nextGaussian() * 0.25));
        }

        int kvBytes = blocksPerSeq * blockSize * (kvDim / 32) * 34;
        ByteArray keyCacheQ8 = new ByteArray(kvBytes);
        ByteArray valueCacheQ8 = new ByteArray(kvBytes);
        IntArray blockTable = new IntArray(blocksPerSeq);
        for (int i = 0; i < blocksPerSeq; i++) {
            blockTable.set(i, i);
        }
        IntArray batchInfo = new IntArray(3);
        batchInfo.set(0, 0);
        batchInfo.set(1, batch);
        batchInfo.set(2, 0);
        IntArray posHolder = new IntArray(2);
        posHolder.set(0, batch);
        posHolder.set(1, 0);

        FloatArray outBatch = new FloatArray(batch * nHeads * headSize);
        FloatArray attSplit = new FloatArray(nHeads * splits * (headSize + 2));
        FloatArray outTok = new FloatArray(nHeads * headSize);

        KernelContext ctx = new KernelContext();
        TaskGraph graph =
                new TaskGraph("q8kv")
                        .transferToDevice(
                                DataTransferMode.FIRST_EXECUTION,
                                ctx,
                                batchInfo,
                                posHolder,
                                qBatch,
                                kBatch,
                                vBatch,
                                qTok,
                                kTok,
                                vTok,
                                keyCacheQ8,
                                valueCacheQ8,
                                blockTable,
                                outBatch,
                                attSplit,
                                outTok)
                        .task(
                                "append_batch",
                                Qwen35Q8KvKernels::appendKeyValueBatchQ8_0Paged,
                                ctx,
                                batchInfo,
                                kBatch,
                                vBatch,
                                keyCacheQ8,
                                valueCacheQ8,
                                blockTable,
                                kvDim,
                                0,
                                blockCfg,
                                blockStride)
                        .task(
                                "attn_batch",
                                Qwen35Q8KvKernels::attentionBatchDenseQ8_0Paged,
                                ctx,
                                batchInfo,
                                qBatch,
                                keyCacheQ8,
                                valueCacheQ8,
                                outBatch,
                                nHeads,
                                headSize,
                                kvDim,
                                kvMul,
                                0,
                                blockTable,
                                blockCfg,
                                blockStride)
                        .task(
                                "append_tok",
                                Qwen35Q8KvKernels::appendKeyValueQ8_0Paged,
                                ctx,
                                posHolder,
                                kTok,
                                vTok,
                                keyCacheQ8,
                                valueCacheQ8,
                                blockTable,
                                kvDim,
                                0,
                                blockCfg,
                                blockStride)
                        .task(
                                "attn_tok",
                                Qwen35Q8KvKernels::attentionDecodeSplitKVQ8_0PagedWarp,
                                ctx,
                                qTok,
                                keyCacheQ8,
                                valueCacheQ8,
                                attSplit,
                                nHeads,
                                headSize,
                                kvDim,
                                kvMul,
                                posHolder,
                                0,
                                blockTable,
                                blockCfg,
                                blockStride,
                                splits)
                        .task(
                                "attn_combine",
                                TransformerComputeKernelsLayered::combineSplitKVAttention,
                                ctx,
                                attSplit,
                                outTok,
                                nHeads,
                                headSize,
                                splits)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, outBatch, outTok);

        GridScheduler sched = new GridScheduler();
        sched.addWorkerGrid(
                "q8kv.append_batch",
                WorkerGridFactory.genericWorker(batch * (kvDim / 32) * 32, 32));
        sched.addWorkerGrid(
                "q8kv.attn_batch", WorkerGridFactory.genericWorker(batch * nHeads * 32, 32));
        sched.addWorkerGrid(
                "q8kv.append_tok", WorkerGridFactory.genericWorker((kvDim / 32) * 32, 32));
        sched.addWorkerGrid(
                "q8kv.attn_tok", WorkerGridFactory.genericWorker(nHeads * splits * 32, 32));
        sched.addWorkerGrid(
                "q8kv.attn_combine", WorkerGridFactory.createAttentionWorker(nHeads, headSize));
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(sched).execute();
        }

        // Compare batched causal attention vs exact FP32 CPU reference.
        double batchMaxAbs = 0;
        double batchMaxRef = 0;
        float invSqrt = (float) (1.0 / Math.sqrt(headSize));
        for (int r = 0; r < batch; r++) {
            for (int h = 0; h < nHeads; h++) {
                int kvH = h / kvMul;
                double[] scores = new double[r + 1];
                double maxS = Double.NEGATIVE_INFINITY;
                for (int p = 0; p <= r; p++) {
                    double dot = 0;
                    for (int d = 0; d < headSize; d++) {
                        dot +=
                                qBatch.get((r * nHeads + h) * headSize + d)
                                        * kBatch.get(p * kvDim + kvH * headSize + d);
                    }
                    scores[p] = dot * invSqrt;
                    maxS = Math.max(maxS, scores[p]);
                }
                double sum = 0;
                for (int p = 0; p <= r; p++) {
                    scores[p] = Math.exp(scores[p] - maxS);
                    sum += scores[p];
                }
                for (int d = 0; d < headSize; d++) {
                    double ref = 0;
                    for (int p = 0; p <= r; p++) {
                        ref += (scores[p] / sum) * vBatch.get(p * kvDim + kvH * headSize + d);
                    }
                    float got = outBatch.get((r * nHeads + h) * headSize + d);
                    assertTrue("non-finite batch output", Float.isFinite(got));
                    batchMaxAbs = Math.max(batchMaxAbs, Math.abs(got - ref));
                    batchMaxRef = Math.max(batchMaxRef, Math.abs(ref));
                }
            }
        }
        double batchRel = batchMaxAbs / batchMaxRef;
        System.out.printf("[qwen4exp-1m] Q8_0 KV batched dense attention rel=%.5f%n", batchRel);
        assertTrue("Q8_0 batched attention rel=" + batchRel, batchRel < 0.025);

        // Compare decode split-KV attention (positions 0..batch) vs exact FP32 CPU reference.
        double tokMaxAbs = 0;
        double tokMaxRef = 0;
        for (int h = 0; h < nHeads; h++) {
            int kvH = h / kvMul;
            double[] scores = new double[batch + 1];
            double maxS = Double.NEGATIVE_INFINITY;
            for (int p = 0; p <= batch; p++) {
                double dot = 0;
                for (int d = 0; d < headSize; d++) {
                    float kv =
                            p < batch
                                    ? kBatch.get(p * kvDim + kvH * headSize + d)
                                    : kTok.get(kvH * headSize + d);
                    dot += qTok.get(h * headSize + d) * kv;
                }
                scores[p] = dot * invSqrt;
                maxS = Math.max(maxS, scores[p]);
            }
            double sum = 0;
            for (int p = 0; p <= batch; p++) {
                scores[p] = Math.exp(scores[p] - maxS);
                sum += scores[p];
            }
            for (int d = 0; d < headSize; d++) {
                double ref = 0;
                for (int p = 0; p <= batch; p++) {
                    float vv =
                            p < batch
                                    ? vBatch.get(p * kvDim + kvH * headSize + d)
                                    : vTok.get(kvH * headSize + d);
                    ref += (scores[p] / sum) * vv;
                }
                float got = outTok.get(h * headSize + d);
                assertTrue("non-finite decode output", Float.isFinite(got));
                tokMaxAbs = Math.max(tokMaxAbs, Math.abs(got - ref));
                tokMaxRef = Math.max(tokMaxRef, Math.abs(ref));
            }
        }
        double tokRel = tokMaxAbs / tokMaxRef;
        System.out.printf("[qwen4exp-1m] Q8_0 KV split-KV decode attention rel=%.5f%n", tokRel);
        assertTrue("Q8_0 decode attention rel=" + tokRel, tokRel < 0.025);
    }

    @Test
    public void qwen4ExpQ8KvEndToEndMatchesFp16OnDualGpuWithTiledIndexer() {
        Qwen4Exp model = buildSyntheticModel(909L);
        assumeTrue(
                "Q8_0 KV unsupported on current backend",
                new Qwen4ExpPlanProvider()
                        .q8_0KeyValueUnsupported(
                                new Fp16KeyValueSupport.Combination(
                                        "qwen4exp",
                                        DataType.Q8_0,
                                        ExecutionMode.BATCH_PREFILL_DECODE,
                                        TornadoDevices.current().backend(),
                                        false,
                                        TensorCoreSupport.isTensorCoreCapableBackend(),
                                        Fp16KeyValueSupport.nvidiaDevice()))
                        .isEmpty());
        var unsupported = BatchPrefillSupport.unsupportedOnCurrentDevice(model);
        assumeTrue(
                "qwen4exp batch prefill unsupported on current device: " + unsupported.orElse(""),
                unsupported.isEmpty());
        int batch = 128; // 2 tiles of 64 rows in Qwen4ExpFrame.appendSparseAttention!
        int[] prompt = new int[140];
        for (int i = 0; i < prompt.length; i++) {
            prompt[i] = (i * 19 + 7) % 256;
        }
        int[] decodeTokens = {13, 41, 79, 113};

        int count = TornadoRuntimeProvider.getTornadoRuntime().getBackend(0).getNumDevices();
        String devices = count >= 2 ? "0:0,0:1" : "0:0,0:0";
        System.setProperty("jitllm.withPrefillDecode", "true");
        System.setProperty("jitllm.prefillBatchSize", String.valueOf(batch));
        System.setProperty(DeviceSplit.DEVICES_PROPERTY, devices);
        System.setProperty(DeviceSplit.TRANSPORT_PROPERTY, "host");

        float[][] fp16Logits =
                runModel(model, StorageOptions.fp16(), batch, prompt, decodeTokens, "FP16");
        float[][] q8Logits =
                runModel(model, StorageOptions.q8_0(), batch, prompt, decodeTokens, "Q8_0");

        for (int s = 0; s < decodeTokens.length; s++) {
            double maxAbs = 0;
            double maxRef = 0;
            for (int i = 0; i < fp16Logits[s].length; i++) {
                assertTrue(Float.isFinite(fp16Logits[s][i]));
                assertTrue(Float.isFinite(q8Logits[s][i]));
                maxAbs = Math.max(maxAbs, Math.abs(fp16Logits[s][i] - q8Logits[s][i]));
                maxRef = Math.max(maxRef, Math.abs(fp16Logits[s][i]));
            }
            double rel = maxAbs / maxRef;
            System.out.printf(
                    "[qwen4exp-1m] end-to-end (%s) Q8_0 vs FP16 KV decode step %d maxAbs=%.6e rel=%.6f%n",
                    devices, s, maxAbs, rel);
            assertTrue("Q8_0 KV must genuinely quantize (maxAbs > 0)", maxAbs > 0.0);
            assertTrue("decode step " + s + " rel=" + rel, rel < 0.03);
        }
    }

    private static float[][] runModel(
            Qwen4Exp model,
            StorageOptions storage,
            int batch,
            int[] prompt,
            int[] decodeTokens,
            String expectedKvLabel) {
        State state =
                State.withStorageOptions(
                        storage,
                        () -> State.withPrefillBatchSize(batch, () -> model.createNewState(batch)));
        assertEquals(storage.usesQ8_0KeyValueCache(), state.usesQ8_0KeyValueCache());
        if (storage.usesQ8_0KeyValueCache()) {
            assertNotNull(state.workspace.wrapKeyCacheQ8PerLayer);
            assertNull(state.workspace.wrapKeyCacheFP16);
        }
        state.resolveExecutionPolicy(ExecutionPolicy.fromSystemProperties());
        TornadoVMMasterPlan plan = TornadoVMMasterPlan.initializeTornadoVMPlan(state, model);
        try {
            assertEquals(expectedKvLabel, plan.executionInfo().kvCache());
            plan.forceCopyInReadOnlyData();
            plan.resetSequenceState();
            BatchPrefillDecodePlan batched = (BatchPrefillDecodePlan) plan;
            TornadoBatchPrefillPass.batchPrefillAll(
                    model, state, prompt, 0, prompt.length, batch, batched);
            float[][] out = new float[decodeTokens.length][];
            for (int s = 0; s < decodeTokens.length; s++) {
                Logits logits =
                        TornadoBatchPrefillPass.decode(
                                model, state, decodeTokens[s], prompt.length + s, batched);
                out[s] = new float[logits.size()];
                for (int i = 0; i < out[s].length; i++) {
                    out[s][i] = logits.get(i);
                }
            }
            return out;
        } finally {
            plan.freeTornadoExecutionPlan();
        }
    }

    private static Qwen4Exp buildSyntheticModel(long seed) {
        int dim = 256;
        int hidden = 256;
        int shared = 256;
        int vocab = 256;
        int layers = 8;
        int fullInterval = 4;
        int heads = 2;
        int kvHeads = 1;
        int headDim = 256;
        int ropeDim = 64;
        int ssmConv = 4;
        int ssmState = 64;
        int ssmGroups = 4;
        int ssmRank = 4;
        int ssmInner = 256;
        int expertsCount = 64;
        int used = 4;
        int hc = 4;
        int lowRank = 64;
        int idxHeads = 4;
        int idxHeadDim = 64;
        int idxTopK = 32;
        int ratio = 4;
        int context = 256;

        Random rng = new Random(seed);
        Qwen35Configuration cfg =
                new Qwen35Configuration(
                                "Q8_0",
                                dim,
                                hidden,
                                layers,
                                0,
                                heads,
                                kvHeads,
                                headDim,
                                headDim,
                                fullInterval,
                                ssmConv,
                                ssmState,
                                ssmGroups,
                                ssmRank,
                                ssmInner,
                                ropeDim,
                                vocab,
                                context,
                                context,
                                1e-6f,
                                10000f)
                        .withDenseAttentionLimit(idxTopK);
        Qwen35Experts experts = new Qwen35Experts(expertsCount, used, hidden, shared);
        int[] ratios = new int[layers];
        for (int l = 0; l < layers; l++) {
            ratios[l] = cfg.isRecurrentLayer(l) ? 0 : ratio;
        }
        int pleHeadDim = 64;
        int pleEmbDim = 4 * pleHeadDim;
        Qwen4ExpHyperparameters hp =
                new Qwen4ExpHyperparameters(
                        hc,
                        lowRank,
                        idxHeads,
                        idxHeadDim,
                        idxTopK,
                        ratios,
                        1,
                        3,
                        2,
                        4,
                        0,
                        pleHeadDim,
                        new long[] {13L, 29L, 47L},
                        new long[] {0L, 64L, 128L, 192L},
                        new long[] {64L, 64L, 64L, 64L});

        int hcDim = hc * dim;
        int qDim = heads * headDim;
        int kvDim = kvHeads * headDim;
        int convDim = cfg.deltaNetConvDim();
        int valueDim = cfg.deltaNetValueDim();

        TornadoTensor tokenEmb = randomQ8(rng, vocab, dim, 0.08f);
        TornadoTensor wcls = randomQ8(rng, vocab, dim, 0.05f);
        TornadoTensor dummyNorm = onesF32(dim);

        float[] re = new float[context * (ropeDim / 2)];
        float[] im = new float[context * (ropeDim / 2)];
        for (int p = 0; p < context; p++) {
            for (int i = 0; i < ropeDim / 2; i++) {
                double ang = p * Math.pow(10000.0, -(2.0 * i) / ropeDim);
                re[p * (ropeDim / 2) + i] = (float) Math.cos(ang);
                im[p * (ropeDim / 2) + i] = (float) Math.sin(ang);
            }
        }
        TornadoTensor freqRe = f32Tensor(re, Shape.of(context, ropeDim / 2));
        TornadoTensor freqIm = f32Tensor(im, Shape.of(context, ropeDim / 2));

        TornadoTensor[] empty = new TornadoTensor[layers];
        TornadoTensor[] wq = new TornadoTensor[layers];
        TornadoTensor[] wk = new TornadoTensor[layers];
        TornadoTensor[] wv = new TornadoTensor[layers];
        TornadoTensor[] wo = new TornadoTensor[layers];
        TornadoTensor[] attnQNorm = new TornadoTensor[layers];
        TornadoTensor[] attnKNorm = new TornadoTensor[layers];
        TornadoTensor[] ssmQkv = new TornadoTensor[layers];
        TornadoTensor[] ssmGate = new TornadoTensor[layers];
        TornadoTensor[] ssmConv1d = new TornadoTensor[layers];
        TornadoTensor[] ssmAlpha = new TornadoTensor[layers];
        TornadoTensor[] ssmBeta = new TornadoTensor[layers];
        TornadoTensor[] ssmDtBias = new TornadoTensor[layers];
        TornadoTensor[] ssmA = new TornadoTensor[layers];
        TornadoTensor[] ssmNorm = new TornadoTensor[layers];
        TornadoTensor[] ssmOut = new TornadoTensor[layers];
        TornadoTensor[] router = new TornadoTensor[layers];
        TornadoTensor[] gateExps = new TornadoTensor[layers];
        TornadoTensor[] upExps = new TornadoTensor[layers];
        TornadoTensor[] downExps = new TornadoTensor[layers];
        TornadoTensor[] shGate = new TornadoTensor[layers];
        TornadoTensor[] shUp = new TornadoTensor[layers];
        TornadoTensor[] shDown = new TornadoTensor[layers];
        TornadoTensor[] shExpertGate = new TornadoTensor[layers];
        Qwen4ExpTornadoWeights.HyperConnection[] hcAttn =
                new Qwen4ExpTornadoWeights.HyperConnection[layers];
        Qwen4ExpTornadoWeights.HyperConnection[] hcFfn =
                new Qwen4ExpTornadoWeights.HyperConnection[layers];
        Qwen4ExpTornadoWeights.Indexer[] indexers = new Qwen4ExpTornadoWeights.Indexer[layers];

        for (int l = 0; l < layers; l++) {
            if (cfg.isRecurrentLayer(l)) {
                ssmQkv[l] = randomQ8(rng, convDim, dim, 0.04f);
                ssmGate[l] = randomQ8(rng, valueDim, dim, 0.04f);
                ssmConv1d[l] = randomF32(rng, convDim * ssmConv, 0.05f, Shape.of(convDim, ssmConv));
                ssmAlpha[l] = randomQ8(rng, ssmRank, dim, 0.04f);
                ssmBeta[l] = randomQ8(rng, ssmRank, dim, 0.04f);
                ssmDtBias[l] = randomF32(rng, ssmRank, 0.1f, Shape.of(ssmRank));
                float[] a = new float[ssmRank];
                for (int i = 0; i < ssmRank; i++) {
                    a[i] = -0.5f - 0.1f * i;
                }
                ssmA[l] = f32Tensor(a, Shape.of(ssmRank));
                ssmNorm[l] = onesF32(cfg.headValueDim());
                ssmOut[l] = randomQ8(rng, dim, valueDim, 0.04f);
            } else {
                wq[l] = randomQ8(rng, 2 * qDim, dim, 0.20f);
                wk[l] = randomQ8(rng, kvDim, dim, 0.20f);
                wv[l] = randomQ8(rng, kvDim, dim, 0.20f);
                wo[l] = randomQ8(rng, dim, qDim, 0.20f);
                attnQNorm[l] = onesF32(headDim);
                attnKNorm[l] = onesF32(headDim);
                indexers[l] =
                        new Qwen4ExpTornadoWeights.Indexer(
                                randomF32(
                                        rng,
                                        idxHeads * idxHeadDim * dim,
                                        0.04f,
                                        Shape.of(idxHeads * idxHeadDim, dim)),
                                randomF32(rng, idxHeadDim * dim, 0.04f, Shape.of(idxHeadDim, dim)),
                                onesF32(idxHeadDim),
                                onesF32(idxHeadDim));
            }
            router[l] = randomF32(rng, expertsCount * dim, 0.05f, Shape.of(expertsCount, dim));
            gateExps[l] = randomIq4Xs(rng, expertsCount, hidden, dim);
            upExps[l] = randomIq4Xs(rng, expertsCount, hidden, dim);
            downExps[l] = randomIq4Xs(rng, expertsCount, dim, hidden);
            shGate[l] = randomQ8(rng, shared, dim, 0.04f);
            shUp[l] = randomQ8(rng, shared, dim, 0.04f);
            shDown[l] = randomQ8(rng, dim, shared, 0.04f);
            shExpertGate[l] = randomF32(rng, dim, 0.04f, Shape.of(dim));
            hcAttn[l] =
                    new Qwen4ExpTornadoWeights.HyperConnection(
                            onesF32(hcDim),
                            randomQ8(rng, lowRank, hcDim, 0.04f),
                            randomQ8(rng, hcDim, lowRank, 0.04f),
                            randomQ8(rng, hc, hcDim, 0.04f));
            hcFfn[l] =
                    new Qwen4ExpTornadoWeights.HyperConnection(
                            onesF32(hcDim),
                            randomQ8(rng, lowRank, hcDim, 0.04f),
                            randomQ8(rng, hcDim, lowRank, 0.04f),
                            randomQ8(rng, hc, hcDim, 0.04f));
        }

        Qwen4ExpTornadoWeights.HyperConnection hcHead =
                new Qwen4ExpTornadoWeights.HyperConnection(
                        onesF32(hcDim),
                        randomQ8(rng, lowRank, hcDim, 0.04f),
                        randomQ8(rng, hcDim, lowRank, 0.04f),
                        null);

        MemorySegment pleSeg = Arena.ofAuto().allocate(256L * pleHeadDim * Float.BYTES);
        for (int i = 0; i < 256 * pleHeadDim; i++) {
            pleSeg.setAtIndex(
                    java.lang.foreign.ValueLayout.JAVA_FLOAT.withOrder(ByteOrder.LITTLE_ENDIAN),
                    i,
                    (float) (rng.nextGaussian() * 0.05));
        }
        Qwen4ExpTornadoWeights.Ple ple =
                new Qwen4ExpTornadoWeights.Ple(
                        randomQ8(rng, hcDim, pleEmbDim, 0.04f),
                        randomQ8(rng, dim, pleEmbDim, 0.04f),
                        onesF32(hcDim),
                        onesF32(hcDim),
                        onesF32(hcDim),
                        randomF32(rng, hcDim * 4, 0.05f, Shape.of(hcDim, 4)),
                        new LongIndexedTensor(pleSeg, DataType.F32),
                        1.0f);

        Qwen35TornadoWeights trunk =
                new Qwen35TornadoWeights(
                        layers,
                        tokenEmb,
                        empty,
                        empty,
                        empty,
                        empty,
                        empty,
                        dummyNorm,
                        wcls,
                        freqRe,
                        freqIm,
                        wq,
                        wk,
                        wv,
                        wo,
                        attnQNorm,
                        attnKNorm,
                        ssmQkv,
                        ssmGate,
                        ssmConv1d,
                        ssmAlpha,
                        ssmBeta,
                        ssmDtBias,
                        ssmA,
                        ssmNorm,
                        ssmOut,
                        DataType.Q8_0);
        Qwen35ExpertWeights<TornadoTensor> expWeights =
                new Qwen35ExpertWeights<>(
                        router, gateExps, upExps, downExps, shGate, shUp, shDown, shExpertGate);
        Qwen35MoeTornadoWeights moe = new Qwen35MoeTornadoWeights(trunk, expWeights);
        Qwen4ExpTornadoWeights weights =
                new Qwen4ExpTornadoWeights(moe, hcAttn, hcFfn, hcHead, indexers, ple, 0L);

        ChatFormat format =
                new ChatFormat() {
                    @Override
                    public List<Integer> encodeHeader(Message message) {
                        return List.of();
                    }

                    @Override
                    public List<Integer> encodeMessage(Message message) {
                        return List.of();
                    }

                    @Override
                    public int getBeginOfText() {
                        return 1;
                    }

                    @Override
                    public Set<Integer> getStopTokens() {
                        return Set.of(2);
                    }
                };
        return new Qwen4Exp(cfg, experts, hp, null, weights, format);
    }

    private static TornadoTensor onesF32(int n) {
        FloatArray a = new FloatArray(n);
        for (int i = 0; i < n; i++) {
            a.set(i, 1.0f);
        }
        return new FP32TornadoTensor(a, Shape.of(n));
    }

    private static TornadoTensor f32Tensor(float[] values, Shape shape) {
        FloatArray a = new FloatArray(values.length);
        for (int i = 0; i < values.length; i++) {
            a.set(i, values[i]);
        }
        return new FP32TornadoTensor(a, shape);
    }

    private static TornadoTensor randomF32(Random rng, int n, float scale, Shape shape) {
        FloatArray a = new FloatArray(n);
        for (int i = 0; i < n; i++) {
            a.set(i, (float) (rng.nextGaussian() * scale));
        }
        return new FP32TornadoTensor(a, shape);
    }

    private static TornadoTensor randomQ8(Random rng, int rows, int cols, float scale) {
        int blocks = rows * (cols / 32);
        ByteArray bytes = new ByteArray(blocks * 34);
        for (int b = 0; b < blocks; b++) {
            int off = b * 34;
            short d = Float.floatToFloat16(scale / 64f);
            bytes.set(off, (byte) (d & 0xFF));
            bytes.set(off + 1, (byte) ((d >>> 8) & 0xFF));
            for (int i = 0; i < 32; i++) {
                bytes.set(off + 2 + i, (byte) (rng.nextInt(127) - 63));
            }
        }
        return new Q8_0TornadoTensor(bytes, Shape.of(rows, cols));
    }

    private static TornadoTensor randomIq4Xs(Random rng, int experts, int rows, int cols) {
        int blocks = experts * rows * (cols / 256);
        ByteArray bytes = new ByteArray(blocks * 136);
        short d = (short) ((4 << 10) | 0x100);
        for (int b = 0; b < blocks; b++) {
            int off = b * 136;
            bytes.set(off, (byte) (d & 0xFF));
            bytes.set(off + 1, (byte) ((d >>> 8) & 0xFF));
            bytes.set(off + 2, (byte) rng.nextInt(256));
            bytes.set(off + 3, (byte) rng.nextInt(256));
            for (int i = 4; i < 8; i++) {
                bytes.set(off + i, (byte) ((rng.nextInt(4) + 1) | ((rng.nextInt(4) + 1) << 4)));
            }
            for (int i = 8; i < 136; i++) {
                bytes.set(off + i, (byte) rng.nextInt(256));
            }
        }
        return new IQ4_XSTornadoTensor(bytes, Shape.of(experts, rows, cols));
    }
}

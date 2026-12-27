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
package org.beehive.jitllm.backend.tornado.layers;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;

import org.beehive.jitllm.backend.tornado.kernels.FragmentExpertKernels;
import org.beehive.jitllm.backend.tornado.scheduling.BatchPrefillGemmPolicy;
import org.beehive.jitllm.backend.tornado.tensor.FP32TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.IQ4_XSTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q4_KTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q6_KTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q8_0TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.inference.state.Qwen35MoeState;
import org.beehive.jitllm.inference.state.Qwen35State;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.junit.Test;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * Class A tests for {@link FragmentExpertKernels} dispatch and {@link Qwen35MoeBatchFeedForward}'s
 * portable 16x16x16 matrix-fragment path (including mixed gate/up quantizations such as Q4_K + Q6_K
 * and IQ4_XS + Q8_0).
 */
public class FragmentExpertDispatchTest {

    @Test
    public void fragmentExpertKernelsSupportAndDepthChecks() {
        assertTrue(FragmentExpertKernels.supports(DataType.Q8_0));
        assertTrue(FragmentExpertKernels.supports(DataType.Q4_0));
        assertTrue(FragmentExpertKernels.supports(DataType.Q4_1));
        assertTrue(FragmentExpertKernels.supports(DataType.IQ4_XS));
        assertTrue(FragmentExpertKernels.supports(DataType.Q4_K));
        assertTrue(FragmentExpertKernels.supports(DataType.Q5_K));
        assertTrue(FragmentExpertKernels.supports(DataType.Q6_K));
        assertFalse(FragmentExpertKernels.supports(DataType.F32));

        assertTrue(FragmentExpertKernels.fits(DataType.Q8_0, 32));
        assertTrue(FragmentExpertKernels.fits(DataType.Q4_0, 64));
        assertTrue(FragmentExpertKernels.fits(DataType.Q4_1, 64));
        assertFalse(FragmentExpertKernels.fits(DataType.IQ4_XS, 128));
        assertTrue(FragmentExpertKernels.fits(DataType.IQ4_XS, 256));
        assertTrue(FragmentExpertKernels.fits(DataType.Q4_K, 512));
        assertTrue(FragmentExpertKernels.fits(DataType.Q5_K, 2048));
        assertTrue(FragmentExpertKernels.fits(DataType.Q6_K, 2048));
    }

    @Test
    public void fragmentFeedForwardBuildsGraphAndGridsForMixedQuantExperts() {
        int dim = 256;
        int hidden = 256;
        int shared = 256;
        int expertsCount = 64;
        int used = 4;
        int batchSize = 64;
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
        TornadoWorkspace ws = state.workspace;
        // Non-fragment states must not allocate wrapMoeHalvesBatch or wrapMoeSharedTilesBatch
        // eagerly.
        assertNull(ws.wrapMoeHalvesBatch);
        assertNull(ws.wrapMoeSharedTilesBatch);

        TornadoTensor router =
                new FP32TornadoTensor(
                        new FloatArray(expertsCount * dim), Shape.of(expertsCount, dim));
        TornadoTensor sharedGateIn = new FP32TornadoTensor(new FloatArray(dim), Shape.of(dim));
        // Mixed gate (Q4_K) + up (Q6_K) + down (IQ4_XS) + Q8_0 shared expert.
        TornadoTensor gateExps =
                new Q4_KTornadoTensor(
                        new ByteArray(expertsCount * hidden * 144),
                        Shape.of(expertsCount, hidden, dim));
        TornadoTensor upExps =
                new Q6_KTornadoTensor(
                        new ByteArray(expertsCount * hidden * 210),
                        Shape.of(expertsCount, hidden, dim));
        TornadoTensor downExps =
                new IQ4_XSTornadoTensor(
                        new ByteArray(expertsCount * dim * 136),
                        Shape.of(expertsCount, dim, hidden));
        TornadoTensor sharedW =
                new Q8_0TornadoTensor(
                        new ByteArray(shared * (dim / 32) * 34), Shape.of(shared, dim));
        Qwen35ExpertWeights<TornadoTensor> weights =
                new Qwen35ExpertWeights<>(
                        new TornadoTensor[] {router},
                        new TornadoTensor[] {gateExps},
                        new TornadoTensor[] {upExps},
                        new TornadoTensor[] {downExps},
                        new TornadoTensor[] {sharedW},
                        new TornadoTensor[] {sharedW},
                        new TornadoTensor[] {sharedW},
                        new TornadoTensor[] {sharedGateIn});

        Qwen35MoeBatchFeedForward ff =
                new Qwen35MoeBatchFeedForward(ws, experts, weights, dim, batchSize, false, true);
        assertFalse(ff.readsInt8Activation());
        assertNotNull(ws.wrapMoeHalvesBatch);
        assertNotNull(ws.wrapMoeSharedTilesBatch);

        TaskGraph graph = new TaskGraph("batchLayer_0");
        KernelContext ctx = new KernelContext();
        ff.appendTasks(graph, ctx, 0);

        GridScheduler scheduler = new GridScheduler();
        ff.addWorkerGrids(scheduler, "batchLayer_0.", 0);
        for (String task :
                new String[] {
                    "moe_router",
                    "moe_shared_gate_input",
                    "moe_topk",
                    "moe_group",
                    "moe_gate",
                    "moe_up",
                    "moe_swiglu",
                    "moe_down",
                    "moe_shared_gate",
                    "moe_shared_up",
                    "moe_shared_swiglu",
                    "moe_shared_down",
                    "moe_combine"
                }) {
            assertNotNull("Missing worker grid for " + task, scheduler.get("batchLayer_0." + task));
        }
    }

    @Test
    public void fragmentFeedForwardHandlesWiderHiddenSharesNarrowScratchAndSkipsMissingFp16() {
        int dim = 256;
        int hidden = 512; // wider than dim: wrapMoeOutBatch must hold assignments * hidden
        int shared = 256;
        int expertsCount = 64;
        int used = 4;
        int primaryBatch = 256;
        int narrowBatch = 128;
        Qwen35Configuration cfg =
                new Qwen35Configuration(
                        "Q8_0", dim, hidden, 4, 0, 4, 2, 128, 128, 4, 4, 128, 4, 4, 512, 64, 256,
                        256, 256, 1e-6f, 10000f);
        Qwen35Experts experts = new Qwen35Experts(expertsCount, used, hidden, shared);
        Qwen35MoeState state =
                State.withPrefillBatchSize(
                        primaryBatch,
                        () ->
                                Qwen35State.withDeviceArrays(
                                        true,
                                        () -> new Qwen35MoeState(cfg, experts, primaryBatch)));
        TornadoWorkspace ws = state.workspace;
        assertTrue(ws.wrapMoeOutBatch.getSize() >= primaryBatch * used * hidden);

        TornadoTensor router =
                new FP32TornadoTensor(
                        new FloatArray(expertsCount * dim), Shape.of(expertsCount, dim));
        TornadoTensor sharedGateIn = new FP32TornadoTensor(new FloatArray(dim), Shape.of(dim));
        TornadoTensor gateUpExps =
                new IQ4_XSTornadoTensor(
                        new ByteArray(expertsCount * hidden * 136),
                        Shape.of(expertsCount, hidden, dim));
        TornadoTensor downExps =
                new IQ4_XSTornadoTensor(
                        new ByteArray(expertsCount * dim * 2 * 136),
                        Shape.of(expertsCount, dim, hidden));
        TornadoTensor sharedW =
                new Q8_0TornadoTensor(
                        new ByteArray(shared * (dim / 32) * 34), Shape.of(shared, dim));
        Qwen35ExpertWeights<TornadoTensor> weights =
                new Qwen35ExpertWeights<>(
                        new TornadoTensor[] {router},
                        new TornadoTensor[] {gateUpExps},
                        new TornadoTensor[] {gateUpExps},
                        new TornadoTensor[] {downExps},
                        new TornadoTensor[] {sharedW},
                        new TornadoTensor[] {sharedW},
                        new TornadoTensor[] {sharedW},
                        new TornadoTensor[] {sharedGateIn});

        // Primary (256) and narrow (128) fragment families must share identical scratch arrays so
        // PrefillFamily.NarrowGraph.bindFromTwin binds cleanly without rebuilding device buffers.
        Qwen35MoeBatchFeedForward primary =
                new Qwen35MoeBatchFeedForward(ws, experts, weights, dim, primaryBatch, false, true);
        var primaryHalves = ws.wrapMoeHalvesBatch;
        var primaryTiles = ws.wrapMoeSharedTilesBatch;
        assertNotNull(primaryHalves);
        assertNotNull(primaryTiles);

        Qwen35MoeBatchFeedForward narrow =
                new Qwen35MoeBatchFeedForward(ws, experts, weights, dim, narrowBatch, false, true);
        assertSame(primaryHalves, ws.wrapMoeHalvesBatch);
        assertSame(primaryTiles, ws.wrapMoeSharedTilesBatch);
        assertFalse(primary.readsInt8Activation());
        assertFalse(narrow.readsInt8Activation());

        // Workspace without wrapNormedFP16Batch (e.g. Qwen2-MoE) must never select fragment mode
        // from the default constructor, leaving wrapMoeHalvesBatch unallocated.
        Qwen35MoeState qwen2Like =
                State.withPrefillBatchSize(
                        narrowBatch,
                        () ->
                                Qwen35State.withDeviceArrays(
                                        true, () -> new Qwen35MoeState(cfg, experts, narrowBatch)));
        qwen2Like.workspace.wrapNormedFP16Batch = null;
        Qwen35MoeBatchFeedForward defaultFf =
                new Qwen35MoeBatchFeedForward(
                        qwen2Like.workspace, experts, weights, dim, narrowBatch);
        assertTrue(defaultFf.readsInt8Activation() || BatchPrefillGemmPolicy.simdgroup());
        assertNull(qwen2Like.workspace.wrapMoeHalvesBatch);
        assertNull(qwen2Like.workspace.wrapMoeSharedTilesBatch);
    }
}

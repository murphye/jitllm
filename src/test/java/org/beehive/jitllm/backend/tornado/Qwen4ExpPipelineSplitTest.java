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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotSame;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;

import java.util.Arrays;
import java.util.List;
import java.util.Set;
import org.beehive.jitllm.backend.tornado.plan.Qwen4ExpPlanProvider;
import org.beehive.jitllm.backend.tornado.plan.components.Qwen4ExpPlanComponents;
import org.beehive.jitllm.backend.tornado.tensor.FP32TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.IQ4_XSTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q8_0TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.state.Qwen35State;
import org.beehive.jitllm.inference.state.Qwen4ExpState;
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
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.junit.Test;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * Class A tests for {@code qwen4exp} multi-GPU pipeline splitting: hyper-connection stage carriers,
 * shared per-execution session buffers across stages, PLE stage batch-overlap gating, recurrent
 * device state reset, and per-layer weight byte balancing across experts and hyper-connections.
 */
public class Qwen4ExpPipelineSplitTest {

    private static Qwen4Exp syntheticModel(int layers, int pleLayer, int context) {
        int dim = 256;
        int hidden = 256;
        int shared = 256;
        int expertsCount = 64;
        int used = 8;
        Qwen35Configuration cfg =
                new Qwen35Configuration(
                                "Q8_0", dim, hidden, layers, 0, 4, 2, 128, 128, 4, 4, 128, 4, 4,
                                512, 64, 256, context, context, 1e-6f, 10000f)
                        .withDenseAttentionLimit(64);
        Qwen35Experts experts = new Qwen35Experts(expertsCount, used, hidden, shared);
        int[] ratios = new int[layers];
        for (int l = 0; l < layers; l++) {
            ratios[l] = (l + 1) % 4 == 0 ? 4 : 0;
        }
        Qwen4ExpHyperparameters hp =
                new Qwen4ExpHyperparameters(
                        4,
                        64,
                        4,
                        128,
                        64,
                        ratios,
                        pleLayer,
                        3,
                        2,
                        4,
                        0,
                        128,
                        new long[] {1, 2, 3},
                        new long[] {0, 10, 20, 30},
                        new long[] {10, 10, 10, 10});

        TornadoTensor f32Dim = new FP32TornadoTensor(new FloatArray(dim), Shape.of(dim));
        TornadoTensor f32Hc = new FP32TornadoTensor(new FloatArray(4 * dim), Shape.of(4 * dim));
        TornadoTensor q8Small =
                new Q8_0TornadoTensor(new ByteArray(34 * (dim / 32) * 64), Shape.of(64, dim));
        TornadoTensor q8Vocab =
                new Q8_0TornadoTensor(new ByteArray(34 * (dim / 32) * 256), Shape.of(256, dim));

        TornadoTensor[] emptyLayers = new TornadoTensor[layers];
        TornadoTensor[] gateExps = new TornadoTensor[layers];
        TornadoTensor[] upExps = new TornadoTensor[layers];
        TornadoTensor[] downExps = new TornadoTensor[layers];
        TornadoTensor[] sharedGate = new TornadoTensor[layers];
        TornadoTensor[] sharedUp = new TornadoTensor[layers];
        TornadoTensor[] sharedDown = new TornadoTensor[layers];
        TornadoTensor[] routers = new TornadoTensor[layers];
        TornadoTensor[] sharedGates = new TornadoTensor[layers];
        Qwen4ExpTornadoWeights.HyperConnection[] hcAttn =
                new Qwen4ExpTornadoWeights.HyperConnection[layers];
        Qwen4ExpTornadoWeights.HyperConnection[] hcFfn =
                new Qwen4ExpTornadoWeights.HyperConnection[layers];
        Qwen4ExpTornadoWeights.Indexer[] indexers = new Qwen4ExpTornadoWeights.Indexer[layers];
        int expertBytes = expertsCount * hidden * 136;
        for (int l = 0; l < layers; l++) {
            gateExps[l] =
                    new IQ4_XSTornadoTensor(
                            new ByteArray(expertBytes), Shape.of(expertsCount, hidden, dim));
            upExps[l] =
                    new IQ4_XSTornadoTensor(
                            new ByteArray(expertBytes), Shape.of(expertsCount, hidden, dim));
            downExps[l] =
                    new IQ4_XSTornadoTensor(
                            new ByteArray(expertBytes), Shape.of(expertsCount, dim, hidden));
            sharedGate[l] =
                    new Q8_0TornadoTensor(new ByteArray(34 * (dim / 32) * 64), Shape.of(64, dim));
            sharedUp[l] =
                    new Q8_0TornadoTensor(new ByteArray(34 * (dim / 32) * 64), Shape.of(64, dim));
            sharedDown[l] =
                    new Q8_0TornadoTensor(new ByteArray(34 * (dim / 32) * 64), Shape.of(64, dim));
            routers[l] = new FP32TornadoTensor(new FloatArray(dim), Shape.of(dim));
            sharedGates[l] = new FP32TornadoTensor(new FloatArray(dim), Shape.of(dim));
            hcAttn[l] =
                    new Qwen4ExpTornadoWeights.HyperConnection(
                            new FP32TornadoTensor(new FloatArray(4 * dim), Shape.of(4 * dim)),
                            new Q8_0TornadoTensor(
                                    new ByteArray(34 * (dim / 32) * 64), Shape.of(64, dim)),
                            new Q8_0TornadoTensor(
                                    new ByteArray(34 * (dim / 32) * 64), Shape.of(64, dim)),
                            new FP32TornadoTensor(new FloatArray(4 * dim), Shape.of(4 * dim)));
            hcFfn[l] =
                    new Qwen4ExpTornadoWeights.HyperConnection(
                            new FP32TornadoTensor(new FloatArray(4 * dim), Shape.of(4 * dim)),
                            new Q8_0TornadoTensor(
                                    new ByteArray(34 * (dim / 32) * 64), Shape.of(64, dim)),
                            new Q8_0TornadoTensor(
                                    new ByteArray(34 * (dim / 32) * 64), Shape.of(64, dim)),
                            new FP32TornadoTensor(new FloatArray(4 * dim), Shape.of(4 * dim)));
            if (ratios[l] > 0) {
                indexers[l] =
                        new Qwen4ExpTornadoWeights.Indexer(
                                new FP32TornadoTensor(new FloatArray(4 * dim), Shape.of(4 * dim)),
                                new FP32TornadoTensor(new FloatArray(dim), Shape.of(dim)),
                                new FP32TornadoTensor(new FloatArray(dim), Shape.of(dim)),
                                new FP32TornadoTensor(new FloatArray(dim), Shape.of(dim)));
            }
        }
        Qwen35TornadoWeights trunk =
                new Qwen35TornadoWeights(
                        layers,
                        q8Vocab,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        f32Dim,
                        q8Vocab,
                        f32Dim,
                        f32Dim,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        emptyLayers,
                        DataType.Q8_0);
        Qwen35ExpertWeights<TornadoTensor> expWeights =
                new Qwen35ExpertWeights<>(
                        routers,
                        gateExps,
                        upExps,
                        downExps,
                        sharedGate,
                        sharedUp,
                        sharedDown,
                        sharedGates);
        Qwen35MoeTornadoWeights moeTrunk = new Qwen35MoeTornadoWeights(trunk, expWeights);
        Qwen4ExpTornadoWeights.HyperConnection hcHead =
                new Qwen4ExpTornadoWeights.HyperConnection(f32Hc, q8Small, q8Small, null);
        Qwen4ExpTornadoWeights weights =
                new Qwen4ExpTornadoWeights(moeTrunk, hcAttn, hcFfn, hcHead, indexers, null, 0L);
        ChatFormat stubFormat =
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
        return new Qwen4Exp(cfg, experts, hp, null, weights, stubFormat);
    }

    @Test
    public void providerAllowsSplitAndSharesStageInputs() {
        Qwen4ExpPlanProvider provider = new Qwen4ExpPlanProvider();
        ExecutionPolicy policy = ExecutionPolicy.fromSystemProperties();
        assertTrue(provider.splitUnsupported(DataType.Q8_0, policy, 2).isEmpty());
        assertTrue(provider.splitUnsupported(DataType.IQ4_XS, policy, 4).isEmpty());

        Qwen4Exp model = syntheticModel(8, 1, 256);
        assertTrue(provider.stageNeedsBatchStaging(model, 0, 4));
        assertFalse(provider.stageNeedsBatchStaging(model, 4, 8));

        // When PLE sits in a later stage, that stage reports needing host batch staging.
        Qwen4Exp laterPle = syntheticModel(8, 5, 256);
        assertTrue(provider.stageNeedsBatchStaging(laterPle, 4, 8));

        Qwen4ExpState session =
                State.withPrefillBatchSize(
                        64,
                        () ->
                                Qwen35State.withDeviceArrays(
                                        true, () -> (Qwen4ExpState) model.createNewState(64)));
        session.resolveExecutionPolicy(policy);

        State stage0 = provider.stageState(model, session, 0, 4, 64);
        assertSame(session.workspace.wrapQwen4TokenInfo, stage0.workspace.wrapQwen4TokenInfo);
        assertSame(session.workspace.wrapPleEmbedding, stage0.workspace.wrapPleEmbedding);
        assertSame(session.workspace.wrapPleEmbeddingBatch, stage0.workspace.wrapPleEmbeddingBatch);

        State stage1 = provider.stageState(model, session, 4, 8, 64);
        assertSame(session.workspace.wrapQwen4TokenInfo, stage1.workspace.wrapQwen4TokenInfo);
        assertNotSame(session.workspace.wrapPleEmbedding, stage1.workspace.wrapPleEmbedding);
        assertNotSame(
                session.workspace.wrapPleEmbeddingBatch, stage1.workspace.wrapPleEmbeddingBatch);
        assertNotSame(session.workspace.wrapIndexDenseRows, stage1.workspace.wrapIndexDenseRows);

        // Sparse-attention dense-row controls are derived per stage using the stage's own kvSlot.
        stage1.syncStageChunkControls(new int[] {48, 32, 7});
        assertEquals(48, stage1.workspace.wrapIndexDenseRows.get(0));
        assertEquals(16, stage1.workspace.wrapIndexDenseRows.get(1));
        assertEquals(stage1.kvSlot, stage1.workspace.wrapIndexDenseRows.get(2));

        stage1.syncStageChunkControls(new int[] {96, 32, 7});
        assertEquals(96, stage1.workspace.wrapIndexDenseRows.get(0));
        assertEquals(0, stage1.workspace.wrapIndexDenseRows.get(1));
        assertEquals(stage1.kvSlot, stage1.workspace.wrapIndexDenseRows.get(2));

        Qwen4ExpPlanComponents components =
                new Qwen4ExpPlanComponents((Qwen4ExpState) stage1, model);
        assertSame(stage1.workspace.wrapHcResidual, components.stageCarrier(stage1));
        assertSame(stage1.workspace.wrapHcResidualBatch, components.batchStageCarrier(stage1));
    }

    @Test
    public void recurrentBuffersAndResetCoverPleAndIndexer() {
        Qwen4Exp model = syntheticModel(4, 1, 256);
        Qwen4ExpState state =
                State.withPrefillBatchSize(
                        64,
                        () ->
                                Qwen35State.withDeviceArrays(
                                        true, () -> (Qwen4ExpState) model.createNewState(64)));
        state.workspace.wrapPleHistory.set(0, 7.5f);
        state.workspace.wrapIndexRing.set(0, 3.25f);
        state.workspace.wrapIndexBlockKeys.set(0, -1.5f);

        Object[] recurrent = state.recurrentDeviceBuffers();
        assertTrue(Arrays.stream(recurrent).anyMatch(b -> b == state.workspace.wrapPleHistory));
        assertTrue(Arrays.stream(recurrent).anyMatch(b -> b == state.workspace.wrapIndexRing));
        assertTrue(Arrays.stream(recurrent).anyMatch(b -> b == state.workspace.wrapIndexBlockKeys));

        state.resetSequenceState();
        assertEquals(0.0f, state.workspace.wrapPleHistory.get(0), 0.0f);
        assertEquals(0.0f, state.workspace.wrapIndexRing.get(0), 0.0f);
        assertEquals(0.0f, state.workspace.wrapIndexBlockKeys.get(0), 0.0f);
    }

    @Test
    public void layerWeightBytesIncludesExpertsHyperConnectionsAndIndexers() {
        Qwen4Exp model = syntheticModel(4, 1, 256);
        long[] bytes = LayerWeightBytes.of((Qwen4ExpTornadoWeights) model.weights(), 4);
        for (int l = 0; l < 4; l++) {
            assertTrue("layer " + l + " should include routed experts", bytes[l] > 2_000_000L);
        }
        // Layer 3 has an indexer, so it carries strictly more bytes than recurrent layer 0.
        assertTrue(bytes[3] > bytes[0]);
    }
}

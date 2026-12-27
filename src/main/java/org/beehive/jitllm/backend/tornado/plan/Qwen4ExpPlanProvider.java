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
package org.beehive.jitllm.backend.tornado.plan;

import java.util.Optional;
import java.util.Set;
import org.beehive.jitllm.backend.tornado.Fp16KeyValueSupport.Combination;
import org.beehive.jitllm.backend.tornado.TensorCoreSupport;
import org.beehive.jitllm.backend.tornado.layers.Qwen35MoeBatchFeedForward;
import org.beehive.jitllm.backend.tornado.layers.Qwen4ExpExpertStaging;
import org.beehive.jitllm.backend.tornado.plan.components.Qwen4ExpPlanComponents;
import org.beehive.jitllm.backend.tornado.plan.components.SingleTokenForwardPlanComponents;
import org.beehive.jitllm.backend.tornado.scheduling.BatchPrefillGemmPolicy;
import org.beehive.jitllm.inference.state.Qwen4ExpState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.qwen4exp.Qwen4Exp;
import org.beehive.jitllm.runtime.model.ArchitectureId;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;

/**
 * The {@code qwen4exp} plan components: {@code qwen35moe}'s layers inside hyper-connections. The
 * trunk projections are Q8_0 or Q5_K/Q6_K, the experts IQ4_XS or a K-quant, the hyper-connection
 * projections Q8_0/Q6_K/F16. Self-attention runs dense up to the indexer's top-k, and past it over
 * the positions the indexer chooses ({@code Qwen4ExpIndexerKernels}).
 */
public final class Qwen4ExpPlanProvider implements TornadoPlanProvider {

    private static final ArchitectureId ID = ArchitectureId.of("qwen4exp");

    @Override
    public ArchitectureId architecture() {
        return ID;
    }

    /**
     * At most 128 registers a thread: the grouped K-quant expert GEMMs otherwise take 152 to 168,
     * which leaves one 256-thread workgroup per SM; capped, they fit two. Measured on an A100,
     * prefill and decode are each about 2.5% faster; caps of 96 and 80 slow prefill.
     */
    @Override
    public String cudaCompilerFlags() {
        return "--maxrregcount=128";
    }

    @Override
    public Set<DataType> supportedDataTypes() {
        return Set.of(DataType.Q8_0, DataType.Q4_K, DataType.Q5_K, DataType.Q6_K, DataType.IQ4_XS);
    }

    @Override
    public Set<DataType> prepackableTypes(ExecutionPolicy policy) {
        return Set.of(DataType.Q8_0, DataType.Q4_0);
    }

    @Override
    public Set<ExecutionMode> supportedModes() {
        return Set.of(ExecutionMode.values());
    }

    @Override
    public SingleTokenForwardPlanComponents components(DataType weights, State state, Model model) {
        Qwen4ExpState typed = PlanStates.expect(Qwen4ExpState.class, state, ID);
        return new Qwen4ExpPlanComponents(typed, model);
    }

    @Override
    public boolean stageCacheHoldsOnlyItsLayers() {
        return false;
    }

    /**
     * Every stage's layers are built from a range, single-token and batched alike; the
     * hyper-connection residual streams cross between stages ({@link
     * Qwen4ExpPlanComponents#stageCarrier} and {@link Qwen4ExpPlanComponents#batchStageCarrier}).
     */
    @Override
    public Optional<String> splitUnsupported(DataType weights, ExecutionPolicy policy, int stages) {
        if (stages > 1 && Qwen4ExpExpertStaging.applies()) {
            return Optional.of(
                    "qwen4exp pipeline splitting does not support unified-memory expert staging;"
                            + " pass -Djitllm.qwen4exp.stageExperts=false to disable expert"
                            + " staging when splitting across devices");
        }
        return Optional.empty();
    }

    /**
     * Shares the session's host-staged token info across stages, and shares the PLE embedding
     * buffers only with the stage that owns the PLE layer so other stages never read a shared batch
     * buffer concurrently during overlapped prefill.
     */
    @Override
    public State stageState(
            Model model, State session, int firstLayer, int endLayer, int prefillBatchSize) {
        State stage =
                TornadoPlanProvider.super.stageState(
                        model, session, firstLayer, endLayer, prefillBatchSize);
        if (session.workspace.wrapQwen4TokenInfo != null) {
            stage.workspace.wrapQwen4TokenInfo = session.workspace.wrapQwen4TokenInfo;
        }
        boolean stageHasPle =
                model instanceof Qwen4Exp qwen4
                        && qwen4.hyperparameters().hasPle()
                        && qwen4.hyperparameters().pleLayer() >= firstLayer
                        && qwen4.hyperparameters().pleLayer() < endLayer;
        if (stageHasPle && session.workspace.wrapPleEmbedding != null) {
            stage.workspace.wrapPleEmbedding = session.workspace.wrapPleEmbedding;
        }
        if (stageHasPle && session.workspace.wrapPleEmbeddingBatch != null) {
            stage.workspace.wrapPleEmbeddingBatch = session.workspace.wrapPleEmbeddingBatch;
        }
        return stage;
    }

    @Override
    public boolean stageNeedsBatchStaging(Model model, int firstLayer, int endLayer) {
        if (firstLayer == 0) {
            return true;
        }
        if (model instanceof Qwen4Exp qwen4 && qwen4.hyperparameters().hasPle()) {
            int pleLayer = qwen4.hyperparameters().pleLayer();
            return pleLayer >= firstLayer && pleLayer < endLayer;
        }
        return false;
    }

    @Override
    public Optional<String> batchPrefillUnsupported(Combination c) {
        if (!TensorCoreSupport.isInt8MmaCapable()
                && !BatchPrefillGemmPolicy.simdgroup()
                && !Qwen35MoeBatchFeedForward.fragmentExpertsEnabled()) {
            return Optional.of(
                    "qwen4exp's batched feed-forward runs on int8 tensor-core GEMMs, matrix"
                            + " fragments, or Metal's SIMD-group matrices, none of which this"
                            + " device has");
        }
        return Qwen35PlanProvider.batchPrefillOn(c);
    }

    @Override
    public Optional<String> fp16KeyValueUnsupported(Combination c) {
        return Optional.empty();
    }

    /** The qwen35 attention kernels it runs read and write the FP16 cache on Metal too. */
    @Override
    public Optional<String> metalFp16KeyValueUnsupported(Combination c) {
        return Optional.empty();
    }
}

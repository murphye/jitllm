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

import java.io.IOException;
import java.nio.file.Path;
import java.util.Optional;
import java.util.Set;
import org.beehive.jitllm.backend.tornado.Fp16KeyValueSupport.Combination;
import org.beehive.jitllm.backend.tornado.layers.FP16Projections;
import org.beehive.jitllm.backend.tornado.layers.PrefillFragments;
import org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace;
import org.beehive.jitllm.backend.tornado.plan.components.Qwen35MoePlanComponents;
import org.beehive.jitllm.backend.tornado.plan.components.SingleTokenForwardPlanComponents;
import org.beehive.jitllm.inference.state.Qwen35MoeState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.loader.Qwen35ModelLoader;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.model.ArchitectureId;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;

/**
 * The {@code qwen35moe} plan components: the {@code qwen35} layer graphs, whose feed-forward is the
 * routed and shared experts. Q8_0 only — the expert kernels read Q8_0 blocks.
 */
public final class Qwen35MoePlanProvider implements TornadoPlanProvider {

    private static final ArchitectureId ID = ArchitectureId.of("qwen35moe");

    @Override
    public ArchitectureId architecture() {
        return ID;
    }

    @Override
    public Set<DataType> supportedDataTypes() {
        return Set.of(DataType.Q8_0);
    }

    /** Its trunk projections are Qwen3.5's, read prepacked the same way. */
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
        Qwen35MoeState typed = PlanStates.expect(Qwen35MoeState.class, state, ID);
        return new Qwen35MoePlanComponents(typed, model);
    }

    /** The layers index the caches and recurrent state by absolute layer. */
    @Override
    public boolean stageCacheHoldsOnlyItsLayers() {
        return false;
    }

    /** Every stage's layers are built from a range, single-token and batched alike. */
    @Override
    public Optional<String> splitUnsupported(DataType weights, ExecutionPolicy policy, int stages) {
        return Optional.empty();
    }

    /** The qwen35 layers' batched prefill, with the experts in place of the dense feed-forward. */
    @Override
    public Optional<String> batchPrefillUnsupported(Combination c) {
        return Qwen35PlanProvider.batchPrefillOn(c);
    }

    /** The qwen35 layers' FP16 key/value cache. */
    @Override
    public Optional<String> fp16KeyValueUnsupported(Combination c) {
        return Optional.empty();
    }

    /** The qwen35 layers' Q8_0 key/value cache. */
    @Override
    public Optional<String> q8_0KeyValueUnsupported(Combination c) {
        return Qwen35PlanProvider.q8_0KeyValueOn(c);
    }

    @Override
    public Optional<BatchPrefillWorkspace> batchPrefillWorkspace(
            DataType weights,
            Configuration config,
            int batchSize,
            ExecutionPolicy policy,
            boolean fp16Cache) {
        return batchPrefillWorkspace(weights, true, config, batchSize, policy, fp16Cache);
    }

    @Override
    public Optional<BatchPrefillWorkspace> batchPrefillWorkspace(
            DataType weights,
            boolean uniformLayerProjections,
            Configuration config,
            int batchSize,
            ExecutionPolicy policy,
            boolean fp16Cache) {
        if (config instanceof Qwen35Configuration q35) {
            boolean allWeightsF16 = weights == DataType.F16 && uniformLayerProjections;
            Optional<BatchPrefillWorkspace> blasLt =
                    Qwen35PlanProvider.blasLtPrefillWorkspace(
                            q35, batchSize, policy, false, allWeightsF16);
            if (blasLt.isPresent()) {
                return blasLt;
            }
            Optional<BatchPrefillWorkspace> cublasQ8 =
                    Qwen35PlanProvider.q8CublasFallbackWorkspace(
                            q35, weights, batchSize, policy, false);
            if (cublasQ8.isPresent()) {
                return cublasQ8;
            }
            if (weights == DataType.Q8_0 && PrefillFragments.enabled() && batchSize % 128 == 0) {
                long projections = trunkQ8FragmentWeights(q35);
                return Optional.of(
                        new BatchPrefillWorkspace(
                                projections, FP16Projections.residentBytes(projections), 0));
            }
        }
        return Optional.empty();
    }

    @Override
    public Optional<BatchPrefillWorkspace> batchPrefillWorkspace(
            DataType weights,
            boolean uniformLayerProjections,
            Configuration config,
            Path modelFile,
            int batchSize,
            ExecutionPolicy policy,
            boolean fp16Cache)
            throws IOException {
        if (config instanceof Qwen35Configuration q35) {
            boolean allWeightsF16 =
                    modelFile != null
                            ? Qwen35ModelLoader.allTrunkProjectionsHaveType(
                                    modelFile, q35, false, DataType.F16)
                            : (weights == DataType.F16 && uniformLayerProjections);
            Optional<BatchPrefillWorkspace> blasLt =
                    Qwen35PlanProvider.blasLtPrefillWorkspace(
                            q35, batchSize, policy, false, allWeightsF16);
            if (blasLt.isPresent()) {
                return blasLt;
            }
            Optional<BatchPrefillWorkspace> cublasQ8 =
                    Qwen35PlanProvider.q8CublasFallbackWorkspace(
                            q35, weights, batchSize, policy, false);
            if (cublasQ8.isPresent()) {
                return cublasQ8;
            }
        }
        if (weights == null) {
            return Optional.empty();
        }
        return batchPrefillWorkspace(
                weights, uniformLayerProjections, config, batchSize, policy, fp16Cache);
    }

    /**
     * Eligible Q8_0 trunk projection weight elements (attention and recurrent mixers only,
     * excluding dense FFN matrices which MoE models do not hold) for HIP matrix-fragment resident
     * FP16 prefill accounting.
     */
    public static long trunkQ8FragmentWeights(Qwen35Configuration config) {
        int dim = config.dim();
        int maxInput = Math.max(config.hiddenDim(), dim);
        long attnPerLayer =
                fragmentWeight(dim, config.queryGateDim(), maxInput)
                        + 2L * fragmentWeight(dim, config.kvDim(), maxInput)
                        + fragmentWeight(config.attentionOutputInputDim(), dim, maxInput);
        long recPerLayer =
                fragmentWeight(dim, config.deltaNetConvDim(), maxInput)
                        + fragmentWeight(dim, config.deltaNetValueDim(), maxInput)
                        + 2L * fragmentWeight(dim, config.numberOfValueHeads(), maxInput)
                        + fragmentWeight(config.deltaNetValueDim(), dim, maxInput);
        return (long) config.numberOfAttentionLayers() * attnPerLayer
                + (long) config.recurrentLayerCount() * recPerLayer;
    }

    private static long fragmentWeight(int inputs, int outputs, int maxInput) {
        return outputs % 128 == 0 && inputs % 32 == 0 && inputs <= maxInput
                ? (long) inputs * outputs
                : 0L;
    }

    @Override
    public Set<DataType> nativeLibraryWeights(BackendId backend) {
        return Qwen35PlanProvider.nativeLibraryWeightsFor(backend, supportedDataTypes());
    }

    @Override
    public Optional<String> nativeLibraryRuntimeUnsupported(
            Combination combination, ExecutionPolicy policy) {
        return Qwen35PlanProvider.nativeLibraryRuntimeUnsupportedFor(combination, policy);
    }
}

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
import java.util.EnumSet;
import java.util.Optional;
import java.util.Set;
import org.beehive.jitllm.backend.tornado.Fp16KeyValueSupport.Combination;
import org.beehive.jitllm.backend.tornado.TensorCoreSupport;
import org.beehive.jitllm.backend.tornado.dflash.MuseGlimmerDFlash2Extension;
import org.beehive.jitllm.backend.tornado.layers.PrefillFragments;
import org.beehive.jitllm.backend.tornado.layers.museglimmer.MuseGlimmerLayersBatchPrefillLt;
import org.beehive.jitllm.backend.tornado.layers.museglimmer.MuseGlimmerLayersBatchPrefillMMA;
import org.beehive.jitllm.backend.tornado.lowering.TornadoSupportSets;
import org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace;
import org.beehive.jitllm.backend.tornado.memory.SpeculativeMemoryFootprint;
import org.beehive.jitllm.backend.tornado.plan.components.SingleTokenForwardPlanComponents;
import org.beehive.jitllm.backend.tornado.plan.components.museglimmer.MuseGlimmerPlanComponents;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.model.ArchitectureId;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;

/** Muse Glimmer's plans: single-token, and batched prefill with single-token decode. */
public final class MuseGlimmerPlanProvider implements TornadoPlanProvider {

    private static final ArchitectureId ID = ArchitectureId.of("muse-glimmer");

    @Override
    public ArchitectureId architecture() {
        return ID;
    }

    @Override
    public Set<DataType> supportedDataTypes() {
        return TornadoSupportSets.NATIVE_QUANTIZED;
    }

    @Override
    public Set<ExecutionMode> supportedModes() {
        return EnumSet.of(ExecutionMode.STANDARD, ExecutionMode.BATCH_PREFILL_DECODE);
    }

    @Override
    public SingleTokenForwardPlanComponents components(DataType weights, State state, Model model) {
        return new MuseGlimmerPlanComponents(
                PlanStates.expect(MuseGlimmerState.class, state, ID), model);
    }

    /**
     * Greedy decode can take its token from the device: the logits extend {@code LogitsQ8_0Layer},
     * applying the scale and soft-cap before {@code argmax_sample}.
     */
    @Override
    public boolean deviceSampling(DataType weights) {
        return TornadoSupportSets.NATIVE_QUANTIZED.contains(weights);
    }

    /** SIMD-group matrices on Metal, tensor cores on CUDA, matrix fragments on HIP. */
    @Override
    public boolean metalBatchedPrefillDefault(DataType weights) {
        return true;
    }

    /**
     * cuBLAS on CUDA (hipBLAS on HIP) for every representation the tensor-core prefill decodes per
     * chunk into the shared FP16 scratch ({@link MuseGlimmerLayersBatchPrefillMMA}).
     */
    @Override
    public Set<DataType> nativeLibraryWeights(BackendId backend) {
        return BackendId.CUDA.equals(backend) || BackendId.HIP.equals(backend)
                ? DEQUANTIZING_MMA_WEIGHTS
                : Set.of();
    }

    /**
     * On HIP with matrix fragments, chunks of 2048 for weights decoded per chunk into the FP16
     * scratch: the dequantize pass is a fixed cost per chunk, and a wider chunk amortizes it (and
     * lets hipBLAS reach full matrix occupancy). Measured on a Radeon AI PRO R9700,
     * Muse-Glimmer-1.5-30B Q4_K: pp2048 1246 -> 1586 (JIT) / 1712 (hipBLAS) tok/s.
     */
    @Override
    public int defaultPrefillBatch(DataType weights, BackendId backend, int fallback) {
        return defaultPrefillBatch(weights, backend, fallback, PrefillFragments.enabled());
    }

    static int defaultPrefillBatch(
            DataType weights, BackendId backend, int fallback, boolean fragmentsEnabled) {
        return BackendId.HIP.equals(backend)
                        && fragmentsEnabled
                        && DEQUANTIZING_MMA_WEIGHTS.contains(weights)
                ? 2048
                : fallback;
    }

    @Override
    public Optional<String> batchPrefillUnsupported(Combination c) {
        return c.tensorCores() || BackendId.METAL.equals(c.backend())
                ? Optional.empty()
                : Optional.of(
                        "the muse-glimmer batched prefill needs CUDA tensor cores, HIP matrix"
                                + " fragments or Metal SIMD-group matrices");
    }

    private static final Set<DataType> DEQUANTIZING_MMA_WEIGHTS =
            EnumSet.of(DataType.Q4_0, DataType.Q4_1, DataType.Q4_K, DataType.Q6_K);

    @Override
    public Optional<BatchPrefillWorkspace> batchPrefillWorkspace(
            DataType weights,
            Configuration config,
            int batchSize,
            ExecutionPolicy policy,
            boolean fp16Cache) {
        return batchPrefillWorkspace(weights, false, config, batchSize, policy, fp16Cache);
    }

    @Override
    public Optional<BatchPrefillWorkspace> batchPrefillWorkspace(
            DataType weights,
            boolean uniformLayerProjections,
            Configuration config,
            int batchSize,
            ExecutionPolicy policy,
            boolean fp16Cache) {
        MuseGlimmerConfiguration museCfg = (MuseGlimmerConfiguration) config;
        if (uniformLayerProjections
                && MuseGlimmerLayersBatchPrefillLt.eligibleForPreflight(
                        weights, museCfg, policy, fp16Cache)) {
            return Optional.of(MuseGlimmerLayersBatchPrefillLt.workspace(museCfg, batchSize));
        }
        return TensorCoreSupport.isTensorCoreCapableBackend()
                        && DEQUANTIZING_MMA_WEIGHTS.contains(weights)
                ? Optional.of(
                        MuseGlimmerLayersBatchPrefillMMA.workspace(
                                museCfg, weights, batchSize, policy))
                : Optional.empty();
    }

    /** The attention kernels read the FP16 cache only. */
    @Override
    public Optional<String> fp16KeyValueUnsupported(Combination c) {
        return Optional.empty();
    }

    @Override
    public Optional<String> metalFp16KeyValueUnsupported(Combination c) {
        return Optional.empty();
    }

    @Override
    public SpeculativeMemoryFootprint speculativeMemoryFootprint(
            Configuration config, Path modelFile, ExecutionPolicy policy) throws IOException {
        return MuseGlimmerDFlash2Extension.memoryFootprint(
                (MuseGlimmerConfiguration) config, modelFile, policy);
    }
}

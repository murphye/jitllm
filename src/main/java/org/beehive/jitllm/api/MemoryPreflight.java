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
package org.beehive.jitllm.api;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Set;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.dflash.DFlash2Workspace;
import org.beehive.jitllm.backend.tornado.memory.TornadoMemoryModel;
import org.beehive.jitllm.backend.tornado.plan.BatchPrefillDecodeForwardPlan;
import org.beehive.jitllm.backend.tornado.plan.TornadoPlanRegistry;
import org.beehive.jitllm.backend.tornado.plan.prepacking.WeightPrepacking;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2Configuration;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.loader.DFlash2Loader;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.memory.BufferClass;
import org.beehive.jitllm.runtime.memory.ContextFit;
import org.beehive.jitllm.runtime.memory.KeyValueAddressing;
import org.beehive.jitllm.runtime.memory.KeyValueReservation;
import org.beehive.jitllm.runtime.memory.MemoryComponent;
import org.beehive.jitllm.runtime.memory.MemoryPlan;
import org.beehive.jitllm.runtime.model.ArchitectureId;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;

/**
 * Builds a {@link MemoryPlan} from a model file. A load asks it which device default and which
 * residency of decoded projections fit the configured budget; it never refuses a load: one that
 * does not fit fails while allocating, with {@link InsufficientDeviceMemoryException}.
 *
 * <p>Package-private machinery behind {@link LocalModels#preflight}. It exists as its own type so
 * the facade stays a facade: this is where the backend is asked, and {@code LocalModels} does not
 * name {@code TornadoMemoryModel} or a device.
 */
final class MemoryPreflight {

    private MemoryPreflight() {}

    /**
     * The longest context this file can be loaded with under {@code options}: the model's own
     * window, unless one sequence's key/value array cannot address it, or the plan for it does not
     * fit the configured memory budget. Metadata only, like the plan: nothing is loaded.
     *
     * <p>The budget bound is a search over whole key/value blocks for the longest context whose
     * plan {@link #fits}; with no budget set every context fits and only the other two bounds
     * apply. {@code options.maxConcurrentSessions()} counts: every session holds its own cache.
     */
    static ContextFit largestFittingContext(Path modelFile, ModelOptions options)
            throws IOException {
        ModelLoader.Description described = ModelLoader.describe(modelFile, -1);
        Configuration config = described.configuration();
        int block = KeyValueReservation.BLOCK_SIZE_TOKENS;
        // The window the file declares, not the context the loader resolved without a request:
        // several families (qwen35, deepseek2, glm5-next, kimi-linear, lfm2) resolve "no request"
        // to a short default, 8,192 tokens, so the search never looked past it. Qwen3.8-27B
        // declares 262,144.
        int own = config.contextLengthModel();
        ExecutionPolicy policy = options.executionPolicy();
        int addressable =
                config.largestAddressablePrivateContext(block, policy.prefillBatchSize());
        int ceiling = Math.min(own, addressable);
        var limit = ceiling < own ? ContextFit.Limit.ADDRESSING : ContextFit.Limit.MODEL;
        if (configuredBudgetBytes() > 0 && !fits(modelFile, ceiling, options, policy)) {
            // The largest whole number of blocks that fits; at least one block, so a model that
            // cannot fit at all still loads and fails with the allocator's own message.
            int maxBlocks = Math.max(1, ceiling / block);
            int bestBlocks =
                    largestFittingBlocks(described, modelFile, options, policy, block, maxBlocks);
            ceiling = bestBlocks * block;
            limit = ContextFit.Limit.MEMORY_BUDGET;
        }
        // Round long contexts down to whole thousands of tokens: 74,880 reads as 74k, and nothing
        // is lost that a person would choose. Re-check fit so rounding cannot cross back below a
        // pooled-KV fallback boundary into an over-budget duplicated legacy pool.
        int chosen = ceiling >= 4096 && ceiling < own ? ceiling / 1024 * 1024 : ceiling;
        if (chosen != ceiling
                && configuredBudgetBytes() > 0
                && !fits(modelFile, chosen, options, policy)) {
            chosen = ceiling;
        }
        return new ContextFit(chosen, own, addressable, limit);
    }

    /**
     * Largest block count in {@code [1, maxBlocks]} whose plan fits.
     *
     * <p>For unshared legacy plans with pooled KV enabled, memory drops discontinuously once the
     * context exceeds {@link KeyValueAddressing#largestPooledContext} and falls back to private
     * caches. Search the private range above that boundary first, and only fall back to searching
     * the pooled range below it when no private-fallback context fits.
     */
    private static int largestFittingBlocks(
            ModelLoader.Description described,
            Path modelFile,
            ModelOptions options,
            ExecutionPolicy policy,
            int block,
            int maxBlocks) {
        Configuration config = described.configuration();
        boolean lowerable =
                org.beehive.jitllm.backend.tornado.lowering.LoweredPlanSelection.mayHandle(
                        described.architecture(), described.weightType(), policy);
        KeyValueReservation kv = keyValueReservation(described, options, lowerable);
        if (kv.pooled() && !lowerable && kv.sessions() > 1) {
            int poolLimitBlocks =
                    KeyValueAddressing.largestPooledContext(
                                    config.numberOfLayers(),
                                    config.keyValueAddressingWidth(),
                                    block,
                                    kv.sessions())
                            / block;
            if (poolLimitBlocks < maxBlocks) {
                int privateStart = poolLimitBlocks + 1;
                if (fits(modelFile, privateStart * block, options, policy)) {
                    return binarySearchFittingBlocks(
                            modelFile, options, policy, block, privateStart, maxBlocks);
                }
                return binarySearchFittingBlocks(
                        modelFile, options, policy, block, 1, Math.max(1, poolLimitBlocks));
            }
        }
        return binarySearchFittingBlocks(modelFile, options, policy, block, 1, maxBlocks);
    }

    private static int binarySearchFittingBlocks(
            Path modelFile,
            ModelOptions options,
            ExecutionPolicy policy,
            int block,
            int lo,
            int hi) {
        while (lo < hi) {
            int mid = lo + (hi - lo + 1) / 2;
            if (fits(modelFile, mid * block, options, policy)) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        return lo;
    }

    /** The predicted plan for this file and these options. Reads descriptors, not tensor data. */
    static MemoryPlan plan(Path modelFile, int contextLength, ModelOptions options)
            throws IOException {
        return plan(modelFile, contextLength, options, options.executionPolicy(), true);
    }

    /**
     * The plan for {@code policy}, with or without the family's batched-prefill workspace: without
     * it, what everything else costs, which the residency of decoded projections is decided
     * against.
     */
    private static MemoryPlan plan(
            Path modelFile,
            int contextLength,
            ModelOptions options,
            ExecutionPolicy policy,
            boolean withWorkspace)
            throws IOException {
        // The identity and configuration come from metadata: no tokenizer, tensor or weight is
        // built, on the host or the device. That is what makes this a *pre*flight.
        return plan(
                ModelLoader.describe(modelFile, contextLength),
                modelFile,
                options,
                policy,
                withWorkspace);
    }

    private static MemoryPlan plan(
            ModelLoader.Description model,
            Path modelFile,
            ModelOptions options,
            ExecutionPolicy policy,
            boolean withWorkspace)
            throws IOException {
        Configuration config = model.configuration();
        DataType weightType = model.weightType();
        // Descriptors only. The loader owns the format types (Rule 4 permits it there and forbids
        // them here), and what comes back is a neutral footprint: every tensor at the size the
        // loader keeps it, which is the file's own.
        var weights = ModelLoader.weightFootprint(modelFile);
        boolean lowerable =
                org.beehive.jitllm.backend.tornado.lowering.LoweredPlanSelection.mayHandle(
                        model.architecture(), weightType, policy);
        KeyValueReservation kv = keyValueReservation(model, options, lowerable);
        // Only lowered sessions over an attached shared pool share one compiled plan; pooled KV
        // with lowering off still builds an independent legacy plan per open session.
        boolean sharedPlan = kv.pooled() && lowerable;
        long[] dflashBytes = dflash2DeviceBytes(model, modelFile, policy);
        return TornadoMemoryModel.predict(
                weights,
                config,
                policy,
                TornadoDevices.current(),
                configuredBudgetBytes(),
                kv,
                withWorkspace
                        ? workspace(model, modelFile, weightType, options, policy)
                        : java.util.Optional.empty(),
                prepackScratchBytes(modelFile, model.architecture(), policy),
                sharedPlan,
                dflashBytes[0],
                dflashBytes[1]);
    }

    /**
     * Metadata-only {@code [deviceWeightBytes, deviceWorkspaceBytes]} for an enabled experimental
     * Muse Glimmer DFlash2 drafter (excluding host-only selector codebooks), or {@code [0, 0]}
     * when DFlash2 is disabled or ineligible for this plan.
     */
    private static long[] dflash2DeviceBytes(
            ModelLoader.Description model, Path modelFile, ExecutionPolicy policy)
            throws IOException {
        String pathStr = System.getProperty(DFlash2Configuration.MODEL_PROPERTY);
        if (pathStr == null
                || pathStr.isBlank()
                || policy.prefillBatchSize() <= 1
                || !(model.configuration() instanceof MuseGlimmerConfiguration targetCfg)
                || !BatchPrefillDecodeForwardPlan.gpuBackendSupportsDFlash2()) {
            return new long[] {0L, 0L};
        }
        Path dflashPath = Path.of(pathStr);
        if (!Files.isRegularFile(dflashPath)) {
            return new long[] {0L, 0L};
        }
        if (!ModelLoader.allProjectionsHaveType(modelFile, DataType.Q4_K)) {
            return new long[] {0L, 0L};
        }
        DFlash2Loader.DeviceFootprint footprint = DFlash2Loader.describeDeviceFootprint(dflashPath);
        DFlash2Configuration draftCfg = footprint.configuration();
        try {
            draftCfg.validateAgainst(targetCfg);
        } catch (RuntimeException incompatible) {
            return new long[] {0L, 0L};
        }
        if (!BatchPrefillDecodeForwardPlan.gpuSupportsConfigurations(draftCfg, targetCfg)) {
            return new long[] {0L, 0L};
        }
        long workspaceBytes =
                DFlash2Workspace.deviceWorkspaceBytes(draftCfg, targetCfg, policy.prefillBatchSize());
        return new long[] {footprint.deviceWeightBytes(), workspaceBytes};
    }

    /**
     * The scratch a plan under {@code policy} prepacks its projections through, or 0 when it
     * prepacks none: the same rule a plan applies ({@link WeightPrepacking#prepackedTypes}), asked
     * of the file's descriptors.
     */
    private static long prepackScratchBytes(
            Path modelFile, ArchitectureId architecture, ExecutionPolicy policy)
            throws IOException {
        Set<DataType> prepacked =
                TornadoPlanRegistry.provider(architecture)
                        .map(provider -> WeightPrepacking.prepackedTypes(provider, policy))
                        .orElse(Set.of());
        return ModelLoader.prepackedProjectionBytes(modelFile, prepacked);
    }

    private static KeyValueReservation keyValueReservation(
            ModelLoader.Description model, ModelOptions options, boolean lowerable) {
        return new KeyValueReservation(
                options.maxConcurrentSessions(),
                DelegatingModel.attachesSharedPool(
                        model.configuration().supportsSharedKvStorage(),
                        options.storageOptions(),
                        lowerable),
                KeyValueReservation.BLOCK_SIZE_TOKENS,
                options.storageOptions().usesFp16KeyValueCache());
    }

    /** What the family's batched prefill layers would allocate per session, if anything. */
    private static java.util.Optional<
                    org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace>
            workspace(
                    ModelLoader.Description model,
                    Path modelFile,
                    DataType weightType,
                    ModelOptions options,
                    ExecutionPolicy policy)
                    throws IOException {
        if (weightType == null || policy.prefillBatchSize() <= 1) {
            return java.util.Optional.empty();
        }
        boolean uniformLayerProjections =
                ModelLoader.allLayerProjectionsHaveType(modelFile, weightType);
        return TornadoPlanRegistry.provider(model.architecture())
                .flatMap(
                        provider ->
                                provider.batchPrefillWorkspace(
                                        weightType,
                                        uniformLayerProjections,
                                        model.configuration(),
                                        policy.prefillBatchSize(),
                                        policy,
                                        options.storageOptions().usesFp16KeyValueCache()));
    }

    /**
     * {@code policy} with where its batched prefill keeps decoded projections settled for this
     * load: resident only when one copy per session fits beside everything else predicted,
     * otherwise one per-chunk scratch, the smaller, even where that is predicted not to fit either:
     * the allocation then decides. The layers build what was chosen. A policy that pins the
     * residency is kept as it is.
     */
    static ExecutionPolicy resolveDecodedProjections(
            Path modelFile, int contextLength, ModelOptions options, ExecutionPolicy policy) {
        try {
            var model = ModelLoader.describe(modelFile, contextLength);
            var workspace = workspace(model, modelFile, model.weightType(), options, policy);
            if (workspace.isEmpty() || !workspace.get().hasResidencyChoice()) {
                return policy;
            }
            if (policy.decodedProjections() != ExecutionPolicy.DecodedProjections.BACKEND) {
                return policy;
            }
            MemoryPlan others = plan(model, modelFile, options, policy, false);
            boolean lowerable =
                    org.beehive.jitllm.backend.tornado.lowering.LoweredPlanSelection.mayHandle(
                            model.architecture(), model.weightType(), policy);
            boolean sharedPlan =
                    keyValueReservation(model, options, lowerable).pooled() && lowerable;
            int planCopies = sharedPlan ? 1 : options.maxConcurrentSessions();
            boolean resident =
                    TornadoMemoryModel.residentDecodedProjections(
                            policy,
                            workspace.get(),
                            others.predictedBudgetBytes(),
                            configuredBudgetBytes(),
                            planCopies);
            return withDecodedProjections(
                    policy,
                    resident
                            ? ExecutionPolicy.DecodedProjections.RESIDENT
                            : ExecutionPolicy.DecodedProjections.PER_CHUNK);
        } catch (IOException | RuntimeException unpredictable) {
            // A prediction that cannot be made leaves the backend's own rule.
            return policy;
        }
    }

    private static ExecutionPolicy withDecodedProjections(
            ExecutionPolicy policy, ExecutionPolicy.DecodedProjections decodedProjections) {
        return ExecutionPolicy.from(policy).decodedProjections(decodedProjections).build();
    }

    // @formatter:off
    /**
     * Whether a load under {@code policy} is predicted to fit the configured budget: not when an
     * exact plan exceeds it, nor when even the plan's lower bound does, at any confidence. Asked of
     * the device's default policy, which is resolved only once the model is loaded, to choose
     * between its candidates; it refuses nothing. A prediction that cannot be computed does not
     * count against a policy.
     *
     * <p>Example: Mistral-7B Q8_0 on Metal under a 14 GB budget: MLX's copies of the projections do
     * not fit beside the weights, so the default runs the JIT kernels.
     */
    // @formatter:on
    static boolean fits(
            Path modelFile, int contextLength, ModelOptions options, ExecutionPolicy policy) {
        try {
            ModelLoader.Description described = ModelLoader.describe(modelFile, contextLength);
            Configuration config = described.configuration();
            if (policy.prefillBatchSize() > 1) {
                int block = KeyValueReservation.BLOCK_SIZE_TOKENS;
                int singleLimit = config.largestAddressablePrivateContext(block, 1);
                int batchLimit =
                        config.largestAddressablePrivateContext(block, policy.prefillBatchSize());
                if (batchLimit < singleLimit && config.contextLength() > batchLimit) {
                    return false;
                }
            }
            MemoryPlan plan = plan(described, modelFile, options, policy, true);
            boolean exactOver =
                    plan.confidence() == MemoryPlan.Confidence.EXACT
                            && !plan.fitsConfiguredBudget();
            // Pooled KV bound into unshared legacy plans duplicates the full pool per plan on the
            // device (guaranteed, not conservative upper-bound uncertainty); include those copies
            // in lower-bound admission while keeping MemoryComponent.logicalBytes shared-once.
            long guaranteedKvDuplication =
                    plan.components().stream()
                            .filter(c -> c.bufferClass() == BufferClass.KV_CACHE)
                            .mapToLong(MemoryComponent::duplicationBytes)
                            .sum();
            boolean lowerBoundOver =
                    plan.exceedsConfiguredBudgetAtLowerBound()
                            || (plan.confidence() != MemoryPlan.Confidence.UNSUPPORTED
                                    && plan.configuredBudgetBytes() > 0
                                    && plan.logicalBytes() + guaranteedKvDuplication
                                            > plan.configuredBudgetBytes());
            return !exactOver && !lowerBoundOver;
        } catch (IOException | RuntimeException e) {
            return true;
        }
    }

    /**
     * The backend's configured budget, or 0 when it is not set.
     *
     * <p>Read from the same property the backend charges against, so the preflight and the
     * allocator are talking about one number. The budget is per device, so a model split across
     * several devices gets it once per device.
     */
    private static long configuredBudgetBytes() {
        return perDeviceBudgetBytes()
                * org.beehive.jitllm.runtime.backend.DeviceSplit.requestedDeviceCount();
    }

    private static long perDeviceBudgetBytes() {
        String configured = System.getProperty("tornado.device.memory");
        if (configured == null || configured.isBlank()) {
            return 0;
        }
        try {
            String value = configured.trim().toUpperCase(java.util.Locale.ROOT);
            if (value.endsWith("B") && value.length() > 2) {
                int prefix = "KMGTPE".indexOf(value.charAt(value.length() - 2));
                if (prefix >= 0) {
                    long unit = (long) Math.pow(1024, prefix + 1);
                    return Long.parseLong(value.substring(0, value.length() - 2)) * unit;
                }
                return Long.parseLong(value.substring(0, value.length() - 1));
            }
            return Long.parseLong(value);
        } catch (NumberFormatException e) {
            // The backend rejects this value too, and its own message is the clearer one.
            return 0;
        }
    }
}

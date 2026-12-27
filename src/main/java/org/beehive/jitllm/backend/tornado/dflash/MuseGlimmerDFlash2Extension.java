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

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Optional;
import java.util.function.IntFunction;
import org.beehive.jitllm.backend.tornado.TornadoVMMasterPlanBatchPrefillDecode;
import org.beehive.jitllm.backend.tornado.kernels.SmallBatchQ4KKernels;
import org.beehive.jitllm.backend.tornado.layers.PackedActivationTasks;
import org.beehive.jitllm.backend.tornado.layers.PrefillFragments;
import org.beehive.jitllm.backend.tornado.memory.SpeculativeMemoryFootprint;
import org.beehive.jitllm.backend.tornado.speculative.SpeculativePlanExtension;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.inference.speculative.SpeculativeDecoder;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2Configuration;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2DraftModel;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.tornado.MuseGlimmerTornadoWeights;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.loader.DFlash2Loader;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.beehive.jitllm.model.museglimmer.MuseGlimmer;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;

/**
 * {@link SpeculativePlanExtension} integrating experimental DFlash2 block-diffusion speculative
 * decoding onto Muse Glimmer's batched prefill/decode TornadoVM plan.
 */
public final class MuseGlimmerDFlash2Extension implements SpeculativePlanExtension {

    private static final System.Logger LOGGER =
            System.getLogger(MuseGlimmerDFlash2Extension.class.getName());

    private final MuseGlimmerState state;
    private final MuseGlimmerTornadoWeights targetWeights;
    private final MuseGlimmerConfiguration targetConfig;
    private final DFlash2Workspace workspace;
    private final MuseGlimmerDFlash2Graphs graphs;

    private MuseGlimmerDFlash2Extension(
            MuseGlimmerState state,
            MuseGlimmerTornadoWeights targetWeights,
            MuseGlimmerConfiguration targetConfig,
            DFlash2Workspace workspace,
            MuseGlimmerDFlash2Graphs graphs) {
        this.state = state;
        this.targetWeights = targetWeights;
        this.targetConfig = targetConfig;
        this.workspace = workspace;
        this.graphs = graphs;
    }

    /**
     * Loads and attaches a DFlash2 drafter to {@code workspace.speculative} when configured via
     * {@link DFlash2Configuration#MODEL_PROPERTY} (or {@link
     * DFlash2Configuration#LEGACY_MUSE_MODEL_PROPERTY}) and eligible on this model and device.
     */
    public static Optional<SpeculativePlanExtension> tryPrepare(
            MuseGlimmerState state, Model model, int batchSize, TornadoWorkspace workspace) {
        String pathStr = DFlash2Configuration.configuredModelPath();
        if (pathStr == null || !(model instanceof MuseGlimmer museGlimmer)) {
            return Optional.empty();
        }
        if (!(museGlimmer.weights() instanceof MuseGlimmerTornadoWeights targetWeights)) {
            return Optional.empty();
        }
        if (!allTargetProjectionsQ4K(targetWeights)) {
            LOGGER.log(
                    System.Logger.Level.WARNING,
                    "DFlash2 experimental GPU path requires all Muse Glimmer target projections"
                            + " and lm_head to be Q4_K (got base={0}, lm_head={1}); disabling"
                            + " DFlash2",
                    targetWeights.dataType(),
                    targetWeights.wclsByteArray != null
                            ? targetWeights.wclsByteArray.dataType()
                            : null);
            return Optional.empty();
        }
        if (!gpuBackendSupportsDFlash2()) {
            LOGGER.log(
                    System.Logger.Level.WARNING,
                    "DFlash2 experimental GPU path requires DP4A or matrix-fragment support;"
                            + " disabling DFlash2");
            return Optional.empty();
        }
        try {
            DFlash2DraftModel draft = DFlash2Loader.load(Path.of(pathStr), true);
            MuseGlimmerConfiguration targetCfg = museGlimmer.configuration();
            draft.configuration().validateAgainst(targetCfg);
            if (!gpuSupportsConfigurations(draft.configuration(), targetCfg)) {
                LOGGER.log(
                        System.Logger.Level.WARNING,
                        "DFlash2 experimental GPU kernels require headSize=128 (target={0},"
                                + " draft={1}) and blockSize<={2} (draft={3}); disabling DFlash2",
                        targetCfg.headSize(),
                        draft.configuration().headSize(),
                        SmallBatchQ4KKernels.MAX_BATCH,
                        draft.configuration().blockSize());
                return Optional.empty();
            }
            DFlash2Workspace dflash = new DFlash2Workspace(draft, targetCfg, batchSize);
            workspace.speculative = dflash;
            LOGGER.log(
                    System.Logger.Level.INFO,
                    "Loaded experimental DFlash2 drafter from {0}: {1}",
                    pathStr,
                    draft.configuration());
            return Optional.of(
                    new MuseGlimmerDFlash2Extension(state, targetWeights, targetCfg, dflash, null));
        } catch (IOException e) {
            throw new UncheckedIOException("Failed to load DFlash2 drafter from " + pathStr, e);
        }
    }

    /**
     * Metadata-only {@link SpeculativeMemoryFootprint} for preflight memory planning (excluding
     * host-only selector codebooks), or {@link SpeculativeMemoryFootprint#NONE} when disabled or
     * ineligible.
     */
    public static SpeculativeMemoryFootprint memoryFootprint(
            MuseGlimmerConfiguration targetCfg, Path modelFile, ExecutionPolicy policy)
            throws IOException {
        String pathStr = DFlash2Configuration.configuredModelPath();
        if (pathStr == null || policy.prefillBatchSize() <= 1 || !gpuBackendSupportsDFlash2()) {
            return SpeculativeMemoryFootprint.NONE;
        }
        Path dflashPath = Path.of(pathStr);
        if (!Files.isRegularFile(dflashPath)) {
            return SpeculativeMemoryFootprint.NONE;
        }
        if (!ModelLoader.allProjectionsHaveType(modelFile, DataType.Q4_K)) {
            return SpeculativeMemoryFootprint.NONE;
        }
        DFlash2Loader.DeviceFootprint footprint = DFlash2Loader.describeDeviceFootprint(dflashPath);
        DFlash2Configuration draftCfg = footprint.configuration();
        try {
            draftCfg.validateAgainst(targetCfg);
        } catch (RuntimeException incompatible) {
            return SpeculativeMemoryFootprint.NONE;
        }
        if (!gpuSupportsConfigurations(draftCfg, targetCfg)) {
            return SpeculativeMemoryFootprint.NONE;
        }
        long workspaceBytes =
                DFlash2Workspace.deviceWorkspaceBytes(
                        draftCfg, targetCfg, policy.prefillBatchSize());
        return new SpeculativeMemoryFootprint(
                "DFlash2", footprint.deviceWeightBytes(), workspaceBytes);
    }

    /**
     * Checks that every target projection tensor (all QKV/O/FFN/gate layers plus {@code wcls}) is
     * stored as {@code Q4_K}, preventing mixed-quant target models from being decoded as Q4_K by
     * DFlash2 verify kernels.
     */
    public static boolean allTargetProjectionsQ4K(MuseGlimmerTornadoWeights targetWeights) {
        if (targetWeights == null
                || targetWeights.wclsByteArray == null
                || targetWeights.wclsByteArray.dataType() != DataType.Q4_K) {
            return false;
        }
        List<TornadoTensor[]> roles = targetWeights.projections();
        if (roles.isEmpty()) {
            return false;
        }
        for (TornadoTensor[] role : roles) {
            if (role == null || role.length == 0) {
                return false;
            }
            for (TornadoTensor tensor : role) {
                if (tensor == null || tensor.dataType() != DataType.Q4_K) {
                    return false;
                }
            }
        }
        return true;
    }

    /** Whether the current GPU backend supports either DP4A or matrix-fragment DFlash2 kernels. */
    public static boolean gpuBackendSupportsDFlash2() {
        return PackedActivationTasks.enabled() || PrefillFragments.enabled();
    }

    /**
     * Checks GPU kernel dimension invariants not imposed on the general CPU reference engine: GPU
     * rotation/attention kernels are specialized for 128-wide heads and {@code blockSize <= 16}.
     */
    public static boolean gpuSupportsConfigurations(
            DFlash2Configuration draftCfg, MuseGlimmerConfiguration targetCfg) {
        return draftCfg.headSize() == 128
                && targetCfg.headSize() == 128
                && draftCfg.blockSize() <= SmallBatchQ4KKernels.MAX_BATCH;
    }

    /** Returns the built Muse Glimmer DFlash2 graph bundle (non-null after plan construction). */
    public MuseGlimmerDFlash2Graphs graphs() {
        return graphs;
    }

    /** Returns the DFlash2 device workspace owned by this extension. */
    public DFlash2Workspace workspace() {
        return workspace;
    }

    @Override
    public List<ImmutableTaskGraph> buildGraphs(GridScheduler scheduler, int relativeStartIndex) {
        MuseGlimmerDFlash2Graphs built =
                MuseGlimmerDFlash2Graphs.build(
                        state,
                        targetWeights,
                        targetConfig,
                        workspace,
                        scheduler,
                        relativeStartIndex);
        this.pendingGraphs = built;
        return built.graphs();
    }

    private MuseGlimmerDFlash2Graphs pendingGraphs;

    @Override
    public SpeculativePlanExtension withBaseGraphIndex(int baseGraphIndex) {
        MuseGlimmerDFlash2Graphs source = pendingGraphs != null ? pendingGraphs : graphs;
        return new MuseGlimmerDFlash2Extension(
                state,
                targetWeights,
                targetConfig,
                workspace,
                source.withBaseIndex(baseGraphIndex));
    }

    @Override
    public void warmUp(
            State execState,
            IntFunction<TornadoExecutionResult> graphExecutor,
            boolean captureCudaGraphs) {
        if (graphs == null) {
            return;
        }
        workspace.verifyX.clear();
        workspace.verifyInfo.set(0, 0);
        workspace.verifyInfo.set(1, 1);
        workspace.verifyInfo.set(2, execState.kvSlot);
        workspace.verifyInfo.set(3, 0);
        workspace.injectInfo.set(0, 0);
        workspace.injectInfo.set(1, 1);
        workspace.injectInfo.set(2, 0);
        workspace.injectInfo.set(3, 0);
        workspace.draftX.clear();
        workspace.draftInfo.set(0, 0);
        workspace.draftInfo.set(1, 2);
        workspace.draftInfo.set(2, 0);
        workspace.draftInfo.set(3, 0);
        workspace.draftLogitInfo.set(0, 0);
        workspace.draftLogitInfo.set(1, 1);
        workspace.draftLogitInfo.set(2, 0);
        workspace.draftLogitInfo.set(3, 0);
        for (int i = graphs.firstIdx(); i <= graphs.lastIdx(); i++) {
            graphExecutor.apply(i);
        }
        if (captureCudaGraphs) {
            // Second pass captures the HIP/CUDA graphs during prepare() so the first user
            // request replays at full steady-state speed with zero capture latency.
            for (int i = graphs.firstIdx(); i <= graphs.lastIdx(); i++) {
                graphExecutor.apply(i);
            }
        }
        workspace.resetKvTracking();
    }

    @Override
    public SpeculativeDecoder createDecoder(TornadoVMMasterPlanBatchPrefillDecode plan) {
        return MuseGlimmerDFlash2Runner.decoderFor(plan, graphs, workspace);
    }
}

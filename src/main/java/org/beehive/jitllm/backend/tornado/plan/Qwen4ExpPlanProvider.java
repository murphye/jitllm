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
import org.beehive.jitllm.backend.tornado.TensorCoreSupport;
import org.beehive.jitllm.backend.tornado.layers.FP16Projections;
import org.beehive.jitllm.backend.tornado.layers.PrefillFragments;
import org.beehive.jitllm.backend.tornado.layers.Qwen35BatchPrefillLayers;
import org.beehive.jitllm.backend.tornado.layers.Qwen35MoeBatchFeedForward;
import org.beehive.jitllm.backend.tornado.layers.Qwen4ExpExpertStaging;
import org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace;
import org.beehive.jitllm.backend.tornado.memory.SpeculativeMemoryFootprint;
import org.beehive.jitllm.backend.tornado.mtp.Qwen4ExpMtpExtension;
import org.beehive.jitllm.backend.tornado.ops.Target;
import org.beehive.jitllm.backend.tornado.plan.components.Qwen4ExpPlanComponents;
import org.beehive.jitllm.backend.tornado.plan.components.SingleTokenForwardPlanComponents;
import org.beehive.jitllm.backend.tornado.scheduling.BatchPrefillGemmPolicy;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspaces;
import org.beehive.jitllm.inference.speculative.mtp.MtpOptions;
import org.beehive.jitllm.inference.state.Qwen4ExpState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.loader.Qwen4ExpModelLoader;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen4exp.Qwen4Exp;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.runtime.backend.BackendId;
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
        if (MtpOptions.enabled()) {
            // Keep raw GGUF Q8_0/Q4_0 weights unprepacked when MTP small-batch verify graphs are
            // active so verify kernels read standard block layouts across CUDA and HIP alike.
            return Set.of();
        }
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
        if (stages > 1 && MtpOptions.enabled()) {
            return Optional.of(
                    "qwen4exp GPU MTP speculative decoding (-Djitllm.mtp=true) requires a single"
                            + " device; omit multi-GPU splitting or disable -Djitllm.mtp");
        }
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
                State.withKeyValueLayerRange(
                        firstLayer,
                        endLayer,
                        () ->
                                TornadoPlanProvider.super.stageState(
                                        model, session, firstLayer, endLayer, prefillBatchSize));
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

    @Override
    public Optional<String> q8_0KeyValueUnsupported(Combination c) {
        return Qwen35PlanProvider.q8_0KeyValueOn(c);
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

    /** The qwen35 attention kernels it runs read and write the FP16 cache on Metal too. */
    @Override
    public Optional<String> metalFp16KeyValueUnsupported(Combination c) {
        return Optional.empty();
    }

    @Override
    public SpeculativeMemoryFootprint speculativeMemoryFootprint(
            Configuration config, Path modelFile, ExecutionPolicy policy) throws IOException {
        if (!(config instanceof Qwen35Configuration q35) || modelFile == null) {
            return SpeculativeMemoryFootprint.NONE;
        }
        if (!MtpOptions.enabled()) {
            return SpeculativeMemoryFootprint.NONE;
        }
        return Qwen4ExpMtpExtension.memoryFootprint(q35, modelFile, policy);
    }

    @Override
    public long extraDeviceStateBytes(Configuration config, Path modelFile) throws IOException {
        if (!(config instanceof Qwen35Configuration q35) || modelFile == null) {
            return 0L;
        }
        Qwen4ExpHyperparameters hp =
                Qwen4ExpModelLoader.readHyperparameters(modelFile, q35.numberOfLayers());
        return deviceStateBytes(q35, hp);
    }

    /**
     * Exact device bytes allocated by {@code Qwen4ExpState} beyond {@code Qwen35State} for
     * single-token / persistent state: sparse-attention block keys ({@code wrapIndexBlockKeys}),
     * open-block ring ({@code wrapIndexRing}), PLE convolution history ({@code wrapPleHistory}),
     * and per-token hyper-connection / PLE / indexer scratch.
     */
    public static long deviceStateBytes(Qwen35Configuration config, Qwen4ExpHyperparameters hp) {
        int layers = config.numberOfLayers();
        long dim = config.dim();
        long hcDim = hp.hcDim(config.dim());
        long embDim = Math.max(1, hp.pleEmbeddingDim());
        long pleHist = Math.max(1, hp.pleConvHistory()) * hcDim;
        long singleTokenFloats =
                hcDim * 3L // wrapHcResidual, wrapHcNormed, wrapHcGate
                        + hp.hcLowRank()
                        + hp.hcCount()
                        + embDim
                        + hcDim * 4L // pleKey, pleQuery, pleGated, pleNormalized
                        + dim // pleValue
                        + pleHist;
        long bytes = singleTokenFloats * Float.BYTES;
        int blocks = hp.indexBlocks(layers, config.contextLength());
        if (blocks > 0) {
            long sparse = hp.sparseLayers(layers);
            long ratio = hp.largestCompressRatio(layers);
            long headDim = hp.indexerHeadDim();
            long indexerFloats =
                    (long) hp.indexerHeads() * headDim // wrapIndexQuery
                            + headDim // wrapIndexKey
                            + sparse * ratio * headDim // wrapIndexRing
                            + sparse * blocks * headDim // wrapIndexBlockKeys
                            + blocks; // wrapIndexScores
            long indexerInts = (hp.indexerTopK() / 2L + 1L) + 2L;
            bytes += indexerFloats * Float.BYTES + indexerInts * Integer.BYTES;
        }
        return bytes;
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
        if (!(config instanceof Qwen35Configuration q35) || batchSize <= 1 || modelFile == null) {
            return Optional.empty();
        }
        Qwen4ExpHyperparameters hp =
                Qwen4ExpModelLoader.readHyperparameters(modelFile, q35.numberOfLayers());
        long residentWeights =
                PrefillFragments.enabled() && batchSize % 128 == 0
                        ? Qwen4ExpModelLoader.residentQ8FragmentWeights(modelFile, q35, hp)
                        : 0L;
        return Optional.of(
                batchPrefillWorkspace(q35, hp, weights, batchSize, policy, residentWeights));
    }

    /**
     * Exact batched-prefill workspace for {@code qwen4exp}: hyper-connection & PLE chunk scratch,
     * tiled indexer score scratch ({@code min(batch, 64) * indexBlocks}), and (on HIP matrix
     * fragments) optional resident decoded FP16 trunk/hyper-connection projections.
     */
    public static BatchPrefillWorkspace batchPrefillWorkspace(
            Qwen35Configuration config,
            Qwen4ExpHyperparameters hp,
            DataType weights,
            int batchSize,
            ExecutionPolicy policy) {
        long residentWeights =
                (weights == DataType.Q8_0 || weights == DataType.IQ4_XS)
                                && PrefillFragments.enabled()
                                && batchSize % 128 == 0
                        ? hybridQ8FragmentWeights(config, hp)
                        : 0L;
        return batchPrefillWorkspace(config, hp, weights, batchSize, policy, residentWeights);
    }

    private static BatchPrefillWorkspace batchPrefillWorkspace(
            Qwen35Configuration config,
            Qwen4ExpHyperparameters hp,
            DataType weights,
            int batchSize,
            ExecutionPolicy policy,
            long residentWeights) {
        int layers = config.numberOfLayers();
        long dim = config.dim();
        long hcDim = hp.hcDim(config.dim());
        long embDim = Math.max(1, hp.pleEmbeddingDim());
        long batchFloats =
                (long) batchSize
                        * (hcDim * 7L // residual, normed, gate, pleKey/Query/Gated/Normalized
                                + hp.hcLowRank()
                                + hp.hcCount()
                                + embDim
                                + dim);
        long batchBytes = batchFloats * Float.BYTES;
        if (hcDim > config.hiddenDim()) {
            long padded = ((batchSize + 15L) / 16L) * 16L;
            batchBytes += padded * (hcDim - config.hiddenDim()) * Short.BYTES;
        }
        int blocks = hp.indexBlocks(layers, config.contextLength());
        if (blocks > 0) {
            long headDim = hp.indexerHeadDim();
            long scoreRows = Math.min(batchSize, TornadoWorkspaces.QWEN4_INDEX_SCORE_TILE_ROWS);
            long idxFloats =
                    (long) batchSize * hp.indexerHeads() * headDim
                            + (long) batchSize * headDim
                            + scoreRows * blocks;
            long idxInts = (long) batchSize * (hp.indexerTopK() / 2L + 1L) + batchSize + 3L;
            batchBytes += idxFloats * Float.BYTES + idxInts * Integer.BYTES;
        }
        Target target = Target.of(policy);
        boolean blasLtEligible =
                Qwen35BatchPrefillLayers.tensorCoresEnabled()
                        && !BatchPrefillGemmPolicy.simdgroup();
        boolean blasLtFp8 = blasLtEligible && target.fp8BlasLt() && batchSize % 16 == 0;
        boolean blasLtFp16 =
                blasLtEligible
                        && !blasLtFp8
                        && target.blasLt()
                        && !TensorCoreSupport.isInt8MmaCapable()
                        && Qwen35Configuration.dequantGemmWidth(batchSize);
        if (blasLtFp8 || blasLtFp16) {
            // BLASLt decodes one projection at a time into shared scratch + 32 MiB library
            // workspace and allocates no per-layer resident FP16 projection copies.
            long widestTrunkW =
                    Math.max(
                            Math.max(
                                    (long) config.queryGateDim() * dim,
                                    (long) config.deltaNetConvDim() * dim),
                            Math.max(
                                    (long) config.deltaNetValueDim() * dim,
                                    (long)
                                                    Math.max(
                                                            config.attentionOutputInputDim(),
                                                            config.deltaNetValueDim())
                                            * dim));
            long widestFrameW = hcDim * Math.max(hp.hcCount(), Math.max(hp.hcLowRank(), embDim));
            long widestTrunkIn =
                    Math.max(
                            dim,
                            Math.max(config.attentionOutputInputDim(), config.deltaNetValueDim()));
            long widestFrameIn = Math.max(hcDim, embDim);
            long widestOut =
                    Math.max(
                            Math.max(config.queryGateDim(), config.deltaNetConvDim()),
                            Math.max(Math.max(hcDim, hp.hcCount()), config.deltaNetValueDim()));
            long blasLtScratch;
            if (blasLtFp8) {
                // Trunk runs in FP8 (1 byte/elem); hyper-connection & PLE frame projections stay in
                // FP16 (2 bytes/elem) to preserve precision across serial residual-stream gates.
                blasLtScratch =
                        widestTrunkW
                                + (long) batchSize * widestTrunkIn
                                + widestFrameW * Short.BYTES
                                + (long) batchSize * widestFrameIn * Short.BYTES
                                + (long) batchSize * Float.BYTES
                                + (long) batchSize * widestOut * Short.BYTES
                                + (32L << 20);
            } else {
                long widestW = Math.max(widestTrunkW, widestFrameW);
                long widestIn = Math.max(widestTrunkIn, widestFrameIn);
                blasLtScratch =
                        widestW * Short.BYTES
                                + (long) batchSize * widestIn * Short.BYTES
                                + (long) batchSize * Float.BYTES
                                + (long) batchSize * widestOut * Short.BYTES
                                + (32L << 20);
            }
            return new BatchPrefillWorkspace(
                    0L, batchBytes + blasLtScratch, batchBytes + blasLtScratch);
        }
        long q8CublasFallback =
                Qwen35PlanProvider.q8CublasFallbackScratchBytes(
                        config, weights, batchSize, policy, false);
        if (q8CublasFallback > 0L) {
            // Q8_0 hipBLAS/cuBLAS fallback allocates wrapDequantScratchF32 and bypasses resident
            // FP16 fragment copies for Q8_0 trunk projections.
            return new BatchPrefillWorkspace(
                    0L, batchBytes + q8CublasFallback, batchBytes + q8CublasFallback);
        }
        if (residentWeights > 0L) {
            long residentBytes = FP16Projections.residentBytes(residentWeights);
            return new BatchPrefillWorkspace(
                    residentWeights, batchBytes + residentBytes, batchBytes);
        }
        return new BatchPrefillWorkspace(0L, batchBytes, batchBytes);
    }

    /**
     * Hybrid {@code qwen4exp} trunk, hyper-connection, and PLE weight elements matching {@code
     * q8FragmentShape} ({@code outputs % 128 == 0 && inputs % 32 == 0}), used when no GGUF file
     * descriptors are available (e.g. unit tests).
     */
    public static long hybridQ8FragmentWeights(
            Qwen35Configuration config, Qwen4ExpHyperparameters hp) {
        int dim = config.dim();
        int hcDim = hp.hcDim(dim);
        int maxInput = Math.max(config.hiddenDim(), hcDim);
        long attnPerLayer =
                fragmentWeight(dim, config.queryGateDim(), maxInput)
                        + 2L * fragmentWeight(dim, config.kvDim(), maxInput)
                        + fragmentWeight(config.attentionOutputInputDim(), dim, maxInput);
        long recPerLayer =
                fragmentWeight(dim, config.deltaNetConvDim(), maxInput)
                        + fragmentWeight(dim, config.deltaNetValueDim(), maxInput)
                        + 2L * fragmentWeight(dim, config.numberOfValueHeads(), maxInput)
                        + fragmentWeight(config.deltaNetValueDim(), dim, maxInput);
        long hcPerLayer =
                2L
                        * (fragmentWeight(hcDim, hp.hcLowRank(), maxInput)
                                + fragmentWeight(hp.hcLowRank(), hcDim, maxInput)
                                + fragmentWeight(hcDim, hp.hcCount(), maxInput));
        long total =
                (long) config.numberOfAttentionLayers() * attnPerLayer
                        + (long) config.recurrentLayerCount() * recPerLayer
                        + (long) config.numberOfLayers() * hcPerLayer;
        if (hp.hasPle()) {
            int embDim = hp.pleEmbeddingDim();
            total +=
                    fragmentWeight(embDim, hcDim, maxInput) + fragmentWeight(embDim, dim, maxInput);
        }
        return total;
    }

    private static long fragmentWeight(int inputs, int outputs, int maxInput) {
        return outputs % 128 == 0 && inputs % 32 == 0 && inputs <= maxInput
                ? (long) inputs * outputs
                : 0L;
    }
}

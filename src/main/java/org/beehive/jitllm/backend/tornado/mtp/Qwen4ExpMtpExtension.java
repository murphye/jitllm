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
package org.beehive.jitllm.backend.tornado.mtp;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Optional;
import java.util.function.IntFunction;
import org.beehive.jitllm.backend.tornado.TornadoVMMasterPlanBatchPrefillDecode;
import org.beehive.jitllm.backend.tornado.layers.Qwen4ExpExpertStaging;
import org.beehive.jitllm.backend.tornado.memory.SpeculativeMemoryFootprint;
import org.beehive.jitllm.backend.tornado.speculative.SpeculativePlanExtension;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.inference.speculative.SpeculativeDecoder;
import org.beehive.jitllm.inference.speculative.mtp.MtpOptions;
import org.beehive.jitllm.inference.state.Qwen4ExpState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.loader.Qwen4ExpModelLoader;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.model.qwen4exp.Qwen4Exp;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;

/**
 * {@link SpeculativePlanExtension} integrating native GPU Multi-Token Prediction ({@code
 * blk.<trunk>.nextn.*}) speculative decoding onto {@code qwen4exp}'s batched prefill/decode
 * TornadoVM plan.
 */
public final class Qwen4ExpMtpExtension implements SpeculativePlanExtension {

    private static final System.Logger LOGGER =
            System.getLogger(Qwen4ExpMtpExtension.class.getName());

    /** Maximum hyper-connection stream count supported by the fused {@code mtpEhProj*} kernels. */
    public static final int MAX_HC_STREAMS = 4;

    private final Qwen4ExpState state;
    private final Qwen4ExpTornadoWeights weights;
    private final Qwen35Configuration config;
    private final Qwen35Experts experts;
    private final Qwen4ExpHyperparameters hp;
    private final Qwen4ExpMtpWorkspace workspace;
    private final Qwen4ExpMtpGraphs graphs;
    private Qwen4ExpMtpGraphs pendingGraphs;

    private Qwen4ExpMtpExtension(
            Qwen4ExpState state,
            Qwen4ExpTornadoWeights weights,
            Qwen35Configuration config,
            Qwen35Experts experts,
            Qwen4ExpHyperparameters hp,
            Qwen4ExpMtpWorkspace workspace,
            Qwen4ExpMtpGraphs graphs) {
        this.state = state;
        this.weights = weights;
        this.config = config;
        this.experts = experts;
        this.hp = hp;
        this.workspace = workspace;
        this.graphs = graphs;
    }

    /**
     * Prepares and attaches a {@code qwen4exp} native GPU MTP extension when {@link
     * MtpOptions#enabled()} is true and the model carries a compatible {@code blk.<trunk>.nextn.*}
     * block.
     */
    public static Optional<SpeculativePlanExtension> tryPrepare(
            Qwen4ExpState state, Model model, int batchSize, TornadoWorkspace trunkWs) {
        if (!MtpOptions.enabled() || batchSize <= 1 || !(model instanceof Qwen4Exp qwen4)) {
            return Optional.empty();
        }
        if (!(qwen4.weights() instanceof Qwen4ExpTornadoWeights weights)) {
            return Optional.empty();
        }
        if (weights.nextn == null) {
            LOGGER.log(
                    System.Logger.Level.WARNING,
                    "jitllm.mtp=true requested, but this qwen4exp file carries no NextN/MTP block;"
                            + " continuing with standard decode");
            return Optional.empty();
        }
        Qwen35Configuration cfg = (Qwen35Configuration) qwen4.configuration();
        Qwen4ExpHyperparameters hp = qwen4.hyperparameters();
        if (cfg.numberOfHeadsKey() > 256) {
            LOGGER.log(
                    System.Logger.Level.WARNING,
                    "qwen4exp GPU MTP requires headDim <= 256 (got {0}); disabling MTP",
                    cfg.numberOfHeadsKey());
            return Optional.empty();
        }
        if (cfg.recurrentLayerCount() > 0 && cfg.headKeyDim() != cfg.headValueDim()) {
            LOGGER.log(
                    System.Logger.Level.WARNING,
                    "qwen4exp GPU MTP requires recurrent headKeyDim == headValueDim (got {0} vs"
                            + " {1}); disabling MTP",
                    cfg.headKeyDim(),
                    cfg.headValueDim());
            return Optional.empty();
        }
        if (hp.hcCount() > MAX_HC_STREAMS) {
            LOGGER.log(
                    System.Logger.Level.WARNING,
                    "qwen4exp GPU MTP requires hcCount <= {0} (got {1}); disabling MTP",
                    MAX_HC_STREAMS,
                    hp.hcCount());
            return Optional.empty();
        }
        if (Qwen4ExpExpertStaging.applies()) {
            LOGGER.log(
                    System.Logger.Level.WARNING,
                    "qwen4exp GPU MTP does not support unified-memory expert staging; pass"
                            + " -Djitllm.qwen4exp.stageExperts=false to run MTP, disabling MTP");
            return Optional.empty();
        }
        Optional<String> unsupported = unsupportedWeightsReason(weights, cfg, qwen4.experts(), hp);
        if (unsupported.isPresent()) {
            LOGGER.log(
                    System.Logger.Level.WARNING,
                    "qwen4exp GPU MTP disabled: {0}",
                    unsupported.get());
            return Optional.empty();
        }
        int draftTokens = MtpOptions.draftTokens();
        int nextnRatio =
                weights.nextn.indexer() != null && weights.nextn.compressRatio() > 0
                        ? weights.nextn.compressRatio()
                        : 0;
        Qwen4ExpMtpWorkspace mtp =
                new Qwen4ExpMtpWorkspace(
                        trunkWs, cfg, qwen4.experts(), hp, draftTokens, nextnRatio);
        trunkWs.speculative = mtp;
        LOGGER.log(
                System.Logger.Level.INFO,
                "Enabled qwen4exp native GPU MTP speculative decoding (blk.{0}, draftTokens={1},"
                        + " checkpoints={2} MiB{3})",
                weights.nextn.blockIndex(),
                draftTokens,
                mtp.checkpoints.totalBytes() / (1024L * 1024L),
                mtp.mtpIndexBlocks > 0 ? ", nextnSparse=true" : "");
        return Optional.of(
                new Qwen4ExpMtpExtension(state, weights, cfg, qwen4.experts(), hp, mtp, null));
    }

    /**
     * Validates that every trunk and NextN tensor layout read by MTP graphs has a matching kernel,
     * obeys fused-dispatch and F32-operand invariants, and matches the model's exact dimensions and
     * quantized row-width block alignment before any GPU kernel is launched.
     */
    public static Optional<String> unsupportedWeightsReason(
            Qwen4ExpTornadoWeights weights,
            Qwen35Configuration cfg,
            Qwen35Experts experts,
            Qwen4ExpHyperparameters hp) {
        Qwen4ExpTornadoWeights.Nextn nextn = weights.nextn;
        if (nextn == null) {
            return Optional.of("missing NextN block");
        }
        if (cfg.recurrentLayerCount() > 0 && cfg.headKeyDim() != cfg.headValueDim()) {
            return Optional.of(
                    "recurrent layers require headKeyDim == headValueDim (got "
                            + cfg.headKeyDim()
                            + " vs "
                            + cfg.headValueDim()
                            + ")");
        }
        int dim = cfg.dim();
        int hc = hp.hcCount();
        int hcDim = hp.hcDim(dim);
        int lowRank = hp.hcLowRank();
        int vocab = cfg.vocabularySize();
        int headDim = cfg.numberOfHeadsKey();
        int qGateDim = cfg.queryGateDim();
        int kvDim = cfg.kvDim();
        int attnDim = cfg.attentionOutputInputDim();
        int convDim = cfg.deltaNetConvDim();
        int valDim = cfg.deltaNetValueDim();
        int valHeads = cfg.numberOfValueHeads();
        long ropeElems = (long) cfg.contextLength() * (cfg.ropeDimensionCount() / 2);

        Optional<String> err =
                checkMatrix(
                                "token_embd",
                                weights.tokenEmbeddingTable,
                                dim,
                                vocab,
                                Qwen4ExpMtpExtension::isSupportedEmbeddingType)
                        .or(
                                () ->
                                        checkMatrix(
                                                "output",
                                                weights.wclsByteArray,
                                                dim,
                                                vocab,
                                                Qwen4ExpMtpExtension::isSupportedProjType))
                        .or(
                                () ->
                                        checkF32AtLeast(
                                                "freq_cis_real",
                                                weights.freq_cis_realFlat,
                                                ropeElems))
                        .or(
                                () ->
                                        checkF32AtLeast(
                                                "freq_cis_imag",
                                                weights.freq_cis_imagFlat,
                                                ropeElems))
                        .or(() -> checkF32Vec("nextn.enorm", nextn.enorm(), dim))
                        .or(() -> checkF32Vec("nextn.hnorm", nextn.hnorm(), hcDim))
                        .or(() -> checkEhProj("nextn.eh_proj", nextn.ehProj(), dim))
                        .or(
                                () ->
                                        checkHc(
                                                "output.hc_head",
                                                weights.hcHead,
                                                hcDim,
                                                lowRank,
                                                hc,
                                                false))
                        .or(
                                () ->
                                        checkHc(
                                                "nextn.hc_attn",
                                                nextn.hcAttn(),
                                                hcDim,
                                                lowRank,
                                                hc,
                                                true))
                        .or(() -> checkHc("nextn.hc_ffn", nextn.hcFfn(), hcDim, lowRank, hc, true))
                        .or(
                                () ->
                                        checkHc(
                                                "nextn.hc_head",
                                                nextn.hcHead(),
                                                hcDim,
                                                lowRank,
                                                hc,
                                                false));
        if (err.isPresent()) {
            return err;
        }
        if (nextn.indexer() != null) {
            err = checkIndexer("nextn.indexer", nextn.indexer(), dim, cfg, hp);
            if (err.isPresent()) {
                return err;
            }
        }
        if (weights.ple != null) {
            int embDim = hp.pleEmbeddingDim();
            err =
                    checkMatrix(
                                    "ple.key",
                                    weights.ple.key(),
                                    embDim,
                                    hcDim,
                                    Qwen4ExpMtpExtension::isSupportedProjType)
                            .or(
                                    () ->
                                            checkMatrix(
                                                    "ple.value",
                                                    weights.ple.value(),
                                                    embDim,
                                                    dim,
                                                    Qwen4ExpMtpExtension::isSupportedProjType))
                            .or(() -> checkF32Vec("ple.normKey", weights.ple.normKey(), hcDim))
                            .or(() -> checkF32Vec("ple.normQuery", weights.ple.normQuery(), hcDim))
                            .or(() -> checkF32Vec("ple.normConv", weights.ple.normConv(), hcDim))
                            .or(
                                    () ->
                                            checkF32Matrix(
                                                    "ple.conv1d",
                                                    weights.ple.conv1d(),
                                                    hp.pleConvKernel(),
                                                    hcDim));
            if (err.isPresent()) {
                return err;
            }
        }
        int trunkLayers = cfg.numberOfLayers();
        Qwen35ExpertWeights<TornadoTensor> expW = weights.experts();
        for (int l = 0; l < trunkLayers; l++) {
            final int layer = l;
            err =
                    checkHc(
                                    "blk." + layer + ".hc_attn",
                                    weights.hcAttn[layer],
                                    hcDim,
                                    lowRank,
                                    hc,
                                    true)
                            .or(
                                    () ->
                                            checkHc(
                                                    "blk." + layer + ".hc_ffn",
                                                    weights.hcFfn[layer],
                                                    hcDim,
                                                    lowRank,
                                                    hc,
                                                    true));
            if (err.isPresent()) {
                return err;
            }
            if (cfg.isRecurrentLayer(layer)) {
                err =
                        checkMatrix(
                                        "blk." + layer + ".ssm_qkv",
                                        weights.ssmQkv[layer],
                                        dim,
                                        convDim,
                                        Qwen4ExpMtpExtension::isSupportedProjType)
                                .or(
                                        () ->
                                                checkMatrix(
                                                        "blk." + layer + ".ssm_gate",
                                                        weights.ssmGate[layer],
                                                        dim,
                                                        valDim,
                                                        Qwen4ExpMtpExtension::isSupportedProjType))
                                .or(
                                        () ->
                                                checkMatrix(
                                                        "blk." + layer + ".ssm_alpha",
                                                        weights.ssmAlpha[layer],
                                                        dim,
                                                        valHeads,
                                                        Qwen4ExpMtpExtension::isSupportedProjType))
                                .or(
                                        () ->
                                                checkMatrix(
                                                        "blk." + layer + ".ssm_beta",
                                                        weights.ssmBeta[layer],
                                                        dim,
                                                        valHeads,
                                                        Qwen4ExpMtpExtension::isSupportedProjType))
                                .or(
                                        () ->
                                                checkMatrix(
                                                        "blk." + layer + ".ssm_out",
                                                        weights.ssmOut[layer],
                                                        valDim,
                                                        dim,
                                                        Qwen4ExpMtpExtension::isSupportedProjType))
                                .or(
                                        () ->
                                                checkF32Matrix(
                                                        "blk." + layer + ".ssm_conv1d",
                                                        weights.ssmConv1d[layer],
                                                        cfg.ssmConvKernel(),
                                                        convDim))
                                .or(
                                        () ->
                                                checkF32Vec(
                                                        "blk." + layer + ".ssm_dt_bias",
                                                        weights.ssmDtBias[layer],
                                                        valHeads))
                                .or(
                                        () ->
                                                checkF32Vec(
                                                        "blk." + layer + ".ssm_a",
                                                        weights.ssmA[layer],
                                                        valHeads))
                                .or(
                                        () ->
                                                checkF32Vec(
                                                        "blk." + layer + ".ssm_norm",
                                                        weights.ssmNorm[layer],
                                                        cfg.headValueDim()));
            } else {
                err = checkAttentionBlock(weights, layer, dim, qGateDim, kvDim, attnDim, headDim);
                if (err.isEmpty()
                        && weights.indexer != null
                        && layer < weights.indexer.length
                        && weights.indexer[layer] != null) {
                    err =
                            checkIndexer(
                                    "blk." + layer + ".indexer",
                                    weights.indexer[layer],
                                    dim,
                                    cfg,
                                    hp);
                }
            }
            if (err.isPresent()) {
                return err;
            }
            err = checkMoeBlock(expW, experts, layer, dim);
            if (err.isPresent()) {
                return err;
            }
        }
        int b = nextn.blockIndex();
        if (b < 0 || b >= weights.wqLayered.length) {
            return Optional.of("invalid NextN block index " + b);
        }
        return checkAttentionBlock(weights, b, dim, qGateDim, kvDim, attnDim, headDim)
                .or(() -> checkMoeBlock(expW, experts, b, dim));
    }

    private static Optional<String> checkAttentionBlock(
            Qwen4ExpTornadoWeights weights,
            int block,
            int dim,
            int qGateDim,
            int kvDim,
            int attnDim,
            int headDim) {
        String p = "blk." + block + ".";
        return checkMatrix(
                        p + "attn_q",
                        weights.wqLayered[block],
                        dim,
                        qGateDim,
                        Qwen4ExpMtpExtension::isSupportedProjType)
                .or(
                        () ->
                                checkMatrix(
                                        p + "attn_k",
                                        weights.wkLayered[block],
                                        dim,
                                        kvDim,
                                        Qwen4ExpMtpExtension::isSupportedProjType))
                .or(
                        () ->
                                checkMatrix(
                                        p + "attn_v",
                                        weights.wvLayered[block],
                                        dim,
                                        kvDim,
                                        Qwen4ExpMtpExtension::isSupportedProjType))
                .or(
                        () ->
                                checkMatrix(
                                        p + "attn_output",
                                        weights.woLayered[block],
                                        attnDim,
                                        dim,
                                        Qwen4ExpMtpExtension::isSupportedProjType))
                .or(() -> checkF32Vec(p + "attn_q_norm", weights.attnQNorm[block], headDim))
                .or(() -> checkF32Vec(p + "attn_k_norm", weights.attnKNorm[block], headDim));
    }

    private static Optional<String> checkIndexer(
            String name,
            Qwen4ExpTornadoWeights.Indexer indexer,
            int dim,
            Qwen35Configuration cfg,
            Qwen4ExpHyperparameters hp) {
        int idxHeads = hp.indexerHeads();
        int idxDim = hp.indexerHeadDim();
        if (cfg.ropeDimensionCount() > idxDim) {
            return Optional.of(
                    name
                            + " headDim ("
                            + idxDim
                            + ") must be >= ropeDimensionCount ("
                            + cfg.ropeDimensionCount()
                            + ")");
        }
        return checkMatrix(
                        name + ".query",
                        indexer.query(),
                        dim,
                        idxHeads * idxDim,
                        Qwen4ExpMtpExtension::isSupportedProjType)
                .or(
                        () ->
                                checkMatrix(
                                        name + ".key",
                                        indexer.key(),
                                        dim,
                                        idxDim,
                                        Qwen4ExpMtpExtension::isSupportedProjType))
                .or(() -> checkF32Vec(name + ".queryNorm", indexer.queryNorm(), idxDim))
                .or(() -> checkF32Vec(name + ".keyNorm", indexer.keyNorm(), idxDim));
    }

    private static Optional<String> checkHc(
            String name,
            Qwen4ExpTornadoWeights.HyperConnection hc,
            int hcDim,
            int lowRank,
            int hcCount,
            boolean requireInject) {
        if (hc == null) {
            return Optional.of("missing hyper-connection " + name);
        }
        Optional<String> err =
                checkF32Vec(name + ".norm", hc.norm(), hcDim)
                        .or(
                                () ->
                                        checkMatrix(
                                                name + ".down",
                                                hc.down(),
                                                hcDim,
                                                lowRank,
                                                Qwen4ExpMtpExtension::isSupportedProjType))
                        .or(
                                () ->
                                        checkMatrix(
                                                name + ".up",
                                                hc.up(),
                                                lowRank,
                                                hcDim,
                                                Qwen4ExpMtpExtension::isSupportedProjType));
        if (err.isPresent()) {
            return err;
        }
        if (requireInject || hc.inject() != null) {
            return checkMatrix(
                    name + ".inject",
                    hc.inject(),
                    hcDim,
                    hcCount,
                    Qwen4ExpMtpExtension::isSupportedProjType);
        }
        return Optional.empty();
    }

    private static Optional<String> checkMoeBlock(
            Qwen35ExpertWeights<TornadoTensor> expW, Qwen35Experts experts, int block, int dim) {
        int nExp = experts.count();
        int hidden = experts.hiddenDim();
        Optional<String> err =
                checkF32Matrix("blk." + block + ".router", expW.router()[block], dim, nExp)
                        .or(
                                () ->
                                        checkF32Vec(
                                                "blk." + block + ".sharedGateInput",
                                                expW.sharedGateInput()[block],
                                                dim));
        if (err.isPresent()) {
            return err;
        }
        TornadoTensor gateE = expW.gateExperts()[block];
        TornadoTensor upE = expW.upExperts()[block];
        TornadoTensor downE = expW.downExperts()[block];
        if (gateE == null || upE == null || downE == null) {
            return Optional.of("blk." + block + " missing routed expert tensor");
        }
        if (gateE.dataType() != upE.dataType()) {
            return Optional.of(
                    "blk."
                            + block
                            + " routed expert gate ("
                            + gateE.dataType()
                            + ") and up ("
                            + upE.dataType()
                            + ") must share one representation");
        }
        if (!isSupportedRoutedExpertType(gateE.dataType())) {
            return Optional.of(
                    "blk." + block + " unsupported routed gate/up type " + gateE.dataType());
        }
        if (!isSupportedRoutedExpertType(downE.dataType())) {
            return Optional.of(
                    "blk." + block + " unsupported routed down type " + downE.dataType());
        }
        long gateUpElems = (long) nExp * hidden * dim;
        if (dim % blockSize(gateE.dataType()) != 0
                || !hasShape(gateE.shape(), dim, hidden, nExp)
                || !hasShape(upE.shape(), dim, hidden, nExp)
                || !hasExactBacking(gateE, gateUpElems)
                || !hasExactBacking(upE, gateUpElems)) {
            return Optional.of(
                    "blk."
                            + block
                            + " routed gate/up dimensions or alignment incompatible with ["
                            + dim
                            + ", "
                            + hidden
                            + ", "
                            + nExp
                            + "] (got gate="
                            + gateE.shape()
                            + ", up="
                            + upE.shape()
                            + ")");
        }
        long downElems = (long) nExp * dim * hidden;
        if (hidden % blockSize(downE.dataType()) != 0
                || !hasShape(downE.shape(), hidden, dim, nExp)
                || !hasExactBacking(downE, downElems)) {
            return Optional.of(
                    "blk."
                            + block
                            + " routed down dimensions or alignment incompatible with ["
                            + hidden
                            + ", "
                            + dim
                            + ", "
                            + nExp
                            + "] (got "
                            + downE.shape()
                            + ")");
        }
        int shared = experts.sharedHiddenDim();
        if (shared > 0) {
            return checkMatrix(
                            "blk." + block + ".sharedGate",
                            expW.sharedGate()[block],
                            dim,
                            shared,
                            Qwen4ExpMtpExtension::isSupportedProjType)
                    .or(
                            () ->
                                    checkMatrix(
                                            "blk." + block + ".sharedUp",
                                            expW.sharedUp()[block],
                                            dim,
                                            shared,
                                            Qwen4ExpMtpExtension::isSupportedProjType))
                    .or(
                            () ->
                                    checkMatrix(
                                            "blk." + block + ".sharedDown",
                                            expW.sharedDown()[block],
                                            shared,
                                            dim,
                                            Qwen4ExpMtpExtension::isSupportedProjType));
        }
        return Optional.empty();
    }

    private static Optional<String> checkF32Vec(String name, TornadoTensor t, long expectedElems) {
        if (!isF32(t)) {
            return Optional.of(name + " must be F32 (got " + typeOf(t) + ")");
        }
        if (!hasShape(t.shape(), expectedElems) || !hasExactBacking(t, expectedElems)) {
            return Optional.of(
                    name
                            + " expected 1D F32 shape ["
                            + expectedElems
                            + "] (got shape "
                            + t.shape()
                            + ", backing "
                            + t.asFloatArray().getSize()
                            + ")");
        }
        return Optional.empty();
    }

    private static Optional<String> checkF32Matrix(
            String name, TornadoTensor t, int dim0, int dim1) {
        if (!isF32(t)) {
            return Optional.of(name + " must be F32 (got " + typeOf(t) + ")");
        }
        long expected = (long) dim0 * dim1;
        if (!hasShape(t.shape(), dim0, dim1) || !hasExactBacking(t, expected)) {
            return Optional.of(
                    name
                            + " expected 2D F32 shape ["
                            + dim0
                            + ", "
                            + dim1
                            + "] (got shape "
                            + t.shape()
                            + ", backing "
                            + t.asFloatArray().getSize()
                            + ")");
        }
        return Optional.empty();
    }

    private static Optional<String> checkF32AtLeast(String name, TornadoTensor t, long minElems) {
        if (!isF32(t)) {
            return Optional.of(name + " must be F32 (got " + typeOf(t) + ")");
        }
        if (t.shape().elementCount() < minElems || t.asFloatArray().getSize() < minElems) {
            return Optional.of(
                    name + " requires at least " + minElems + " elements (got " + t.shape() + ")");
        }
        return Optional.empty();
    }

    private static Optional<String> checkEhProj(String name, TornadoTensor t, int dim) {
        if (t == null || !isSupportedEhProjType(t.dataType())) {
            return Optional.of("unsupported " + name + " type " + typeOf(t));
        }
        int bs = blockSize(t.dataType());
        if (dim % bs != 0) {
            return Optional.of(name + " requires dim (" + dim + ") divisible by " + bs);
        }
        long expected = 2L * dim * dim;
        if (!hasShape(t.shape(), 2L * dim, dim) || !hasExactBacking(t, expected)) {
            return Optional.of(
                    name
                            + " expected shape ["
                            + (2L * dim)
                            + ", "
                            + dim
                            + "] (got "
                            + t.shape()
                            + ")");
        }
        return Optional.empty();
    }

    private static Optional<String> checkMatrix(
            String name,
            TornadoTensor t,
            int inDim,
            int outDim,
            java.util.function.Predicate<DataType> allowed) {
        if (t == null || !allowed.test(t.dataType())) {
            return Optional.of("unsupported " + name + " type " + typeOf(t));
        }
        int bs = blockSize(t.dataType());
        if (inDim % bs != 0) {
            return Optional.of(
                    name
                            + " input width ("
                            + inDim
                            + ") must be divisible by "
                            + bs
                            + " for "
                            + t.dataType());
        }
        long expected = (long) inDim * outDim;
        if (!hasShape(t.shape(), inDim, outDim) || !hasExactBacking(t, expected)) {
            return Optional.of(
                    name
                            + " expected shape ["
                            + inDim
                            + ", "
                            + outDim
                            + "] (got "
                            + t.shape()
                            + ")");
        }
        return Optional.empty();
    }

    private static boolean hasShape(Shape shape, long... expected) {
        if (shape == null || shape.rank() != expected.length) {
            return false;
        }
        for (int i = 0; i < expected.length; i++) {
            if (shape.dimension(i) != expected[i]) {
                return false;
            }
        }
        return true;
    }

    private static boolean hasExactBacking(TornadoTensor t, long expectedElems) {
        if (t == null || t.shape().elementCount() != expectedElems) {
            return false;
        }
        DataType dt = t.dataType();
        return switch (dt) {
            case F32 -> t.asFloatArray().getSize() == expectedElems;
            case F16 -> t.asHalfFloatArray().getSize() == expectedElems;
            default -> {
                int bs = blockSize(dt);
                yield expectedElems % bs == 0
                        && t.asByteArray().getSize() == expectedQuantBytes(dt, expectedElems);
            }
        };
    }

    private static int blockSize(DataType dt) {
        return switch (dt) {
            case Q8_0, Q4_0, Q4_1, Q5_0 -> 32;
            case Q4_K, Q5_K, Q6_K, IQ4_XS -> 256;
            case F16, F32 -> 1;
            default -> 32;
        };
    }

    private static long expectedQuantBytes(DataType dt, long elems) {
        return switch (dt) {
            case Q8_0 -> (elems / 32) * 34L;
            case Q4_0 -> (elems / 32) * 18L;
            case Q4_1 -> (elems / 32) * 20L;
            case Q5_0 -> (elems / 32) * 22L;
            case Q4_K -> (elems / 256) * 144L;
            case Q5_K -> (elems / 256) * 176L;
            case Q6_K -> (elems / 256) * 210L;
            case IQ4_XS -> (elems / 256) * 136L;
            default -> -1L;
        };
    }

    private static boolean isF32(TornadoTensor t) {
        return t != null && t.dataType() == DataType.F32;
    }

    private static String typeOf(TornadoTensor t) {
        return t == null ? "null" : String.valueOf(t.dataType());
    }

    private static boolean isSupportedEhProjType(DataType dt) {
        return switch (dt) {
            case Q4_0, Q8_0, F16 -> true;
            default -> false;
        };
    }

    private static boolean isSupportedRoutedExpertType(DataType dt) {
        return switch (dt) {
            case IQ4_XS, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K -> true;
            default -> false;
        };
    }

    private static boolean isSupportedProjType(DataType dt) {
        return switch (dt) {
            case Q8_0, Q4_0, F16, F32, Q6_K, Q5_K, Q4_K, IQ4_XS -> true;
            default -> false;
        };
    }

    private static boolean isSupportedEmbeddingType(DataType dt) {
        return switch (dt) {
            case Q8_0, Q4_0, Q4_1, Q4_K, Q5_0, Q5_K, Q6_K, F16 -> true;
            default -> false;
        };
    }

    /**
     * Metadata-only {@link SpeculativeMemoryFootprint} for preflight memory sizing when {@link
     * MtpOptions#enabled()} is true and {@code modelFile} passes all MTP runtime eligibility checks
     * (read once via {@link Qwen4ExpModelLoader#inspectMtpMetadata} without leaking file channels).
     */
    public static SpeculativeMemoryFootprint memoryFootprint(
            Qwen35Configuration config, Path modelFile, ExecutionPolicy policy) throws IOException {
        if (!MtpOptions.enabled()
                || policy.prefillBatchSize() <= 1
                || modelFile == null
                || config.numberOfHeadsKey() > 256
                || (config.recurrentLayerCount() > 0
                        && config.headKeyDim() != config.headValueDim())
                || Qwen4ExpExpertStaging.applies()) {
            return SpeculativeMemoryFootprint.NONE;
        }
        Qwen4ExpModelLoader.MtpMetadata meta =
                Qwen4ExpModelLoader.inspectMtpMetadata(modelFile, config, MAX_HC_STREAMS);
        if (!meta.eligible()) {
            return SpeculativeMemoryFootprint.NONE;
        }
        long workspaceBytes =
                Qwen4ExpMtpWorkspace.deviceWorkspaceBytes(
                        config,
                        meta.experts(),
                        meta.hyperparameters(),
                        MtpOptions.draftTokens(),
                        meta.hasNextnIndexer());
        return new SpeculativeMemoryFootprint(
                "qwen4exp-MTP", meta.nextnDeviceWeightBytes(), workspaceBytes);
    }

    public Qwen4ExpMtpGraphs graphs() {
        return graphs;
    }

    public Qwen4ExpMtpWorkspace workspace() {
        return workspace;
    }

    @Override
    public List<ImmutableTaskGraph> buildGraphs(GridScheduler scheduler, int relativeStartIndex) {
        Qwen4ExpMtpGraphs built =
                Qwen4ExpMtpGraphs.build(
                        state,
                        weights,
                        config,
                        experts,
                        hp,
                        workspace,
                        scheduler,
                        relativeStartIndex);
        this.pendingGraphs = built;
        return built.graphs();
    }

    @Override
    public SpeculativePlanExtension withBaseGraphIndex(int baseGraphIndex) {
        Qwen4ExpMtpGraphs source = pendingGraphs != null ? pendingGraphs : graphs;
        return new Qwen4ExpMtpExtension(
                state,
                weights,
                config,
                experts,
                hp,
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
        workspace.verifyPleEmbedding.clear();
        workspace.verifyInfo.set(0, 0);
        workspace.verifyInfo.set(1, 1);
        workspace.verifyInfo.set(2, execState.kvSlot);
        workspace.verifyInfo.set(3, workspace.draftTokens);
        if (execState.workspace.wrapIndexDenseRows != null) {
            execState.workspace.wrapIndexDenseRows.set(0, 0);
            execState.workspace.wrapIndexDenseRows.set(1, 1);
            execState.workspace.wrapIndexDenseRows.set(2, execState.kvSlot);
        }
        workspace.checkpoints.setRollbackSlot(0);
        workspace.copyHcInfo.set(0, 0);
        workspace.copyHcInfo.set(1, 1);
        workspace.mtpEmbed.clear();
        workspace.kvUpdateInfo.set(0, 0);
        workspace.kvUpdateInfo.set(1, 1);
        workspace.kvUpdateInfo.set(2, 0);
        workspace.kvUpdateInfo.set(3, 0);
        workspace.draftInfo.set(0, 0);
        workspace.draftInfo.set(1, 1);
        workspace.draftInfo.set(2, 0);
        workspace.draftInfo.set(3, 0);

        for (int i = graphs.firstIdx(); i <= graphs.lastIdx(); i++) {
            graphExecutor.apply(i);
        }
        if (captureCudaGraphs) {
            for (int i = graphs.firstIdx(); i <= graphs.lastIdx(); i++) {
                graphExecutor.apply(i);
            }
        }
        workspace.resetSequenceState();
    }

    @Override
    public SpeculativeDecoder createDecoder(TornadoVMMasterPlanBatchPrefillDecode plan) {
        return Qwen4ExpMtpRunner.decoderFor(plan, graphs, workspace);
    }
}

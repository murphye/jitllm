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
package org.beehive.jitllm.model.loader;

import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.util.Map;
import java.util.Optional;
import org.beehive.jitllm.auxiliary.Pair;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensorLoader;
import org.beehive.jitllm.format.DataTypeMapping;
import org.beehive.jitllm.format.GGMLRepack;
import org.beehive.jitllm.format.GGMLTensorEntry;
import org.beehive.jitllm.format.GGMLType;
import org.beehive.jitllm.format.GGUF;
import org.beehive.jitllm.inference.speculative.mtp.MtpOptions;
import org.beehive.jitllm.inference.weights.Weights;
import org.beehive.jitllm.inference.weights.standard.Qwen35MoeStandardWeights;
import org.beehive.jitllm.inference.weights.standard.Qwen4ExpStandardWeights;
import org.beehive.jitllm.inference.weights.standard.Qwen4ExpStandardWeights.HyperConnection;
import org.beehive.jitllm.inference.weights.standard.Qwen4ExpStandardWeights.Indexer;
import org.beehive.jitllm.inference.weights.standard.Qwen4ExpStandardWeights.Ple;
import org.beehive.jitllm.inference.weights.tornado.Qwen35MoeTornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.model.qwen35.Qwen35;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.model.qwen35moe.Qwen35Moe;
import org.beehive.jitllm.model.qwen4exp.Qwen4Exp;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.LongIndexedTensor;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.beehive.jitllm.tokenizer.Tokenizer;

// @formatter:off
/**
 * Loads a {@code qwen4exp} model: the {@code qwen35moe} trunk and experts under this architecture's
 * keys, without the trunk's RMSNorm weights, plus the hyper-connection, indexer and PLE tensors.
 *
 * <p>On the accelerator the fused projections are copied into tensors of their own, the PLE table
 * stays on the host, and the indexer is loaded only for a context longer than its top-k: up to
 * that, every complete block fits the budget and dense attention is exactly the selection.
 *
 * <p>Mirrors llama.cpp's {@code llama_model_qwen4exp::load_arch_hparams} and {@code
 * load_arch_tensors}, including the checks it makes before any weight is read.
 */
// @formatter:on
public final class Qwen4ExpModelLoader extends Qwen35MoeModelLoader {

    private static final System.Logger LOGGER =
            System.getLogger(Qwen4ExpModelLoader.class.getName());

    private static final String ARCH = "qwen4exp";

    /** Read with the configuration, before the weights and the model need it. */
    private Qwen4ExpHyperparameters hyperparameters;

    public Qwen4ExpModelLoader(
            FileChannel fileChannel, GGUF gguf, int contextLength, boolean useTornadovm) {
        super(fileChannel, gguf, contextLength, useTornadovm);
    }

    /** Its 19 GiB of weights fit a 24 GiB Mac only as the file's own pages. */
    @Override
    protected boolean mapsWeightsReadOnly() {
        return true;
    }

    /**
     * Reads {@code qwen4exp} hyperparameters directly from GGUF headers without loading weights or
     * retaining open file descriptors, for preflight memory sizing.
     */
    public static Qwen4ExpHyperparameters readHyperparameters(Path modelFile, int layers)
            throws IOException {
        GGUF gguf = GGUF.readMetadataOnly(modelFile);
        return readHyperparameters(gguf.getMetadata(), layers);
    }

    /** Reads {@code qwen4exp} MoE expert dimensions from GGUF metadata for preflight sizing. */
    public static Qwen35Experts readExperts(Path modelFile) throws IOException {
        GGUF gguf = GGUF.readMetadataOnly(modelFile);
        return readExperts(gguf.getMetadata());
    }

    private static Qwen35Experts readExperts(Map<String, Object> md) {
        String p = md.get("general.architecture") + ".";
        return new Qwen35Experts(
                ((Number) md.get(p + "expert_count")).intValue(),
                ((Number) md.get(p + "expert_used_count")).intValue(),
                ((Number) md.get(p + "expert_feed_forward_length")).intValue(),
                md.containsKey(p + "expert_shared_feed_forward_length")
                        ? ((Number) md.get(p + "expert_shared_feed_forward_length")).intValue()
                        : 0);
    }

    /**
     * Single-read metadata summary for {@code qwen4exp} GPU MTP memory preflight, sharing the same
     * completeness, representation, shape, and block-alignment eligibility checks enforced at
     * runtime preparation without opening or leaking multiple GGUF file channels.
     */
    public record MtpMetadata(
            boolean eligible,
            Qwen35Experts experts,
            Qwen4ExpHyperparameters hyperparameters,
            boolean hasNextnIndexer,
            long nextnDeviceWeightBytes) {

        static final MtpMetadata INELIGIBLE = new MtpMetadata(false, null, null, false, 0L);
    }

    /**
     * Inspects {@code modelFile} once via {@link GGUF#readMetadataOnly(Path)} and evaluates whether
     * native GPU MTP will attach at runtime, along with its exact device weight footprint.
     */
    public static MtpMetadata inspectMtpMetadata(
            Path modelFile, Qwen35Configuration config, int maxHcStreams) throws IOException {
        if (modelFile == null
                || config.numberOfNextnLayers() < 1
                || config.numberOfHeadsKey() > 256
                || (config.recurrentLayerCount() > 0
                        && config.headKeyDim() != config.headValueDim())) {
            return MtpMetadata.INELIGIBLE;
        }
        GGUF gguf = GGUF.readMetadataOnly(modelFile);
        int layers = config.numberOfLayers();
        Qwen4ExpHyperparameters hp = readHyperparameters(gguf.getMetadata(), layers);
        if (hp.hcCount() > maxHcStreams) {
            return MtpMetadata.INELIGIBLE;
        }
        Qwen35Experts experts = readExperts(gguf.getMetadata());
        Map<String, GGUF.GGUFTensorInfo> infos = gguf.getTensorInfos();
        if (mtpMetadataUnsupportedReason(infos, config, experts, hp).isPresent()) {
            return MtpMetadata.INELIGIBLE;
        }
        String prefix = "blk." + layers + ".";
        boolean hasIdx = hasValidNextnIndexerInfos(infos, prefix, config, hp);
        long weightBytes = computeNextnDeviceWeightBytes(infos, config, hp, hasIdx);
        return new MtpMetadata(true, experts, hp, hasIdx, weightBytes);
    }

    /**
     * Metadata-only byte size of the optional {@code blk.<trunk>.*} NextN/MTP device weights in
     * {@code modelFile}, or {@code 0} if the file carries no MTP block. Excludes {@code
     * blk.<trunk>.indexer.*} when NextN runs dense (missing/invalid indexer, {@code
     * resolvedNextnCompressRatio == 0}, {@code ropeDimensionCount > indexerHeadDim}, or {@code
     * contextLength <= hp.indexerTopK()}).
     */
    public static long nextnDeviceWeightBytes(
            Path modelFile, Qwen35Configuration config, Qwen4ExpHyperparameters hp)
            throws IOException {
        if (config.numberOfNextnLayers() < 1) {
            return 0L;
        }
        GGUF gguf = GGUF.readMetadataOnly(modelFile);
        Map<String, GGUF.GGUFTensorInfo> infos = gguf.getTensorInfos();
        String prefix = "blk." + config.numberOfLayers() + ".";
        if (!infos.containsKey(prefix + "nextn.eh_proj.weight")) {
            return 0L;
        }
        return computeNextnDeviceWeightBytes(
                infos, config, hp, hasValidNextnIndexerInfos(infos, prefix, config, hp));
    }

    private static boolean hasValidNextnIndexerInfos(
            Map<String, GGUF.GGUFTensorInfo> infos,
            String blk,
            Qwen35Configuration cfg,
            Qwen4ExpHyperparameters hp) {
        return hp.resolvedNextnCompressRatio(cfg.numberOfLayers()) > 0
                && cfg.contextLength() > hp.indexerTopK()
                && cfg.ropeDimensionCount() <= hp.indexerHeadDim()
                && hasNextnIndexerInfos(infos, blk)
                && checkInfoIndexer(infos, blk + "indexer.", cfg.dim(), cfg, hp).isEmpty();
    }

    private static long computeNextnDeviceWeightBytes(
            Map<String, GGUF.GGUFTensorInfo> infos,
            Qwen35Configuration config,
            Qwen4ExpHyperparameters hp,
            boolean hasCompleteIndexer) {
        String prefix = "blk." + config.numberOfLayers() + ".";
        boolean loadIndexer =
                hasCompleteIndexer
                        && hp.resolvedNextnCompressRatio(config.numberOfLayers()) > 0
                        && config.contextLength() > hp.indexerTopK();
        long bytes = 0L;
        for (Map.Entry<String, GGUF.GGUFTensorInfo> e : infos.entrySet()) {
            String name = e.getKey();
            if (!name.startsWith(prefix)) {
                continue;
            }
            GGUF.GGUFTensorInfo info = e.getValue();
            long elems = tensorElements(info);
            if (name.contains(".indexer.")) {
                if (!loadIndexer) {
                    continue;
                }
                // Indexer projections/norms are uploaded as F32 on the device.
                bytes += elems * Float.BYTES;
            } else {
                GGMLType type = info.ggmlType();
                bytes += (elems / type.getBlockSize()) * type.getTypeSize();
            }
        }
        return bytes;
    }

    /** Whether {@code modelFile} carries the {@code blk.<trunk>.nextn.eh_proj.weight} MTP head. */
    public static boolean hasNextnBlock(Path modelFile, Qwen35Configuration config)
            throws IOException {
        if (config.numberOfNextnLayers() < 1) {
            return false;
        }
        GGUF gguf = GGUF.readMetadataOnly(modelFile);
        return gguf.getTensorInfos()
                .containsKey("blk." + config.numberOfLayers() + ".nextn.eh_proj.weight");
    }

    /** Whether {@code modelFile} carries all four {@code blk.<trunk>.indexer.*} tensors. */
    public static boolean hasNextnIndexer(Path modelFile, Qwen35Configuration config)
            throws IOException {
        if (config.numberOfNextnLayers() < 1) {
            return false;
        }
        GGUF gguf = GGUF.readMetadataOnly(modelFile);
        return hasNextnIndexerInfos(gguf.getTensorInfos(), "blk." + config.numberOfLayers() + ".");
    }

    private static boolean hasNextnIndexerInfos(
            Map<String, GGUF.GGUFTensorInfo> infos, String blk) {
        return infos.containsKey(blk + "indexer.q_proj.weight")
                && infos.containsKey(blk + "indexer.k_proj.weight")
                && infos.containsKey(blk + "indexer.q_norm.weight")
                && infos.containsKey(blk + "indexer.k_norm.weight");
    }

    /**
     * Metadata-level mirror of {@code Qwen4ExpMtpExtension.unsupportedWeightsReason}: validates
     * presence, loaded device {@link DataType}, element counts, and quantized block alignment for
     * every trunk and NextN tensor so memory preflight matches runtime eligibility.
     */
    private static Optional<String> mtpMetadataUnsupportedReason(
            Map<String, GGUF.GGUFTensorInfo> infos,
            Qwen35Configuration cfg,
            Qwen35Experts experts,
            Qwen4ExpHyperparameters hp) {
        int dim = cfg.dim();
        int hc = hp.hcCount();
        int hcDim = hp.hcDim(dim);
        int lowRank = hp.hcLowRank();
        int vocab = cfg.vocabularySize();
        int layers = cfg.numberOfLayers();
        String nb = "blk." + layers + ".";
        if (cfg.recurrentLayerCount() > 0 && cfg.headKeyDim() != cfg.headValueDim()) {
            return Optional.of("recurrent headKeyDim != headValueDim");
        }

        Optional<String> err =
                checkInfoMatrix(
                        infos,
                        "token_embd.weight",
                        dim,
                        vocab,
                        Qwen4ExpModelLoader::isSupportedMtpEmbedding);
        if (err.isPresent()) {
            return err;
        }
        String outName = infos.containsKey("output.weight") ? "output.weight" : "token_embd.weight";
        err = checkInfoMatrix(infos, outName, dim, vocab, Qwen4ExpModelLoader::isSupportedMtpProj);
        if (err.isPresent()) {
            return err;
        }
        err =
                checkInfoF32Vec(infos, nb + "nextn.enorm.weight", dim)
                        .or(() -> checkInfoF32Vec(infos, nb + "nextn.hnorm.weight", hcDim))
                        .or(() -> checkInfoEhProj(infos, nb + "nextn.eh_proj.weight", dim))
                        .or(() -> checkInfoHc(infos, "output_hc_", hcDim, lowRank, hc, false))
                        .or(() -> checkInfoHc(infos, nb + "hc_attn_", hcDim, lowRank, hc, true))
                        .or(() -> checkInfoHc(infos, nb + "hc_ffn_", hcDim, lowRank, hc, true))
                        .or(
                                () ->
                                        checkInfoHc(
                                                infos,
                                                nb + "nextn.hc_head_",
                                                hcDim,
                                                lowRank,
                                                hc,
                                                false));
        if (err.isPresent()) {
            return err;
        }
        // Optional NextN indexer falls back to dense NextN at runtime if absent, misshapen, or
        // narrower than ropeDimensionCount (see hasValidNextnIndexerInfos), so it never
        // disqualifies dense MTP eligibility here.
        if (hp.hasPle()) {
            String pb = "blk." + hp.pleLayer() + ".";
            int embDim = hp.pleEmbeddingDim();
            err =
                    checkInfoMatrix(
                                    infos,
                                    pb + "ple_key.weight",
                                    embDim,
                                    hcDim,
                                    Qwen4ExpModelLoader::isSupportedMtpProj)
                            .or(
                                    () ->
                                            checkInfoMatrix(
                                                    infos,
                                                    pb + "ple_value.weight",
                                                    embDim,
                                                    dim,
                                                    Qwen4ExpModelLoader::isSupportedMtpProj))
                            .or(() -> checkInfoF32Vec(infos, pb + "ple_norm_key.weight", hcDim))
                            .or(() -> checkInfoF32Vec(infos, pb + "ple_norm_query.weight", hcDim))
                            .or(() -> checkInfoF32Vec(infos, pb + "ple_norm_conv.weight", hcDim))
                            .or(
                                    () ->
                                            checkInfoPresentShape(
                                                    infos,
                                                    pb + "ple_conv1d.weight",
                                                    hp.pleConvKernel(),
                                                    hcDim));
            if (err.isPresent()) {
                return err;
            }
        }
        int convDim = cfg.deltaNetConvDim();
        int valDim = cfg.deltaNetValueDim();
        int valHeads = cfg.numberOfValueHeads();
        int qGateDim = cfg.queryGateDim();
        int kvDim = cfg.kvDim();
        int attnDim = cfg.attentionOutputInputDim();
        int headDim = cfg.numberOfHeadsKey();
        for (int l = 0; l < layers; l++) {
            String blk = "blk." + l + ".";
            err =
                    checkInfoHc(infos, blk + "hc_attn_", hcDim, lowRank, hc, true)
                            .or(
                                    () ->
                                            checkInfoHc(
                                                    infos,
                                                    blk + "hc_ffn_",
                                                    hcDim,
                                                    lowRank,
                                                    hc,
                                                    true));
            if (err.isPresent()) {
                return err;
            }
            if (cfg.isRecurrentLayer(l)) {
                err =
                        checkInfoSplitOrSingle(
                                        infos,
                                        blk + "attn_qkv.weight",
                                        blk + "attn_gate.weight",
                                        blk + "attn_qkv_gate.weight",
                                        dim,
                                        convDim,
                                        valDim,
                                        Qwen4ExpModelLoader::isSupportedMtpProj)
                                .or(
                                        () ->
                                                checkInfoSplitOrSingle(
                                                        infos,
                                                        blk + "ssm_beta.weight",
                                                        blk + "ssm_alpha.weight",
                                                        blk + "ssm_beta_alpha.weight",
                                                        dim,
                                                        valHeads,
                                                        valHeads,
                                                        Qwen4ExpModelLoader::isSupportedMtpProj))
                                .or(
                                        () ->
                                                checkInfoMatrix(
                                                        infos,
                                                        blk + "ssm_out.weight",
                                                        valDim,
                                                        dim,
                                                        Qwen4ExpModelLoader::isSupportedMtpProj))
                                .or(
                                        () ->
                                                checkInfoF32Matrix(
                                                        infos,
                                                        blk + "ssm_conv1d.weight",
                                                        cfg.ssmConvKernel(),
                                                        convDim))
                                .or(() -> checkInfoF32Vec(infos, blk + "ssm_dt.bias", valHeads))
                                .or(() -> checkInfoF32Vec(infos, blk + "ssm_a", valHeads))
                                .or(
                                        () ->
                                                checkInfoF32Vec(
                                                        infos,
                                                        blk + "ssm_norm.weight",
                                                        cfg.headValueDim()));
            } else {
                err = checkInfoAttention(infos, blk, dim, qGateDim, kvDim, attnDim, headDim);
                if (err.isEmpty()
                        && cfg.contextLength() > hp.indexerTopK()
                        && hp.isSparseAttention(l)) {
                    err = checkInfoIndexer(infos, blk + "indexer.", dim, cfg, hp);
                }
            }
            if (err.isPresent()) {
                return err;
            }
            err = checkInfoMoe(infos, blk, experts, dim);
            if (err.isPresent()) {
                return err;
            }
        }
        return checkInfoAttention(infos, nb, dim, qGateDim, kvDim, attnDim, headDim)
                .or(() -> checkInfoMoe(infos, nb, experts, dim));
    }

    private static Optional<String> checkInfoAttention(
            Map<String, GGUF.GGUFTensorInfo> infos,
            String blk,
            int dim,
            int qGateDim,
            int kvDim,
            int attnDim,
            int headDim) {
        return checkInfoMatrix(
                        infos,
                        blk + "attn_q.weight",
                        dim,
                        qGateDim,
                        Qwen4ExpModelLoader::isSupportedMtpProj)
                .or(
                        () ->
                                checkInfoMatrix(
                                        infos,
                                        blk + "attn_k.weight",
                                        dim,
                                        kvDim,
                                        Qwen4ExpModelLoader::isSupportedMtpProj))
                .or(
                        () ->
                                checkInfoMatrix(
                                        infos,
                                        blk + "attn_v.weight",
                                        dim,
                                        kvDim,
                                        Qwen4ExpModelLoader::isSupportedMtpProj))
                .or(
                        () ->
                                checkInfoMatrix(
                                        infos,
                                        blk + "attn_output.weight",
                                        attnDim,
                                        dim,
                                        Qwen4ExpModelLoader::isSupportedMtpProj))
                .or(() -> checkInfoF32Vec(infos, blk + "attn_q_norm.weight", headDim))
                .or(() -> checkInfoF32Vec(infos, blk + "attn_k_norm.weight", headDim));
    }

    private static Optional<String> checkInfoHc(
            Map<String, GGUF.GGUFTensorInfo> infos,
            String prefix,
            int hcDim,
            int lowRank,
            int hc,
            boolean inject) {
        Optional<String> err =
                checkInfoF32Vec(infos, prefix + "norm.weight", hcDim)
                        .or(
                                () ->
                                        checkInfoMatrix(
                                                infos,
                                                prefix + "up.weight",
                                                lowRank,
                                                hcDim,
                                                Qwen4ExpModelLoader::isSupportedMtpProj));
        if (err.isPresent()) {
            return err;
        }
        if (inject) {
            return checkInfoSplitOrSingle(
                    infos,
                    prefix + "down.weight",
                    prefix + "inject.weight",
                    prefix + "down_inject.weight",
                    hcDim,
                    lowRank,
                    hc,
                    Qwen4ExpModelLoader::isSupportedMtpProj);
        }
        return checkInfoMatrix(
                infos,
                prefix + "down.weight",
                hcDim,
                lowRank,
                Qwen4ExpModelLoader::isSupportedMtpProj);
    }

    private static Optional<String> checkInfoIndexer(
            Map<String, GGUF.GGUFTensorInfo> infos,
            String prefix,
            int dim,
            Qwen35Configuration cfg,
            Qwen4ExpHyperparameters hp) {
        int idxHeads = hp.indexerHeads();
        int idxDim = hp.indexerHeadDim();
        if (cfg.ropeDimensionCount() > idxDim) {
            return Optional.of(prefix + " headDim smaller than ropeDimensionCount");
        }
        return checkInfoPresentShape(infos, prefix + "q_proj.weight", dim, (long) idxHeads * idxDim)
                .or(() -> checkInfoPresentShape(infos, prefix + "k_proj.weight", dim, idxDim))
                .or(() -> checkInfoPresentShape(infos, prefix + "q_norm.weight", idxDim))
                .or(() -> checkInfoPresentShape(infos, prefix + "k_norm.weight", idxDim));
    }

    private static Optional<String> checkInfoMoe(
            Map<String, GGUF.GGUFTensorInfo> infos, String blk, Qwen35Experts experts, int dim) {
        int nExp = experts.count();
        int hidden = experts.hiddenDim();
        Optional<String> err =
                checkInfoF32Matrix(infos, blk + "ffn_gate_inp.weight", dim, nExp)
                        .or(() -> checkInfoF32Vec(infos, blk + "ffn_gate_inp_shexp.weight", dim));
        if (err.isPresent()) {
            return err;
        }
        GGUF.GGUFTensorInfo gateE = infos.get(blk + "ffn_gate_exps.weight");
        GGUF.GGUFTensorInfo upE = infos.get(blk + "ffn_up_exps.weight");
        GGUF.GGUFTensorInfo downE = infos.get(blk + "ffn_down_exps.weight");
        if (gateE == null || upE == null || downE == null) {
            return Optional.of(blk + " missing routed expert tensor");
        }
        DataType gateDt = deviceLoadedDataType(gateE.ggmlType());
        DataType upDt = deviceLoadedDataType(upE.ggmlType());
        DataType downDt = deviceLoadedDataType(downE.ggmlType());
        if (gateDt == null || gateDt != upDt || !isSupportedMtpRoutedExpert(gateDt)) {
            return Optional.of(blk + " unsupported/mismatched routed gate/up type");
        }
        if (downDt == null || !isSupportedMtpRoutedExpert(downDt)) {
            return Optional.of(blk + " unsupported routed down type");
        }
        if (dim % mtpBlockSize(gateDt) != 0
                || !hasShape(gateE.dimensions(), dim, hidden, nExp)
                || !hasShape(upE.dimensions(), dim, hidden, nExp)) {
            return Optional.of(blk + " incompatible routed gate/up dimensions");
        }
        if (hidden % mtpBlockSize(downDt) != 0
                || !hasShape(downE.dimensions(), hidden, dim, nExp)) {
            return Optional.of(blk + " incompatible routed down dimensions");
        }
        int shared = experts.sharedHiddenDim();
        if (shared > 0) {
            return checkInfoMatrix(
                            infos,
                            blk + "ffn_gate_shexp.weight",
                            dim,
                            shared,
                            Qwen4ExpModelLoader::isSupportedMtpProj)
                    .or(
                            () ->
                                    checkInfoMatrix(
                                            infos,
                                            blk + "ffn_up_shexp.weight",
                                            dim,
                                            shared,
                                            Qwen4ExpModelLoader::isSupportedMtpProj))
                    .or(
                            () ->
                                    checkInfoMatrix(
                                            infos,
                                            blk + "ffn_down_shexp.weight",
                                            shared,
                                            dim,
                                            Qwen4ExpModelLoader::isSupportedMtpProj));
        }
        return Optional.empty();
    }

    private static Optional<String> checkInfoSplitOrSingle(
            Map<String, GGUF.GGUFTensorInfo> infos,
            String firstName,
            String secondName,
            String mergedName,
            int inDim,
            int firstRows,
            int secondRows,
            java.util.function.Predicate<DataType> allowed) {
        if (infos.containsKey(firstName) && infos.containsKey(secondName)) {
            return checkInfoMatrix(infos, firstName, inDim, firstRows, allowed)
                    .or(() -> checkInfoMatrix(infos, secondName, inDim, secondRows, allowed));
        }
        return checkInfoMatrix(infos, mergedName, inDim, firstRows + secondRows, allowed);
    }

    private static Optional<String> checkInfoF32Vec(
            Map<String, GGUF.GGUFTensorInfo> infos, String name, long expectedElems) {
        GGUF.GGUFTensorInfo info = infos.get(name);
        if (info == null) {
            return Optional.of("missing " + name);
        }
        if (deviceLoadedDataType(info.ggmlType()) != DataType.F32) {
            return Optional.of(name + " must be F32");
        }
        if (!hasShape(info.dimensions(), expectedElems)) {
            return Optional.of(name + " shape mismatch");
        }
        return Optional.empty();
    }

    private static Optional<String> checkInfoF32Matrix(
            Map<String, GGUF.GGUFTensorInfo> infos, String name, int dim0, int dim1) {
        GGUF.GGUFTensorInfo info = infos.get(name);
        if (info == null) {
            return Optional.of("missing " + name);
        }
        if (deviceLoadedDataType(info.ggmlType()) != DataType.F32) {
            return Optional.of(name + " must be F32");
        }
        if (!hasShape(info.dimensions(), dim0, dim1)) {
            return Optional.of(name + " shape mismatch");
        }
        return Optional.empty();
    }

    private static Optional<String> checkInfoPresentShape(
            Map<String, GGUF.GGUFTensorInfo> infos, String name, long... expectedDims) {
        GGUF.GGUFTensorInfo info = infos.get(name);
        if (info == null || !hasShape(info.dimensions(), expectedDims)) {
            return Optional.of(name + " missing or shape mismatch");
        }
        return Optional.empty();
    }

    private static Optional<String> checkInfoEhProj(
            Map<String, GGUF.GGUFTensorInfo> infos, String name, int dim) {
        GGUF.GGUFTensorInfo info = infos.get(name);
        if (info == null) {
            return Optional.of("missing " + name);
        }
        DataType dt = deviceLoadedDataType(info.ggmlType());
        if (dt == null || !(dt == DataType.Q4_0 || dt == DataType.Q8_0 || dt == DataType.F16)) {
            return Optional.of("unsupported " + name + " type");
        }
        if (dim % mtpBlockSize(dt) != 0 || !hasShape(info.dimensions(), 2L * dim, dim)) {
            return Optional.of(name + " incompatible dimensions");
        }
        return Optional.empty();
    }

    private static Optional<String> checkInfoMatrix(
            Map<String, GGUF.GGUFTensorInfo> infos,
            String name,
            int inDim,
            int outDim,
            java.util.function.Predicate<DataType> allowed) {
        GGUF.GGUFTensorInfo info = infos.get(name);
        if (info == null) {
            return Optional.of("missing " + name);
        }
        DataType dt = deviceLoadedDataType(info.ggmlType());
        if (dt == null || !allowed.test(dt)) {
            return Optional.of("unsupported " + name + " type");
        }
        if (inDim % mtpBlockSize(dt) != 0 || !hasShape(info.dimensions(), inDim, outDim)) {
            return Optional.of(name + " incompatible dimensions");
        }
        return Optional.empty();
    }

    private static boolean hasShape(int[] dims, long... expected) {
        if (dims == null || dims.length != expected.length) {
            return false;
        }
        for (int i = 0; i < expected.length; i++) {
            if (dims[i] != expected[i]) {
                return false;
            }
        }
        return true;
    }

    private static long tensorElements(GGUF.GGUFTensorInfo info) {
        long elems = 1L;
        for (int d : info.dimensions()) {
            elems *= d;
        }
        return elems;
    }

    private static DataType deviceLoadedDataType(GGMLType ggmlType) {
        GGMLType repacked = GGMLRepack.loadedType(ggmlType, ARCH);
        return switch (repacked) {
            case F32 -> DataType.F32;
            case F16, BF16 -> DataType.F16;
            case Q8_0 -> DataType.Q8_0;
            case Q4_0 -> DataType.Q4_0;
            case Q4_1 -> DataType.Q4_1;
            case Q5_0 -> DataType.Q5_0;
            case Q4_K -> DataType.Q4_K;
            case Q5_K -> DataType.Q5_K;
            case Q6_K -> DataType.Q6_K;
            case IQ4_XS -> DataType.IQ4_XS;
            case MXFP4 -> DataType.MXFP4;
            default -> null;
        };
    }

    private static int mtpBlockSize(DataType dt) {
        return switch (dt) {
            case Q8_0, Q4_0, Q4_1, Q5_0 -> 32;
            case Q4_K, Q5_K, Q6_K, IQ4_XS -> 256;
            case F16, F32 -> 1;
            default -> 32;
        };
    }

    private static boolean isSupportedMtpProj(DataType dt) {
        return switch (dt) {
            case Q8_0, Q4_0, F16, F32, Q6_K, Q5_K, Q4_K, IQ4_XS -> true;
            default -> false;
        };
    }

    private static boolean isSupportedMtpRoutedExpert(DataType dt) {
        return switch (dt) {
            case IQ4_XS, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K -> true;
            default -> false;
        };
    }

    private static boolean isSupportedMtpEmbedding(DataType dt) {
        return switch (dt) {
            case Q8_0, Q4_0, Q4_1, Q4_K, Q5_0, Q5_K, Q6_K, F16 -> true;
            default -> false;
        };
    }

    /**
     * Total weight elements across all {@code qwen4exp} trunk, hyper-connection, and PLE
     * projections in {@code modelFile} that materialize as {@code Q8_0} and satisfy {@code
     * Qwen35BatchPrefillLayers}'s matrix-fragment resident-FP16 dispatch conditions ({@code outputs
     * % 128 == 0}, {@code inputs % 32 == 0}, and input fits the FP16 activation staging).
     * Metadata-only: never loads tensor bytes.
     */
    public static long residentQ8FragmentWeights(
            Path modelFile, Qwen35Configuration config, Qwen4ExpHyperparameters hp)
            throws IOException {
        GGUF gguf = GGUF.readMetadataOnly(modelFile);
        Map<String, GGUF.GGUFTensorInfo> infos = gguf.getTensorInfos();
        int dim = config.dim();
        int hcDim = hp.hcDim(dim);
        int maxInput = Math.max(config.hiddenDim(), hcDim);
        long total = 0L;
        for (int l = 0; l < config.numberOfLayers(); l++) {
            String blk = "blk." + l + ".";
            if (config.isRecurrentLayer(l)) {
                total +=
                        q8FragmentElements(
                                infos,
                                dim,
                                config.deltaNetConvDim(),
                                maxInput,
                                blk + "attn_qkv.weight",
                                blk + "attn_qkv_gate.weight");
                total +=
                        q8FragmentElements(
                                infos,
                                dim,
                                config.deltaNetValueDim(),
                                maxInput,
                                blk + "attn_gate.weight",
                                blk + "attn_qkv_gate.weight");
                total +=
                        q8FragmentElements(
                                infos,
                                dim,
                                config.numberOfValueHeads(),
                                maxInput,
                                blk + "ssm_alpha.weight",
                                blk + "ssm_beta_alpha.weight");
                total +=
                        q8FragmentElements(
                                infos,
                                dim,
                                config.numberOfValueHeads(),
                                maxInput,
                                blk + "ssm_beta.weight",
                                blk + "ssm_beta_alpha.weight");
                total +=
                        q8FragmentElements(
                                infos,
                                config.deltaNetValueDim(),
                                dim,
                                maxInput,
                                blk + "ssm_out.weight");
            } else {
                total +=
                        q8FragmentElements(
                                infos, dim, config.queryGateDim(), maxInput, blk + "attn_q.weight");
                total +=
                        q8FragmentElements(
                                infos, dim, config.kvDim(), maxInput, blk + "attn_k.weight");
                total +=
                        q8FragmentElements(
                                infos, dim, config.kvDim(), maxInput, blk + "attn_v.weight");
                total +=
                        q8FragmentElements(
                                infos,
                                config.attentionOutputInputDim(),
                                dim,
                                maxInput,
                                blk + "attn_output.weight");
            }
            for (String kind : new String[] {"hc_attn_", "hc_ffn_"}) {
                total +=
                        q8FragmentElements(
                                infos,
                                hcDim,
                                hp.hcLowRank(),
                                maxInput,
                                blk + kind + "down.weight",
                                blk + kind + "down_inject.weight");
                total +=
                        q8FragmentElements(
                                infos, hp.hcLowRank(), hcDim, maxInput, blk + kind + "up.weight");
                total +=
                        q8FragmentElements(
                                infos,
                                hcDim,
                                hp.hcCount(),
                                maxInput,
                                blk + kind + "inject.weight",
                                blk + kind + "down_inject.weight");
            }
            if (hp.hasPle() && l == hp.pleLayer()) {
                int embDim = hp.pleEmbeddingDim();
                total += q8FragmentElements(infos, embDim, hcDim, maxInput, blk + "ple_key.weight");
                total += q8FragmentElements(infos, embDim, dim, maxInput, blk + "ple_value.weight");
            }
        }
        return total;
    }

    private static long q8FragmentElements(
            Map<String, GGUF.GGUFTensorInfo> infos,
            int inputs,
            int outputs,
            int maxInput,
            String... candidateNames) {
        if (outputs % 128 != 0 || inputs % 32 != 0 || inputs > maxInput) {
            return 0L;
        }
        for (String name : candidateNames) {
            GGUF.GGUFTensorInfo info = infos.get(name);
            if (info == null) {
                continue;
            }
            if (info.ggmlType() == GGMLType.Q8_0) {
                return (long) inputs * outputs;
            }
            return 0L;
        }
        return 0L;
    }

    @Override
    protected Qwen35Configuration createConfiguration(Map<String, Object> metadata) {
        Qwen35Configuration config = super.createConfiguration(metadata);
        this.hyperparameters = readHyperparameters(metadata, config.numberOfLayers());
        return config.withDenseAttentionLimit(hyperparameters.indexerTopK());
    }

    // @formatter:off
    private static Qwen4ExpHyperparameters readHyperparameters(
            Map<String, Object> metadata, int layers) {
        String p = ARCH + ".";

        int hcCount = intOf(metadata, p + "hyper_connection.count");
        int hcLowRank = intOf(metadata, p + "hyper_connection.low_rank");
        // A count of one has nothing to mix; every reference implementation refuses it.
        require(hcCount > 1, p + "hyper_connection.count must be greater than one, got " + hcCount);
        require(hcLowRank > 0, p + "hyper_connection.low_rank must be greater than zero");

        int indexerHeads = intOf(metadata, p + "attention.indexer.head_count");
        int indexerHeadDim = intOf(metadata, p + "attention.indexer.key_length");
        int indexerTopK = intOf(metadata, p + "attention.indexer.top_k");
        require(
                indexerHeads > 0 && indexerHeadDim > 0 && indexerTopK > 0,
                p + "attention.indexer.* must all be greater than zero");
        Object rawRatios = metadata.get(p + "attention.compress_ratios");
        int[] ratios = perLayer(rawRatios, layers);
        int nextnRatio = nextnRatioOf(rawRatios, layers);
        // One block size for the whole model, above one, dividing the budget into whole blocks.
        int kpool = 0;
        for (int r : ratios) {
            require(r >= 0 && r <= 64, p + "attention.compress_ratios entries must be in [0, 64]");
            if (r != 0) {
                require(
                        kpool == 0 || r == kpool,
                        "QSA layers must share one compress ratio, got " + kpool + " and " + r);
                kpool = r;
            }
        }
        require(
                kpool == 0 || (kpool > 1 && indexerTopK % kpool == 0),
                "QSA needs a compress ratio above 1 that divides the budget, got "
                        + kpool
                        + " and "
                        + indexerTopK);
        if (nextnRatio > 0
                && (nextnRatio > 64 || nextnRatio == 1 || indexerTopK % nextnRatio != 0)) {
            LOGGER.log(
                    System.Logger.Level.WARNING,
                    "Ignoring unsupported optional NextN attention.compress_ratios entry {0}"
                            + " (indexerTopK={1}); NextN will run dense",
                    nextnRatio,
                    indexerTopK);
            nextnRatio = 0;
        } else if (nextnRatio < -1) {
            LOGGER.log(
                    System.Logger.Level.WARNING,
                    "Ignoring negative optional NextN attention.compress_ratios entry {0};"
                            + " NextN will run dense",
                    nextnRatio);
            nextnRatio = 0;
        }

        int pleLayer = -1;
        int ngram = 0;
        int perGram = 0;
        int convKernel = 0;
        int eos = 0;
        int headDim = 0;
        long[] multipliers = new long[0];
        long[] offsets = new long[0];
        long[] vocabSizes = new long[0];

        int[] pleLayers = intsOf(metadata.get(p + "ple.layers"));
        if (pleLayers != null && pleLayers.length > 0) {
            // One set of hash constants, so one module.
            require(
                    pleLayers.length == 1,
                    p + "ple.layers lists " + pleLayers.length + " layers; only one is supported");
            pleLayer = pleLayers[0];
            require(
                    pleLayer >= 0 && pleLayer < layers,
                    "PLE layer " + pleLayer + " is out of range");
            ngram = intOf(metadata, p + "ple.ngram_size");
            perGram = intOf(metadata, p + "ple.heads_per_ngram");
            convKernel = intOf(metadata, p + "ple.conv_kernel");
            eos = intOf(metadata, p + "ple.eos_token_id");
            headDim = intOf(metadata, p + "embedding_length_per_layer_input");
            require(ngram >= 2 && ngram <= 8, "PLE n-gram size " + ngram + " is out of range");
            require(convKernel > 0, p + "ple.conv_kernel must be greater than zero");
            require(headDim > 0, p + "embedding_length_per_layer_input must be greater than zero");
            int heads = (ngram - 1) * perGram;
            require(heads > 0 && heads <= 64, "PLE head count " + heads + " is out of range");

            multipliers = longsOf(metadata.get(p + "ple.layer_multipliers"));
            offsets = longsOf(metadata.get(p + "ple.head_offsets"));
            vocabSizes = longsOf(metadata.get(p + "ple.head_vocab_sizes"));
            // A short array leaves a zero tail the hash silently drops.
            require(multipliers.length >= ngram, p + "ple.layer_multipliers is too short");
            require(offsets.length >= heads, p + "ple.head_offsets is too short");
            require(vocabSizes.length >= heads, p + "ple.head_vocab_sizes is too short");
            for (int h = 0; h < heads; h++) {
                require(
                        vocabSizes[h] > 0
                                && offsets[h] >= 0
                                && offsets[h] + vocabSizes[h] <= Integer.MAX_VALUE,
                        "PLE head " + h + " range does not fit the int32 row index");
            }
        }

        return new Qwen4ExpHyperparameters(
                hcCount,
                hcLowRank,
                indexerHeads,
                indexerHeadDim,
                indexerTopK,
                ratios,
                nextnRatio,
                pleLayer,
                ngram,
                perGram,
                convKernel,
                eos,
                headDim,
                multipliers,
                offsets,
                vocabSizes);
    }

    // @formatter:on

    /**
     * {@code qwen4exp} may state its layer kinds as {@code attention.recurrent_layers} rather than
     * as an interval. This trunk configuration expresses only the periodic pattern, so an explicit
     * list is accepted when it is one, and refused by name otherwise.
     */
    /**
     * The tensors of a {@code qwen4exp} file the accelerator never holds: the PLE n-gram table,
     * gathered on the host a row per token (10.7 GiB as IQ4_NL), and the multi-token-prediction
     * blocks after the trunk, which nothing runs. Any other file has none.
     */
    static java.util.function.Predicate<String> hostOnlyTensors(Map<String, Object> metadata) {
        if (!"qwen4exp".equals(metadata.get("general.architecture"))) {
            return name -> false;
        }
        Object blocks = metadata.get("qwen4exp.block_count");
        Object nextn = metadata.get("qwen4exp.nextn_predict_layers");
        int trunk =
                blocks instanceof Number b
                        ? b.intValue() - (nextn instanceof Number n ? n.intValue() : 0)
                        : Integer.MAX_VALUE;
        return name -> {
            if (name.startsWith("per_layer_token_embd.")) {
                return true;
            }
            if (!name.startsWith("blk.")) {
                return false;
            }
            int dot = name.indexOf('.', 4);
            return dot > 4 && Integer.parseInt(name.substring(4, dot)) >= trunk;
        };
    }

    @Override
    protected int fullAttentionInterval(Map<String, Object> metadata, String prefix) {
        Object interval = metadata.get(prefix + "full_attention_interval");
        Object listed = metadata.get(prefix + "attention.recurrent_layers");
        if (listed == null) {
            return interval == null ? 4 : ((Number) interval).intValue();
        }
        boolean[] recurrent = booleansOf(listed);
        // The list covers the MTP blocks too, which are full attention by construction; the
        // pattern is a property of the trunk only.
        int trunk = recurrent.length;
        Object blocks = metadata.get(prefix + "block_count");
        Object nextn = metadata.get(prefix + "nextn_predict_layers");
        if (blocks instanceof Number b) {
            trunk = Math.min(trunk, b.intValue() - (nextn instanceof Number n ? n.intValue() : 0));
        }
        int first = 0;
        while (first < recurrent.length && recurrent[first]) {
            first++;
        }
        int period = first + 1;
        for (int i = 0; i < trunk; i++) {
            require(
                    recurrent[i] == ((i + 1) % period != 0),
                    prefix
                            + "attention.recurrent_layers is not periodic; this build runs only an"
                            + " every-n-th-layer attention pattern");
        }
        return period;
    }

    @Override
    protected boolean hasBlockNorms() {
        return false;
    }

    @Override
    protected Qwen35 createModel(Qwen35Configuration config, Tokenizer tokenizer, Weights weights) {
        Qwen35Moe moe = (Qwen35Moe) super.createModel(config, tokenizer, weights);
        return new Qwen4Exp(
                config, moe.experts(), hyperparameters, tokenizer, weights, moe.chatFormat());
    }

    @Override
    protected Weights createStandardWeights(
            Map<String, GGMLTensorEntry> tensorEntries,
            Qwen35Configuration config,
            Pair<float[], float[]> ropeFreqs,
            GGMLTensorEntry tokenEmbeddings,
            GGMLTensorEntry outputWeight) {
        tensorEntries = withMergedProjectionsSplit(tensorEntries, config);
        var trunk =
                (Qwen35MoeStandardWeights)
                        super.createStandardWeights(
                                tensorEntries, config, ropeFreqs, tokenEmbeddings, outputWeight);
        Qwen4ExpHyperparameters hp = hyperparameters;
        int layers = config.numberOfLayers();

        HyperConnection[] hcAttn = new HyperConnection[layers];
        HyperConnection[] hcFfn = new HyperConnection[layers];
        Indexer[] indexer = new Indexer[layers];
        for (int l = 0; l < layers; l++) {
            String blk = "blk." + l + ".";
            hcAttn[l] = hyperConnection(tensorEntries, blk + "hc_attn_", true);
            hcFfn[l] = hyperConnection(tensorEntries, blk + "hc_ffn_", true);
            if (!config.isRecurrentLayer(l) && hp.isSparseAttention(l)) {
                indexer[l] =
                        new Indexer(
                                tensor(tensorEntries, blk + "indexer.q_proj.weight"),
                                tensor(tensorEntries, blk + "indexer.k_proj.weight"),
                                tensor(tensorEntries, blk + "indexer.q_norm.weight"),
                                tensor(tensorEntries, blk + "indexer.k_norm.weight"));
            }
        }
        HyperConnection hcHead = hyperConnection(tensorEntries, "output_hc_", false);

        Ple ple = null;
        if (hp.hasPle()) {
            require(
                    config.isRecurrentLayer(hp.pleLayer()),
                    "PLE layer " + hp.pleLayer() + " is not a linear attention layer");
            String blk = "blk." + hp.pleLayer() + ".";
            GGMLTensorEntry table = entry(tensorEntries, "per_layer_token_embd.weight");
            // An FP8 table keeps its checkpoint bytes and states a per-tensor scale.
            GGMLTensorEntry scale = tensorEntries.get("per_layer_token_embd.scale");
            float tableScale = scale == null ? 1f : ModelLoader.loadTensor(scale).getFloat(0);
            ple =
                    new Ple(
                            new LongIndexedTensor(
                                    table.memorySegment(),
                                    DataTypeMapping.sourceType(table.ggmlType())),
                            tensor(tensorEntries, blk + "ple_key.weight"),
                            tensor(tensorEntries, blk + "ple_value.weight"),
                            tensor(tensorEntries, blk + "ple_norm_key.weight"),
                            tensor(tensorEntries, blk + "ple_norm_query.weight"),
                            tensor(tensorEntries, blk + "ple_norm_conv.weight"),
                            tensor(tensorEntries, blk + "ple_conv1d.weight"),
                            tableScale);
        }

        Qwen4ExpStandardWeights.Nextn nextn = null;
        if (config.numberOfNextnLayers() > 0) {
            Qwen35Experts experts = readExperts(gguf.getMetadata());
            if (hasCompleteAndShapedNextnTensors(
                    tensorEntries, config, experts, hp, trunk.experts().sharedGate() != null)) {
                String blk = "blk." + layers + ".";
                try {
                    Indexer nextnIndexer = null;
                    int nextnRatio = hp.resolvedNextnCompressRatio(layers);
                    if (nextnRatio > 0
                            && hasValidIndexerEntries(
                                    tensorEntries, blk + "indexer.", config, hp)) {
                        nextnIndexer =
                                new Indexer(
                                        tensor(tensorEntries, blk + "indexer.q_proj.weight"),
                                        tensor(tensorEntries, blk + "indexer.k_proj.weight"),
                                        tensor(tensorEntries, blk + "indexer.q_norm.weight"),
                                        tensor(tensorEntries, blk + "indexer.k_norm.weight"));
                    } else {
                        nextnRatio = 0;
                    }
                    nextn =
                            new Qwen4ExpStandardWeights.Nextn(
                                    layers,
                                    tensor(tensorEntries, blk + "nextn.enorm.weight"),
                                    tensor(tensorEntries, blk + "nextn.hnorm.weight"),
                                    tensor(tensorEntries, blk + "nextn.eh_proj.weight"),
                                    hyperConnection(tensorEntries, blk + "hc_attn_", true),
                                    hyperConnection(tensorEntries, blk + "hc_ffn_", true),
                                    hyperConnection(tensorEntries, blk + "nextn.hc_head_", false),
                                    nextnIndexer,
                                    nextnRatio);
                } catch (RuntimeException e) {
                    LOGGER.log(
                            System.Logger.Level.WARNING,
                            "Skipping incomplete/incompatible optional CPU NextN block blk.{0}:"
                                    + " {1}",
                            layers,
                            e.getMessage());
                    nextn = null;
                }
            }
        }

        return new Qwen4ExpStandardWeights(trunk, hcAttn, hcFfn, hcHead, indexer, ple, nextn);
    }

    @Override
    protected Weights createTornadoVMWeights(
            Map<String, GGMLTensorEntry> tensorEntries,
            Qwen35Configuration config,
            Pair<float[], float[]> ropeFreqs,
            GGMLTensorEntry tokenEmbeddings,
            GGMLTensorEntry outputWeight) {
        tensorEntries = withMergedProjectionsSplit(tensorEntries, config);
        var trunk =
                (Qwen35MoeTornadoWeights)
                        super.createTornadoVMWeights(
                                tensorEntries, config, ropeFreqs, tokenEmbeddings, outputWeight);
        Qwen4ExpHyperparameters hp = hyperparameters;
        int layers = config.numberOfLayers();

        Qwen4ExpTornadoWeights.HyperConnection[] hcAttn =
                new Qwen4ExpTornadoWeights.HyperConnection[layers];
        Qwen4ExpTornadoWeights.HyperConnection[] hcFfn =
                new Qwen4ExpTornadoWeights.HyperConnection[layers];
        for (int l = 0; l < layers; l++) {
            String blk = "blk." + l + ".";
            hcAttn[l] = deviceHyperConnection(tensorEntries, blk + "hc_attn_", true);
            hcFfn[l] = deviceHyperConnection(tensorEntries, blk + "hc_ffn_", true);
        }
        Qwen4ExpTornadoWeights.HyperConnection hcHead =
                deviceHyperConnection(tensorEntries, "output_hc_", false);

        Qwen4ExpTornadoWeights.Ple ple = null;
        if (hp.hasPle()) {
            String blk = "blk." + hp.pleLayer() + ".";
            GGMLTensorEntry table = entry(tensorEntries, "per_layer_token_embd.weight");
            GGMLTensorEntry scale = tensorEntries.get("per_layer_token_embd.scale");
            float tableScale = scale == null ? 1f : ModelLoader.loadTensor(scale).getFloat(0);
            ple =
                    new Qwen4ExpTornadoWeights.Ple(
                            device(tensorEntries, blk + "ple_key.weight"),
                            device(tensorEntries, blk + "ple_value.weight"),
                            device(tensorEntries, blk + "ple_norm_key.weight"),
                            device(tensorEntries, blk + "ple_norm_query.weight"),
                            device(tensorEntries, blk + "ple_norm_conv.weight"),
                            floats(tensorEntries, blk + "ple_conv1d.weight"),
                            // Gathered on the host.
                            new LongIndexedTensor(
                                    table.memorySegment(),
                                    DataTypeMapping.sourceType(table.ggmlType())),
                            tableScale);
        }
        Qwen4ExpTornadoWeights.Indexer[] indexer = new Qwen4ExpTornadoWeights.Indexer[layers];
        if (config.contextLength() > hp.indexerTopK()) {
            for (int l = 0; l < layers; l++) {
                if (hp.isSparseAttention(l)) {
                    String blk = "blk." + l + ".indexer.";
                    indexer[l] =
                            new Qwen4ExpTornadoWeights.Indexer(
                                    floats(tensorEntries, blk + "q_proj.weight"),
                                    floats(tensorEntries, blk + "k_proj.weight"),
                                    floats(tensorEntries, blk + "q_norm.weight"),
                                    floats(tensorEntries, blk + "k_norm.weight"));
                }
            }
        }
        Qwen4ExpTornadoWeights.Nextn nextn = null;
        if (MtpOptions.enabled()
                && config.numberOfNextnLayers() > 0
                && hasCompleteNextnTensors(
                        tensorEntries, layers, trunk.experts().sharedGate() != null)) {
            String blk = "blk." + layers + ".";
            try {
                Qwen4ExpTornadoWeights.Indexer nextnIndexer = null;
                int nextnRatio = hp.resolvedNextnCompressRatio(layers);
                if (nextnRatio > 0
                        && config.contextLength() > hp.indexerTopK()
                        && hasValidIndexerEntries(tensorEntries, blk + "indexer.", config, hp)) {
                    nextnIndexer =
                            new Qwen4ExpTornadoWeights.Indexer(
                                    floats(tensorEntries, blk + "indexer.q_proj.weight"),
                                    floats(tensorEntries, blk + "indexer.k_proj.weight"),
                                    floats(tensorEntries, blk + "indexer.q_norm.weight"),
                                    floats(tensorEntries, blk + "indexer.k_norm.weight"));
                } else {
                    nextnRatio = 0;
                }
                nextn =
                        new Qwen4ExpTornadoWeights.Nextn(
                                layers,
                                device(tensorEntries, blk + "nextn.enorm.weight"),
                                device(tensorEntries, blk + "nextn.hnorm.weight"),
                                device(tensorEntries, blk + "nextn.eh_proj.weight"),
                                deviceHyperConnection(tensorEntries, blk + "hc_attn_", true),
                                deviceHyperConnection(tensorEntries, blk + "hc_ffn_", true),
                                deviceHyperConnection(tensorEntries, blk + "nextn.hc_head_", false),
                                nextnIndexer,
                                nextnRatio);
            } catch (RuntimeException e) {
                LOGGER.log(
                        System.Logger.Level.WARNING,
                        "Skipping incompatible optional NextN/MTP block blk.{0}: {1}",
                        layers,
                        e.getMessage());
                nextn = null;
            }
        }
        return new Qwen4ExpTornadoWeights(
                trunk,
                hcAttn,
                hcFfn,
                hcHead,
                indexer,
                ple,
                nextn,
                residentBytes(tensorEntries, layers));
    }

    private static boolean hasCompleteNextnTensors(
            Map<String, GGMLTensorEntry> entries, int layers, boolean hasSharedExperts) {
        String blk = "blk." + layers + ".";
        boolean base =
                entries.containsKey(blk + "nextn.enorm.weight")
                        && entries.containsKey(blk + "nextn.hnorm.weight")
                        && entries.containsKey(blk + "nextn.eh_proj.weight")
                        && hasHcTensors(entries, blk + "hc_attn_", true)
                        && hasHcTensors(entries, blk + "hc_ffn_", true)
                        && hasHcTensors(entries, blk + "nextn.hc_head_", false)
                        && entries.containsKey(blk + "attn_q.weight")
                        && entries.containsKey(blk + "attn_k.weight")
                        && entries.containsKey(blk + "attn_v.weight")
                        && entries.containsKey(blk + "attn_output.weight")
                        && entries.containsKey(blk + "attn_q_norm.weight")
                        && entries.containsKey(blk + "attn_k_norm.weight")
                        && entries.containsKey(blk + "ffn_gate_inp.weight")
                        && entries.containsKey(blk + "ffn_gate_inp_shexp.weight")
                        && entries.containsKey(blk + "ffn_gate_exps.weight")
                        && entries.containsKey(blk + "ffn_up_exps.weight")
                        && entries.containsKey(blk + "ffn_down_exps.weight");
        if (!base || !hasSharedExperts) {
            return base;
        }
        return entries.containsKey(blk + "ffn_gate_shexp.weight")
                && entries.containsKey(blk + "ffn_up_shexp.weight")
                && entries.containsKey(blk + "ffn_down_shexp.weight");
    }

    private static boolean hasHcTensors(
            Map<String, GGMLTensorEntry> entries, String prefix, boolean inject) {
        boolean base =
                entries.containsKey(prefix + "norm.weight")
                        && entries.containsKey(prefix + "down.weight")
                        && entries.containsKey(prefix + "up.weight");
        return inject ? (base && entries.containsKey(prefix + "inject.weight")) : base;
    }

    /**
     * Validates that every optional NextN tensor exists and matches its exact expected GGUF shape
     * before exposing {@link Qwen4ExpStandardWeights.Nextn} on CPU (where tensors are flattened).
     */
    private static boolean hasCompleteAndShapedNextnTensors(
            Map<String, GGMLTensorEntry> entries,
            Qwen35Configuration cfg,
            Qwen35Experts experts,
            Qwen4ExpHyperparameters hp,
            boolean hasSharedExperts) {
        int layers = cfg.numberOfLayers();
        if (!hasCompleteNextnTensors(entries, layers, hasSharedExperts)) {
            return false;
        }
        int dim = cfg.dim();
        int hc = hp.hcCount();
        int hcDim = hp.hcDim(dim);
        int lowRank = hp.hcLowRank();
        int headDim = cfg.numberOfHeadsKey();
        int nExp = experts.count();
        int hidden = experts.hiddenDim();
        String blk = "blk." + layers + ".";
        boolean ok =
                hasEntryShape(entries, blk + "nextn.enorm.weight", dim)
                        && hasEntryShape(entries, blk + "nextn.hnorm.weight", hcDim)
                        && hasEntryShape(entries, blk + "nextn.eh_proj.weight", 2L * dim, dim)
                        && hasHcEntryShapes(entries, blk + "hc_attn_", hcDim, lowRank, hc, true)
                        && hasHcEntryShapes(entries, blk + "hc_ffn_", hcDim, lowRank, hc, true)
                        && hasHcEntryShapes(
                                entries, blk + "nextn.hc_head_", hcDim, lowRank, hc, false)
                        && hasEntryShape(entries, blk + "attn_q.weight", dim, cfg.queryGateDim())
                        && hasEntryShape(entries, blk + "attn_k.weight", dim, cfg.kvDim())
                        && hasEntryShape(entries, blk + "attn_v.weight", dim, cfg.kvDim())
                        && hasEntryShape(
                                entries,
                                blk + "attn_output.weight",
                                cfg.attentionOutputInputDim(),
                                dim)
                        && hasEntryShape(entries, blk + "attn_q_norm.weight", headDim)
                        && hasEntryShape(entries, blk + "attn_k_norm.weight", headDim)
                        && hasEntryShape(entries, blk + "ffn_gate_inp.weight", dim, nExp)
                        && hasEntryShape(entries, blk + "ffn_gate_inp_shexp.weight", dim)
                        && hasEntryShape(entries, blk + "ffn_gate_exps.weight", dim, hidden, nExp)
                        && hasEntryShape(entries, blk + "ffn_up_exps.weight", dim, hidden, nExp)
                        && hasEntryShape(entries, blk + "ffn_down_exps.weight", hidden, dim, nExp);
        if (!ok) {
            return false;
        }
        int shared = experts.sharedHiddenDim();
        if (hasSharedExperts && shared > 0) {
            return hasEntryShape(entries, blk + "ffn_gate_shexp.weight", dim, shared)
                    && hasEntryShape(entries, blk + "ffn_up_shexp.weight", dim, shared)
                    && hasEntryShape(entries, blk + "ffn_down_shexp.weight", shared, dim);
        }
        return true;
    }

    private static boolean hasHcEntryShapes(
            Map<String, GGMLTensorEntry> entries,
            String prefix,
            int hcDim,
            int lowRank,
            int hc,
            boolean inject) {
        boolean base =
                hasEntryShape(entries, prefix + "norm.weight", hcDim)
                        && hasEntryShape(entries, prefix + "down.weight", hcDim, lowRank)
                        && hasEntryShape(entries, prefix + "up.weight", lowRank, hcDim);
        return inject
                ? (base && hasEntryShape(entries, prefix + "inject.weight", hcDim, hc))
                : base;
    }

    private static boolean hasValidIndexerEntries(
            Map<String, GGMLTensorEntry> entries,
            String prefix,
            Qwen35Configuration cfg,
            Qwen4ExpHyperparameters hp) {
        int dim = cfg.dim();
        int idxHeads = hp.indexerHeads();
        int idxDim = hp.indexerHeadDim();
        return cfg.ropeDimensionCount() <= idxDim
                && hasEntryShape(entries, prefix + "q_proj.weight", dim, (long) idxHeads * idxDim)
                && hasEntryShape(entries, prefix + "k_proj.weight", dim, idxDim)
                && hasEntryShape(entries, prefix + "q_norm.weight", idxDim)
                && hasEntryShape(entries, prefix + "k_norm.weight", idxDim);
    }

    private static boolean hasEntryShape(
            Map<String, GGMLTensorEntry> entries, String name, long... expected) {
        GGMLTensorEntry e = entries.get(name);
        return e != null && hasShape(e.shape(), expected);
    }

    /** A small tensor as device floats, whatever the file stores it in (BF16 for the indexer). */
    private static TornadoTensor floats(Map<String, GGMLTensorEntry> entries, String name) {
        GGMLTensorEntry tensorEntry = entry(entries, name);
        FloatTensor source = ModelLoader.loadTensor(tensorEntry);
        float[] values = new float[source.size()];
        for (int i = 0; i < values.length; i++) {
            values[i] = source.getFloat(i);
        }
        return TornadoTensorLoader.fromFloats(values, Shape.of(tensorEntry.shape()));
    }

    // @formatter:off
    /**
     * The bytes of the tensors the device reads besides the routed experts: what stays mapped
     * whatever number of layers keeps its experts resident. Leaves out the PLE table (gathered on
     * the host), the multi-token-prediction block (never run) and each merged projection whose
     * halves were split out above.
     */
    // @formatter:on
    private static long residentBytes(Map<String, GGMLTensorEntry> entries, int layers) {
        long bytes = 0;
        for (GGMLTensorEntry e : entries.values()) {
            String name = e.name();
            if (name.contains("_exps.")
                    || name.equals("per_layer_token_embd.weight")
                    || (name.startsWith("blk.") && layerOf(name) >= layers)
                    || isSplitMerged(name, entries)) {
                continue;
            }
            bytes += e.memorySegment().byteSize();
        }
        return bytes;
    }

    private static int layerOf(String name) {
        int end = name.indexOf('.', 4);
        return Integer.parseInt(name.substring(4, end));
    }

    /** Whether {@code name} is a merged projection whose first half is its own entry. */
    private static boolean isSplitMerged(String name, Map<String, GGMLTensorEntry> entries) {
        for (String[] pair :
                new String[][] {
                    {"attn_qkv_gate", "attn_qkv"},
                    {"ssm_beta_alpha", "ssm_beta"},
                    {"hc_attn_down_inject", "hc_attn_down"},
                    {"hc_ffn_down_inject", "hc_ffn_down"}
                }) {
            if (name.endsWith("." + pair[0] + ".weight")
                    && entries.containsKey(name.replace(pair[0], pair[1]))) {
                return true;
            }
        }
        return false;
    }

    private static Qwen4ExpTornadoWeights.HyperConnection deviceHyperConnection(
            Map<String, GGMLTensorEntry> entries, String prefix, boolean inject) {
        return new Qwen4ExpTornadoWeights.HyperConnection(
                device(entries, prefix + "norm.weight"),
                device(entries, prefix + "down.weight"),
                device(entries, prefix + "up.weight"),
                inject ? device(entries, prefix + "inject.weight") : null);
    }

    private static TornadoTensor device(Map<String, GGMLTensorEntry> entries, String name) {
        return ModelLoader.loadTornadoTensorNative(entry(entries, name));
    }

    // @formatter:off
    /**
     * The tensors as the trunk loader names them, with the converter's merged projections split.
     *
     * <p>llama.cpp's converter writes matmuls that read the same input as one tensor, the rows of
     * the first output followed by the rows of the second:
     *
     * <pre>
     *   attn_qkv_gate      = attn_qkv (q|k|v conv channels) ; attn_gate (z)
     *   ssm_beta_alpha     = ssm_beta ; ssm_alpha
     *   hc_attn_down_inject = hc_attn_down ; hc_attn_inject      (and hc_ffn_*)
     * </pre>
     *
     * <p>A row is contiguous in every block layout, so each half is a slice of the same mapped
     * bytes: nothing is copied or decoded. A file that stores the halves separately is used as is.
     */
    // @formatter:on
    private Map<String, GGMLTensorEntry> withMergedProjectionsSplit(
            Map<String, GGMLTensorEntry> entries, Qwen35Configuration config) {
        Map<String, GGMLTensorEntry> out = new java.util.HashMap<>(entries);
        int hc = hyperparameters.hcCount();
        int lowRank = hyperparameters.hcLowRank();
        for (int l = 0; l < config.numberOfBlocks(); l++) {
            String blk = "blk." + l + ".";
            if (config.isRecurrentLayer(l)) {
                splitRows(
                        out,
                        blk + "attn_qkv_gate",
                        blk + "attn_qkv",
                        config.deltaNetConvDim(),
                        blk + "attn_gate",
                        config.deltaNetValueDim());
                splitRows(
                        out,
                        blk + "ssm_beta_alpha",
                        blk + "ssm_beta",
                        config.numberOfValueHeads(),
                        blk + "ssm_alpha",
                        config.numberOfValueHeads());
            }
            splitRows(
                    out,
                    blk + "hc_attn_down_inject",
                    blk + "hc_attn_down",
                    lowRank,
                    blk + "hc_attn_inject",
                    hc);
            splitRows(
                    out,
                    blk + "hc_ffn_down_inject",
                    blk + "hc_ffn_down",
                    lowRank,
                    blk + "hc_ffn_inject",
                    hc);
        }
        return out;
    }

    /** Adds {@code first.weight} and {@code second.weight} as row slices of {@code merged}. */
    private static void splitRows(
            Map<String, GGMLTensorEntry> entries,
            String merged,
            String first,
            int firstRows,
            String second,
            int secondRows) {
        GGMLTensorEntry whole = entries.get(merged + ".weight");
        if (whole == null || entries.containsKey(first + ".weight")) {
            return;
        }
        int[] shape = whole.shape();
        require(
                shape.length == 2 && shape[1] == firstRows + secondRows,
                merged
                        + " is "
                        + java.util.Arrays.toString(shape)
                        + ", expected [in, "
                        + (firstRows + secondRows)
                        + "]");
        int columns = shape[0];
        GGMLType type = whole.ggmlType();
        require(
                columns % type.getBlockSize() == 0,
                merged + " rows are not a whole number of " + type + " blocks");
        long rowBytes = (long) columns / type.getBlockSize() * type.getTypeSize();
        long splitAt = rowBytes * firstRows;
        entries.put(
                first + ".weight",
                new GGMLTensorEntry(
                        whole.mappedFile(),
                        first + ".weight",
                        type,
                        new int[] {columns, firstRows},
                        whole.memorySegment().asSlice(0, splitAt)));
        entries.put(
                second + ".weight",
                new GGMLTensorEntry(
                        whole.mappedFile(),
                        second + ".weight",
                        type,
                        new int[] {columns, secondRows},
                        whole.memorySegment().asSlice(splitAt, rowBytes * secondRows)));
    }

    private static HyperConnection hyperConnection(
            Map<String, GGMLTensorEntry> entries, String prefix, boolean inject) {
        return new HyperConnection(
                tensor(entries, prefix + "norm.weight"),
                tensor(entries, prefix + "down.weight"),
                tensor(entries, prefix + "up.weight"),
                inject ? tensor(entries, prefix + "inject.weight") : null);
    }

    private static FloatTensor tensor(Map<String, GGMLTensorEntry> entries, String name) {
        return ModelLoader.loadTensor(entry(entries, name));
    }

    private static GGMLTensorEntry entry(Map<String, GGMLTensorEntry> entries, String name) {
        GGMLTensorEntry entry = entries.get(name);
        if (entry == null) {
            throw new ModelLoadException(
                    DiagnosticCode.MODEL_MALFORMED.prefix()
                            + "qwen4exp expects "
                            + name
                            + ", which this file does not carry");
        }
        return entry;
    }

    private static void require(boolean condition, String message) {
        if (!condition) {
            throw new ModelLoadException(DiagnosticCode.MODEL_MALFORMED.prefix() + message);
        }
    }

    private static int intOf(Map<String, Object> metadata, String key) {
        Object value = metadata.get(key);
        if (!(value instanceof Number number)) {
            throw new ModelLoadException(
                    DiagnosticCode.MODEL_MALFORMED.prefix() + "qwen4exp expects " + key);
        }
        return Math.toIntExact(number.longValue());
    }

    /** A scalar broadcast to every layer, or a per-layer array; absent means zero (dense). */
    private static int[] perLayer(Object value, int layers) {
        int[] out = new int[layers];
        if (value instanceof Number number) {
            java.util.Arrays.fill(out, number.intValue());
        } else if (value != null) {
            int[] given = intsOf(value);
            System.arraycopy(given, 0, out, 0, Math.min(layers, given.length));
        }
        return out;
    }

    /**
     * Explicit {@code attention.compress_ratios} entry at index {@code layers} for the optional
     * NextN block, or {@code -1} when the metadata does not specify one.
     */
    private static int nextnRatioOf(Object value, int layers) {
        if (value instanceof Number number) {
            return number.intValue();
        }
        if (value != null) {
            int[] given = intsOf(value);
            if (given.length > layers) {
                return given[layers];
            }
        }
        return -1;
    }

    private static int[] intsOf(Object value) {
        if (value == null) {
            return null;
        }
        if (value instanceof int[] ints) {
            return ints;
        }
        long[] longs = longsOf(value);
        int[] out = new int[longs.length];
        for (int i = 0; i < longs.length; i++) {
            out[i] = Math.toIntExact(longs[i]);
        }
        return out;
    }

    private static long[] longsOf(Object value) {
        if (value instanceof long[] longs) {
            return longs;
        }
        if (value instanceof int[] ints) {
            long[] out = new long[ints.length];
            for (int i = 0; i < ints.length; i++) {
                out[i] = Integer.toUnsignedLong(ints[i]);
            }
            return out;
        }
        throw new ModelLoadException(
                DiagnosticCode.MODEL_MALFORMED.prefix()
                        + "qwen4exp expects an integer array, got "
                        + (value == null ? "nothing" : value.getClass().getSimpleName()));
    }

    private static boolean[] booleansOf(Object value) {
        if (value instanceof boolean[] booleans) {
            return booleans;
        }
        int[] ints = intsOf(value);
        boolean[] out = new boolean[ints.length];
        for (int i = 0; i < ints.length; i++) {
            out[i] = ints[i] != 0;
        }
        return out;
    }
}

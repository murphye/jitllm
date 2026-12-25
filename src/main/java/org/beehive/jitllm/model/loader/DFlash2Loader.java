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
import java.nio.file.StandardOpenOption;
import java.util.Map;
import org.beehive.jitllm.format.DataTypeMapping;
import org.beehive.jitllm.format.GGMLTensorEntry;
import org.beehive.jitllm.format.GGUF;
import org.beehive.jitllm.format.TensorDescriptors;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2Configuration;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2DraftModel;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2StandardWeights;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2StandardWeights.LayerWeights;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2StandardWeights.LoadedTensor;
import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.beehive.jitllm.tensor.standard.BF16FloatTensor;
import org.beehive.jitllm.tensor.standard.FP16FloatTensor;
import org.beehive.jitllm.tensor.standard.FP32FloatTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.beehive.jitllm.tensor.standard.IQ4_XSFloatTensor;
import org.beehive.jitllm.tensor.standard.Q4_0FloatTensor;
import org.beehive.jitllm.tensor.standard.Q4_1FloatTensor;
import org.beehive.jitllm.tensor.standard.Q4_KFloatTensor;
import org.beehive.jitllm.tensor.standard.Q5_0FloatTensor;
import org.beehive.jitllm.tensor.standard.Q5_KFloatTensor;
import org.beehive.jitllm.tensor.standard.Q6_KFloatTensor;
import org.beehive.jitllm.tensor.standard.Q8_0FloatTensor;

/**
 * Loads a standalone DFlash2 block-diffusion drafter GGUF ({@code general.architecture = "dflash"})
 * into {@link DFlash2DraftModel}.
 *
 * <p>Keeps GGUF parsing and file mapping strictly inside {@code model.loader}, returning neutral
 * {@link LoadedTensor} descriptors (host {@link FloatTensor}, mapped {@code MemorySegment},
 * {@link DataType}, {@link Shape}) so both the CPU reference engine and the TornadoVM GPU backend
 * can consume them without format or backend cross-dependencies.
 */
public final class DFlash2Loader {

    private static final String ARCH_PREFIX = "dflash.";

    private DFlash2Loader() {}

    /**
     * Metadata-only device weight footprint of a DFlash2 GGUF (excluding host-only selector
     * codebooks).
     */
    public record DeviceFootprint(DFlash2Configuration configuration, long deviceWeightBytes) {}

    /** Parses only the GGUF metadata into a {@link DFlash2Configuration}. */
    public static DFlash2Configuration loadConfiguration(Path ggufPath) throws IOException {
        GGUF gguf = GGUF.loadGGUFMetadata(ggufPath);
        return parseConfiguration(gguf.getMetadata());
    }

    /**
     * Computes the device-resident weight byte footprint of {@code ggufPath} from GGUF headers
     * alone (without mapping tensor data), excluding the host-only {@code selector_predecessor} and
     * {@code selector_successor} codebooks.
     */
    public static DeviceFootprint describeDeviceFootprint(Path ggufPath) throws IOException {
        GGUF gguf = GGUF.loadGGUFMetadata(ggufPath);
        DFlash2Configuration config = parseConfiguration(gguf.getMetadata());
        long bytes = 0L;
        for (GGUF.GGUFTensorInfo info : gguf.getTensorInfos().values()) {
            String name = info.name();
            if ("selector_predecessor.weight".equals(name)
                    || "selector_successor.weight".equals(name)) {
                continue; // kept on host for CPU top-k selector walk
            }
            long elements = 1L;
            for (int d : info.dimensions()) {
                elements *= d;
            }
            DataType dt = DataTypeMapping.sourceType(info.ggmlType());
            // DFlash2TornadoWeights converts BF16 projections to FP16 (same 2 bytes/element).
            DataType deviceType = dt == DataType.BF16 ? DataType.F16 : dt;
            bytes += TensorDescriptors.layoutOf(deviceType).byteSize(elements);
        }
        // Precomputed RoPE inverse frequencies uploaded alongside layer weights.
        bytes += (long) (config.headSize() / 2) * Float.BYTES;
        return new DeviceFootprint(config, bytes);
    }

    /**
     * Loads the full DFlash2 drafter from {@code ggufPath}.
     *
     * @param ggufPath path to the DFlash2 GGUF file
     * @param forDevice when {@code true}, memory-maps each tensor individually with {@code
     *     MapMode.PRIVATE} so the GPU backend can wrap segments directly without read-only pinning
     *     faults
     */
    public static DFlash2DraftModel load(Path ggufPath, boolean forDevice) throws IOException {
        GGUF gguf = GGUF.loadGGUFMetadata(ggufPath);
        DFlash2Configuration config = parseConfiguration(gguf.getMetadata());

        Map<String, GGMLTensorEntry> tensors;
        if (forDevice) {
            try (FileChannel channel =
                    FileChannel.open(
                            ggufPath, StandardOpenOption.READ, StandardOpenOption.WRITE)) {
                tensors =
                        GGUF.loadTensorsTornado(
                                channel,
                                gguf.getTensorDataOffset(),
                                gguf.getTensorInfos(),
                                false);
            }
        } else {
            try (FileChannel channel = FileChannel.open(ggufPath, StandardOpenOption.READ)) {
                tensors =
                        GGUF.loadTensorsStandard(
                                channel, gguf.getTensorDataOffset(), gguf.getTensorInfos());
            }
        }

        LoadedTensor fc = loadRequired(tensors, "fc.weight");
        LoadedTensor encOutputNorm = loadRequired(tensors, "enc.output_norm.weight");
        LoadedTensor outputNorm = loadRequired(tensors, "output_norm.weight");
        LoadedTensor selectorHidden = loadRequired(tensors, "selector_hidden.weight");
        LoadedTensor selectorPrev = loadRequired(tensors, "selector_predecessor.weight");
        LoadedTensor selectorNext = loadRequired(tensors, "selector_successor.weight");

        int nl = config.blockCount();
        LayerWeights[] layers = new LayerWeights[nl];
        for (int i = 0; i < nl; i++) {
            String p = "blk." + i + ".";
            layers[i] =
                    new LayerWeights(
                            loadRequired(tensors, p + "attn_norm.weight"),
                            loadRequired(tensors, p + "attn_conv_base"),
                            loadRequired(tensors, p + "attn_conv_proj.weight"),
                            loadRequired(tensors, p + "attn_q.weight"),
                            loadRequired(tensors, p + "attn_k.weight"),
                            loadRequired(tensors, p + "attn_v.weight"),
                            loadRequired(tensors, p + "attn_output.weight"),
                            loadRequired(tensors, p + "attn_q_norm.weight"),
                            loadRequired(tensors, p + "attn_k_norm.weight"),
                            loadRequired(tensors, p + "ffn_norm.weight"),
                            loadRequired(tensors, p + "ffn_conv_base"),
                            loadRequired(tensors, p + "ffn_conv_proj.weight"),
                            loadRequired(tensors, p + "ffn_gate.weight"),
                            loadRequired(tensors, p + "ffn_down.weight"),
                            loadRequired(tensors, p + "ffn_up.weight"));
        }

        float[] ropeInvFreq =
                RopeFrequencies.precomputeInverseFrequencies(config.headSize(), config.ropeTheta());
        DFlash2StandardWeights weights =
                new DFlash2StandardWeights(
                        fc,
                        encOutputNorm,
                        outputNorm,
                        selectorHidden,
                        selectorPrev,
                        selectorNext,
                        layers,
                        ropeInvFreq);
        return new DFlash2DraftModel(config, weights);
    }

    /** Parses {@link DFlash2Configuration} from a raw GGUF metadata map (package-testable). */
    public static DFlash2Configuration parseConfiguration(Map<String, Object> metadata) {
        Object arch = metadata.get("general.architecture");
        if (!"dflash".equals(arch)) {
            throw malformed("expected general.architecture=dflash, got " + arch);
        }
        int blockCount = requireInt(metadata, ARCH_PREFIX + "block_count");
        int dim = requireInt(metadata, ARCH_PREFIX + "embedding_length");
        int hiddenDim = requireInt(metadata, ARCH_PREFIX + "feed_forward_length");
        int heads = requireInt(metadata, ARCH_PREFIX + "attention.head_count");
        int kvHeads = requireInt(metadata, ARCH_PREFIX + "attention.head_count_kv");
        int headSize = requireInt(metadata, ARCH_PREFIX + "attention.key_length");
        int valueLength = optionalInt(metadata, ARCH_PREFIX + "attention.value_length", headSize);
        if (headSize != valueLength) {
            throw malformed("key_length " + headSize + " != value_length " + valueLength);
        }
        int contextLength = requireInt(metadata, ARCH_PREFIX + "context_length");
        float rmsNormEps = requireFloat(metadata, ARCH_PREFIX + "attention.layer_norm_rms_epsilon");
        float ropeTheta = optionalFloat(metadata, ARCH_PREFIX + "rope.freq_base", 500000.0f);
        int slidingWindow = optionalInt(metadata, ARCH_PREFIX + "attention.sliding_window", 0);
        int blockSize = optionalInt(metadata, ARCH_PREFIX + "block_size", 16);
        int convKernelSize = requireInt(metadata, ARCH_PREFIX + "conv_kernel_size");
        int convGroupSize = requireInt(metadata, ARCH_PREFIX + "conv_group_size");
        int selectorRank = requireInt(metadata, ARCH_PREFIX + "selector_rank");
        int selectorTopK = requireInt(metadata, ARCH_PREFIX + "selector_top_k");

        Object targetLayersObj = metadata.get(ARCH_PREFIX + "target_layers");
        if (!(targetLayersObj instanceof int[] targetLayers) || targetLayers.length == 0) {
            throw malformed("missing or empty dflash.target_layers");
        }

        int vocabSize = extractVocabSize(metadata);
        int maskTokenId = requireInt(metadata, "tokenizer.ggml.mask_token_id");

        float logitScale = optionalFloat(metadata, ARCH_PREFIX + "logit_scale", 0.0f);
        float softcap = optionalFloat(metadata, ARCH_PREFIX + "final_logit_softcapping", 0.0f);
        float embeddingScale = optionalFloat(metadata, ARCH_PREFIX + "embedding_scale", 0.0f);
        boolean softcapPost =
                optionalBoolean(
                        metadata, ARCH_PREFIX + "selector_softcap_after_correction", false);

        return new DFlash2Configuration(
                blockCount,
                dim,
                hiddenDim,
                heads,
                kvHeads,
                headSize,
                vocabSize,
                contextLength,
                rmsNormEps,
                ropeTheta,
                slidingWindow,
                blockSize,
                convKernelSize,
                convGroupSize,
                selectorRank,
                selectorTopK,
                targetLayers,
                maskTokenId,
                logitScale,
                softcap,
                embeddingScale,
                softcapPost);
    }

    private static int extractVocabSize(Map<String, Object> metadata) {
        Object tokens = metadata.get("tokenizer.ggml.tokens");
        if (tokens instanceof Object[] arr) {
            return arr.length;
        }
        Object explicit = metadata.get(ARCH_PREFIX + "vocab_size");
        if (explicit instanceof Number n) {
            return n.intValue();
        }
        throw malformed("cannot determine vocab size from tokenizer.ggml.tokens or dflash.vocab_size");
    }

    private static LoadedTensor loadRequired(Map<String, GGMLTensorEntry> tensors, String name) {
        GGMLTensorEntry entry = tensors.get(name);
        if (entry == null) {
            throw malformed("missing required tensor " + name);
        }
        DataType dataType = DataTypeMapping.sourceType(entry.ggmlType());
        Shape shape = Shape.of(entry.shape());
        FloatTensor host = createStandardTensor(entry);
        return new LoadedTensor(host, entry.memorySegment(), dataType, shape);
    }

    private static FloatTensor createStandardTensor(GGMLTensorEntry entry) {
        int elements = FloatTensor.numberOfElements(entry.shape());
        return switch (entry.ggmlType()) {
            case F32 -> new FP32FloatTensor(elements, entry.memorySegment());
            case F16 -> new FP16FloatTensor(elements, entry.memorySegment());
            case BF16 -> new BF16FloatTensor(elements, entry.memorySegment());
            case Q8_0 -> new Q8_0FloatTensor(elements, entry.memorySegment());
            case Q4_0 -> new Q4_0FloatTensor(elements, entry.memorySegment());
            case Q4_1 -> new Q4_1FloatTensor(elements, entry.memorySegment());
            case Q5_0 -> new Q5_0FloatTensor(elements, entry.memorySegment());
            case Q4_K -> new Q4_KFloatTensor(elements, entry.memorySegment());
            case Q5_K -> new Q5_KFloatTensor(elements, entry.memorySegment());
            case Q6_K -> new Q6_KFloatTensor(elements, entry.memorySegment());
            case IQ4_XS -> new IQ4_XSFloatTensor(elements, entry.memorySegment());
            default ->
                    throw malformed(
                            "unsupported DFlash2 tensor type "
                                    + entry.ggmlType()
                                    + " for "
                                    + entry.name());
        };
    }

    private static int requireInt(Map<String, Object> m, String key) {
        Object v = m.get(key);
        if (v instanceof Number n) {
            return n.intValue();
        }
        throw malformed("missing integer metadata key " + key);
    }

    private static int optionalInt(Map<String, Object> m, String key, int fallback) {
        Object v = m.get(key);
        return v instanceof Number n ? n.intValue() : fallback;
    }

    private static float requireFloat(Map<String, Object> m, String key) {
        Object v = m.get(key);
        if (v instanceof Number n) {
            return n.floatValue();
        }
        throw malformed("missing float metadata key " + key);
    }

    private static float optionalFloat(Map<String, Object> m, String key, float fallback) {
        Object v = m.get(key);
        return v instanceof Number n ? n.floatValue() : fallback;
    }

    private static boolean optionalBoolean(Map<String, Object> m, String key, boolean fallback) {
        Object v = m.get(key);
        return v instanceof Boolean b ? b : fallback;
    }

    private static ModelLoadException malformed(String detail) {
        return new ModelLoadException(
                DiagnosticCode.MODEL_MALFORMED.prefix() + "dflash2: " + detail);
    }
}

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
package org.beehive.jitllm.inference.speculative.dflash;

import java.util.Arrays;
import org.beehive.jitllm.model.Configuration;

/**
 * Architecture and speculative decoding parameters of a DFlash2 block-diffusion drafter loaded from
 * a {@code general.architecture = "dflash"} GGUF file.
 */
public final class DFlash2Configuration {

    /** Property selecting an experimental DFlash2 GGUF drafter. */
    public static final String MODEL_PROPERTY = "jitllm.dflash2.model";

    /** Legacy Muse Glimmer alias for {@link #MODEL_PROPERTY}. */
    public static final String LEGACY_MUSE_MODEL_PROPERTY = "jitllm.museglimmer.dflash2.model";

    /**
     * Property logging per-generation acceptance and timing statistics via {@link System.Logger}.
     */
    public static final String STATS_PROPERTY = "jitllm.dflash2.stats";

    /** Legacy Muse Glimmer alias for {@link #STATS_PROPERTY}. */
    public static final String LEGACY_MUSE_STATS_PROPERTY = "jitllm.museglimmer.dflash2.stats";

    /** Optional override for draft tokens per round (clamped to {@code [1, blockSize - 1]}). */
    public static final String DRAFT_TOKENS_PROPERTY = "jitllm.dflash2.draftTokens";

    /** Legacy Muse Glimmer alias for {@link #DRAFT_TOKENS_PROPERTY}. */
    public static final String LEGACY_MUSE_DRAFT_TOKENS_PROPERTY =
            "jitllm.museglimmer.dflash2.draftTokens";

    /** Returns the configured DFlash2 GGUF path from system properties, or {@code null}. */
    public static String configuredModelPath() {
        String path = System.getProperty(MODEL_PROPERTY);
        if (path != null && !path.isBlank()) {
            return path;
        }
        String legacy = System.getProperty(LEGACY_MUSE_MODEL_PROPERTY);
        return (legacy != null && !legacy.isBlank()) ? legacy : null;
    }

    /** Whether per-generation acceptance and timing statistics logging is enabled. */
    public static boolean statsEnabled() {
        return Boolean.getBoolean(STATS_PROPERTY) || Boolean.getBoolean(LEGACY_MUSE_STATS_PROPERTY);
    }

    /** Maximum block width supported by the fused multi-token GPU kernels. */
    public static final int MAX_SUPPORTED_BLOCK_SIZE = 16;

    private final int blockCount;
    private final int dim;
    private final int hiddenDim;
    private final int heads;
    private final int kvHeads;
    private final int headSize;
    private final int vocabSize;
    private final int contextLength;
    private final float rmsNormEps;
    private final float ropeTheta;
    private final int slidingWindow;
    private final int blockSize;
    private final int convKernelSize;
    private final int convGroupSize;
    private final int selectorRank;
    private final int selectorTopK;
    private final int[] targetLayers;
    private final int maskTokenId;
    private final float logitScale;
    private final float finalLogitSoftcapping;
    private final float embeddingScale;
    private final boolean selectorSoftcapAfterCorrection;

    public DFlash2Configuration(
            int blockCount,
            int dim,
            int hiddenDim,
            int heads,
            int kvHeads,
            int headSize,
            int vocabSize,
            int contextLength,
            float rmsNormEps,
            float ropeTheta,
            int slidingWindow,
            int blockSize,
            int convKernelSize,
            int convGroupSize,
            int selectorRank,
            int selectorTopK,
            int[] targetLayers,
            int maskTokenId,
            float logitScale,
            float finalLogitSoftcapping,
            float embeddingScale,
            boolean selectorSoftcapAfterCorrection) {
        if (blockCount <= 0) {
            throw new IllegalArgumentException("blockCount must be positive: " + blockCount);
        }
        if (dim <= 0 || hiddenDim <= 0) {
            throw new IllegalArgumentException("dim and hiddenDim must be positive");
        }
        if (heads <= 0 || kvHeads <= 0 || heads % kvHeads != 0) {
            throw new IllegalArgumentException(
                    "heads ("
                            + heads
                            + ") must be a positive multiple of kvHeads ("
                            + kvHeads
                            + ")");
        }
        if (headSize <= 0 || headSize % 2 != 0) {
            throw new IllegalArgumentException("headSize must be positive and even: " + headSize);
        }
        if (blockSize < 2 || blockSize > MAX_SUPPORTED_BLOCK_SIZE) {
            throw new IllegalArgumentException(
                    "blockSize must be in [2, " + MAX_SUPPORTED_BLOCK_SIZE + "]: " + blockSize);
        }
        if (convKernelSize <= 0 || convGroupSize <= 0 || dim % convGroupSize != 0) {
            throw new IllegalArgumentException(
                    "invalid conv parameters: kernel="
                            + convKernelSize
                            + ", group="
                            + convGroupSize
                            + ", dim="
                            + dim);
        }
        if (selectorRank <= 0 || selectorTopK <= 0) {
            throw new IllegalArgumentException("selectorRank and selectorTopK must be positive");
        }
        if (targetLayers == null || targetLayers.length == 0) {
            throw new IllegalArgumentException("targetLayers must be non-empty");
        }
        for (int i = 0; i < targetLayers.length; i++) {
            if (targetLayers[i] < 0) {
                throw new IllegalArgumentException(
                        "targetLayers[" + i + "] must be non-negative: " + targetLayers[i]);
            }
            if (i > 0 && targetLayers[i] <= targetLayers[i - 1]) {
                throw new IllegalArgumentException(
                        "targetLayers must be strictly increasing (no duplicates or inversions): "
                                + Arrays.toString(targetLayers));
            }
        }
        if (maskTokenId < 0 || maskTokenId >= vocabSize) {
            throw new IllegalArgumentException(
                    "maskTokenId out of vocab range: " + maskTokenId + " / " + vocabSize);
        }
        this.blockCount = blockCount;
        this.dim = dim;
        this.hiddenDim = hiddenDim;
        this.heads = heads;
        this.kvHeads = kvHeads;
        this.headSize = headSize;
        this.vocabSize = vocabSize;
        this.contextLength = contextLength;
        this.rmsNormEps = rmsNormEps;
        this.ropeTheta = ropeTheta;
        this.slidingWindow = slidingWindow;
        this.blockSize = blockSize;
        this.convKernelSize = convKernelSize;
        this.convGroupSize = convGroupSize;
        this.selectorRank = selectorRank;
        this.selectorTopK = selectorTopK;
        this.targetLayers = targetLayers.clone();
        this.maskTokenId = maskTokenId;
        this.logitScale = logitScale;
        this.finalLogitSoftcapping = finalLogitSoftcapping;
        this.embeddingScale = embeddingScale;
        this.selectorSoftcapAfterCorrection = selectorSoftcapAfterCorrection;
    }

    /** Verifies this drafter is compatible with {@code target}. */
    public void validateAgainst(Configuration target) {
        if (dim != target.dim()) {
            throw new IllegalArgumentException(
                    "DFlash2 dim " + dim + " does not match target dim " + target.dim());
        }
        if (vocabSize != target.vocabularySize()) {
            throw new IllegalArgumentException(
                    "DFlash2 vocab "
                            + vocabSize
                            + " does not match target vocab "
                            + target.vocabularySize());
        }
        for (int layer : targetLayers) {
            if (layer < 0 || layer >= target.numberOfLayers()) {
                throw new IllegalArgumentException(
                        "DFlash2 target layer "
                                + layer
                                + " outside target range [0, "
                                + target.numberOfLayers()
                                + ")");
            }
        }
    }

    public int blockCount() {
        return blockCount;
    }

    public int dim() {
        return dim;
    }

    public int hiddenDim() {
        return hiddenDim;
    }

    public int heads() {
        return heads;
    }

    public int kvHeads() {
        return kvHeads;
    }

    public int headSize() {
        return headSize;
    }

    public int qDim() {
        return heads * headSize;
    }

    public int kvDim() {
        return kvHeads * headSize;
    }

    public int kvMul() {
        return heads / kvHeads;
    }

    public int vocabSize() {
        return vocabSize;
    }

    public int contextLength() {
        return contextLength;
    }

    public float rmsNormEps() {
        return rmsNormEps;
    }

    public float ropeTheta() {
        return ropeTheta;
    }

    public int slidingWindow() {
        return slidingWindow;
    }

    /**
     * Ring-buffer capacity for the draft sliding-window KV cache (with block + alignment margin).
     */
    public int draftKvCapacity() {
        int min = (slidingWindow > 0 ? slidingWindow : contextLength) + blockSize + 64;
        return (min + 63) & ~63;
    }

    public int blockSize() {
        return blockSize;
    }

    public int maxDraftTokens() {
        return blockSize - 1;
    }

    /** Configured draft token count per round, respecting {@link #DRAFT_TOKENS_PROPERTY}. */
    public int configuredDraftTokens() {
        int max = maxDraftTokens();
        Integer requested = Integer.getInteger(DRAFT_TOKENS_PROPERTY);
        if (requested == null) {
            requested = Integer.getInteger(LEGACY_MUSE_DRAFT_TOKENS_PROPERTY, max);
        }
        return Math.max(1, Math.min(max, requested));
    }

    public int convKernelSize() {
        return convKernelSize;
    }

    public int convGroupSize() {
        return convGroupSize;
    }

    public int convGroups() {
        return dim / convGroupSize;
    }

    public int convProjectedDim() {
        return 2 * convKernelSize * convGroups();
    }

    public int selectorRank() {
        return selectorRank;
    }

    public int selectorTopK() {
        return selectorTopK;
    }

    public int[] targetLayers() {
        return targetLayers.clone();
    }

    public int targetLayerCount() {
        return targetLayers.length;
    }

    public int encoderInputDim() {
        return targetLayers.length * dim;
    }

    /**
     * Returns the tap slot index in {@code [0, targetLayerCount)} for {@code targetLayer}, or -1.
     */
    public int targetLayerSlot(int targetLayer) {
        for (int i = 0; i < targetLayers.length; i++) {
            if (targetLayers[i] == targetLayer) {
                return i;
            }
        }
        return -1;
    }

    public int maskTokenId() {
        return maskTokenId;
    }

    public float logitScale() {
        return logitScale;
    }

    public float finalLogitSoftcapping() {
        return finalLogitSoftcapping;
    }

    public float embeddingScale() {
        return embeddingScale;
    }

    public boolean selectorSoftcapAfterCorrection() {
        return selectorSoftcapAfterCorrection;
    }

    @Override
    public String toString() {
        return "DFlash2Configuration{"
                + "layers="
                + blockCount
                + ", dim="
                + dim
                + ", hidden="
                + hiddenDim
                + ", heads="
                + heads
                + "/"
                + kvHeads
                + ", headSize="
                + headSize
                + ", blockSize="
                + blockSize
                + ", swa="
                + slidingWindow
                + ", conv="
                + convKernelSize
                + "x"
                + convGroupSize
                + ", selector=rank"
                + selectorRank
                + "/top"
                + selectorTopK
                + ", targetLayers="
                + Arrays.toString(targetLayers)
                + ", maskToken="
                + maskTokenId
                + '}';
    }
}

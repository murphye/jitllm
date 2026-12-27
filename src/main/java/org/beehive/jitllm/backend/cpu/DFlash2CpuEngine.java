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
package org.beehive.jitllm.backend.cpu;

import java.util.Arrays;
import java.util.random.RandomGenerator;
import org.beehive.jitllm.inference.op.CpuOperations;
import org.beehive.jitllm.inference.speculative.DraftProposal;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2Configuration;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2DraftModel;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2Selector;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2StandardWeights;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2StandardWeights.LayerWeights;
import org.beehive.jitllm.tensor.standard.ArrayFloatTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;

/**
 * Exact host (CPU) reference implementation of DFlash2 block-diffusion speculative drafting.
 *
 * <p>Implements the exact computation of {@code llama.cpp}'s {@code dflash.cpp} + {@code
 * dflash2.cpp}:
 *
 * <ol>
 *   <li>Target feature fusion ({@code fc} + {@code enc.output_norm}) and per-layer K/V injection
 *       with per-head K-norm and NeoX split-half RoPE into a sliding-window ring KV cache.
 *   <li>Non-causal block diffusion over {@code [anchor, MASK, ..., MASK]} with pre/post dynamic
 *       grouped depthwise convolutions, QK-norm, NeoX split-half RoPE, bidirectional block +
 *       sliding-window context GQA attention, and SwiGLU FFN.
 *   <li>Shared target {@code token_embd} (unnormalized) and {@code output} projection, followed by
 *       the low-rank candidate selector walk ({@link DFlash2Selector}).
 * </ol>
 *
 * <p>Serves both as a runnable CPU drafter and as the exact numerical oracle for GPU parity tests.
 */
public final class DFlash2CpuEngine {

    private final DFlash2Configuration config;
    private final DFlash2StandardWeights weights;
    private final FloatTensor targetTokenEmbd;
    private final FloatTensor targetOutput;

    private final int kvCapacity;

    /** Per-layer ring KV caches: {@code [layer][slot * kvDim + d]}. */
    private final float[][] keyCache;

    private final float[][] valueCache;

    /** Earliest valid position in the draft KV cache (inclusive). */
    private int validFrom;

    public DFlash2CpuEngine(
            DFlash2DraftModel draftModel, FloatTensor targetTokenEmbd, FloatTensor targetOutput) {
        this.config = draftModel.configuration();
        this.weights = draftModel.weights();
        this.targetTokenEmbd = targetTokenEmbd;
        this.targetOutput = targetOutput;
        this.kvCapacity = config.draftKvCapacity();
        int nl = config.blockCount();
        int kvDim = config.kvDim();
        this.keyCache = new float[nl][kvCapacity * kvDim];
        this.valueCache = new float[nl][kvCapacity * kvDim];
        this.validFrom = 0;
    }

    public DFlash2Configuration configuration() {
        return config;
    }

    public void reset() {
        reset(0);
    }

    public void reset(int validFromPos) {
        this.validFrom = Math.max(0, validFromPos);
    }

    /**
     * Injects target residual features for positions {@code [startPos .. startPos + nTokens - 1]}
     * into the draft sliding-window KV cache.
     *
     * @param concatenatedFeatures flattened {@code [nTokens * encoderInputDim]} float array where
     *     each row concatenates the target residual stream at {@code config.targetLayers()} in
     *     order
     * @param startPos sequence position of row 0
     * @param nTokens number of rows to inject
     */
    public void inject(float[] concatenatedFeatures, int startPos, int nTokens) {
        if (nTokens <= 0) {
            return;
        }
        int dim = config.dim();
        int encIn = config.encoderInputDim();
        int kvDim = config.kvDim();
        int kvHeads = config.kvHeads();
        int headSize = config.headSize();
        float eps = config.rmsNormEps();
        int nl = config.blockCount();

        float[] rowBuf = new float[encIn];
        ArrayFloatTensor rowTensor = new ArrayFloatTensor(rowBuf);
        float[] gBuf = new float[dim];
        ArrayFloatTensor gTensor = new ArrayFloatTensor(gBuf);
        float[] kBuf = new float[kvDim];
        ArrayFloatTensor kTensor = new ArrayFloatTensor(kBuf);
        float[] vBuf = new float[kvDim];
        ArrayFloatTensor vTensor = new ArrayFloatTensor(vBuf);

        for (int t = 0; t < nTokens; t++) {
            int pos = startPos + t;
            System.arraycopy(concatenatedFeatures, t * encIn, rowBuf, 0, encIn);
            CpuOperations.matVec(weights.fc.host(), rowTensor, gTensor, dim, encIn);
            CpuOperations.rmsNorm(gTensor, gTensor, weights.encOutputNorm.host(), 0, dim, eps);

            int slot = pos % kvCapacity;
            int cacheOff = slot * kvDim;

            for (int l = 0; l < nl; l++) {
                LayerWeights lw = weights.layers[l];
                CpuOperations.matVec(lw.wk().host(), gTensor, kTensor, kvDim, dim);
                CpuOperations.matVec(lw.wv().host(), gTensor, vTensor, kvDim, dim);
                normPerHead(kTensor, lw.attnKNorm().host(), kvHeads, headSize, eps);
                ropeNeoxInPlace(kBuf, kvHeads, headSize, pos, weights.ropeInvFreq);

                System.arraycopy(kBuf, 0, keyCache[l], cacheOff, kvDim);
                System.arraycopy(vBuf, 0, valueCache[l], cacheOff, kvDim);
            }
        }
    }

    /**
     * Runs the 5-layer DFlash2 block-diffusion transformer over {@code blockTokens} at positions
     * {@code [pos0 .. pos0 + blockLen - 1]}, returning the post-{@code output_norm} hidden states
     * {@code [blockLen * dim]}.
     */
    public float[] forwardBlockHidden(int[] blockTokens, int pos0) {
        int blockLen = blockTokens.length;
        int dim = config.dim();
        int qDim = config.qDim();
        int kvDim = config.kvDim();
        int heads = config.heads();
        int kvHeads = config.kvHeads();
        int kvMul = config.kvMul();
        int headSize = config.headSize();
        int hidden = config.hiddenDim();
        int convKernel = config.convKernelSize();
        int convGroup = config.convGroupSize();
        int convProjDim = config.convProjectedDim();
        float eps = config.rmsNormEps();
        float scale = 1.0f / (float) Math.sqrt(headSize);
        int swa = config.slidingWindow();
        int nl = config.blockCount();

        // 1. Raw target token embeddings (no norm; optional embeddingScale if present in GGUF).
        float[] inpL = new float[blockLen * dim];
        float[] tmpRow = new float[dim];
        ArrayFloatTensor tmpRowT = new ArrayFloatTensor(tmpRow);
        for (int t = 0; t < blockLen; t++) {
            CpuOperations.embeddingLookup(targetTokenEmbd, blockTokens[t], tmpRowT, dim);
            if (config.embeddingScale() != 0.0f) {
                float s = config.embeddingScale();
                for (int c = 0; c < dim; c++) {
                    tmpRow[c] *= s;
                }
            }
            System.arraycopy(tmpRow, 0, inpL, t * dim, dim);
        }

        float[] normed = new float[blockLen * dim];
        float[] convTmp = new float[blockLen * dim];
        float[] dyn = new float[blockLen * convProjDim];
        float[] qBlk = new float[blockLen * qDim];
        float[] kBlk = new float[blockLen * kvDim];
        float[] vBlk = new float[blockLen * kvDim];
        float[] attnOut = new float[blockLen * qDim];
        float[] branchOut = new float[blockLen * dim];

        float[] qRow = new float[qDim];
        ArrayFloatTensor qRowT = new ArrayFloatTensor(qRow);
        float[] kRow = new float[kvDim];
        ArrayFloatTensor kRowT = new ArrayFloatTensor(kRow);
        float[] vRow = new float[kvDim];
        ArrayFloatTensor vRowT = new ArrayFloatTensor(vRow);
        float[] dynRow = new float[convProjDim];
        ArrayFloatTensor dynRowT = new ArrayFloatTensor(dynRow);
        float[] hb = new float[hidden];
        ArrayFloatTensor hbT = new ArrayFloatTensor(hb);
        float[] hb2 = new float[hidden];
        ArrayFloatTensor hb2T = new ArrayFloatTensor(hb2);
        float[] attnRow = new float[qDim];
        ArrayFloatTensor attnRowT = new ArrayFloatTensor(attnRow);
        float[] outRow = new float[dim];
        ArrayFloatTensor outRowT = new ArrayFloatTensor(outRow);

        for (int l = 0; l < nl; l++) {
            LayerWeights lw = weights.layers[l];

            // Pre-attention RMSNorm.
            for (int t = 0; t < blockLen; t++) {
                System.arraycopy(inpL, t * dim, tmpRow, 0, dim);
                CpuOperations.rmsNorm(tmpRowT, tmpRowT, lw.attnNorm().host(), 0, dim, eps);
                System.arraycopy(tmpRow, 0, normed, t * dim, dim);
                CpuOperations.matVec(lw.attnConvProj().host(), tmpRowT, dynRowT, convProjDim, dim);
                System.arraycopy(dynRow, 0, dyn, t * convProjDim, convProjDim);
            }

            // Pre-attention dynamic grouped depthwise conv (side = 0).
            dflash2Conv(
                    normed,
                    dyn,
                    lw.attnConvBase().host(),
                    convTmp,
                    blockLen,
                    dim,
                    convKernel,
                    convGroup,
                    0);

            // Q, K, V projections + QK-norm + NeoX RoPE.
            for (int t = 0; t < blockLen; t++) {
                System.arraycopy(convTmp, t * dim, tmpRow, 0, dim);
                CpuOperations.matVec(lw.wq().host(), tmpRowT, qRowT, qDim, dim);
                CpuOperations.matVec(lw.wk().host(), tmpRowT, kRowT, kvDim, dim);
                CpuOperations.matVec(lw.wv().host(), tmpRowT, vRowT, kvDim, dim);
                normPerHead(qRowT, lw.attnQNorm().host(), heads, headSize, eps);
                normPerHead(kRowT, lw.attnKNorm().host(), kvHeads, headSize, eps);
                int pos = pos0 + t;
                ropeNeoxInPlace(qRow, heads, headSize, pos, weights.ropeInvFreq);
                ropeNeoxInPlace(kRow, kvHeads, headSize, pos, weights.ropeInvFreq);
                System.arraycopy(qRow, 0, qBlk, t * qDim, qDim);
                System.arraycopy(kRow, 0, kBlk, t * kvDim, kvDim);
                System.arraycopy(vRow, 0, vBlk, t * kvDim, kvDim);
            }

            // Non-causal attention over [sliding context KV union all block KV].
            Arrays.fill(attnOut, 0.0f);
            float[] kLayerCache = keyCache[l];
            float[] vLayerCache = valueCache[l];
            for (int qt = 0; qt < blockLen; qt++) {
                int qPos = pos0 + qt;
                int ctxStart = swa > 0 ? Math.max(validFrom, qPos - swa + 1) : validFrom;
                int ctxEnd = pos0; // exclusive
                int ctxLen = Math.max(0, ctxEnd - ctxStart);
                float[] scores = new float[ctxLen + blockLen];

                for (int h = 0; h < heads; h++) {
                    int kvHead = h / kvMul;
                    int qOff = qt * qDim + h * headSize;
                    float maxScore = Float.NEGATIVE_INFINITY;

                    for (int idx = 0; idx < ctxLen; idx++) {
                        int p = ctxStart + idx;
                        int kOff = (p % kvCapacity) * kvDim + kvHead * headSize;
                        float dot = 0.0f;
                        for (int d = 0; d < headSize; d++) {
                            dot += qBlk[qOff + d] * kLayerCache[kOff + d];
                        }
                        float s = dot * scale;
                        scores[idx] = s;
                        if (s > maxScore) {
                            maxScore = s;
                        }
                    }

                    for (int bt = 0; bt < blockLen; bt++) {
                        int kOff = bt * kvDim + kvHead * headSize;
                        float dot = 0.0f;
                        for (int d = 0; d < headSize; d++) {
                            dot += qBlk[qOff + d] * kBlk[kOff + d];
                        }
                        float s = dot * scale;
                        scores[ctxLen + bt] = s;
                        if (s > maxScore) {
                            maxScore = s;
                        }
                    }

                    float sum = 0.0f;
                    for (int i = 0; i < scores.length; i++) {
                        float e = (float) Math.exp(scores[i] - maxScore);
                        scores[i] = e;
                        sum += e;
                    }
                    float inv = 1.0f / sum;
                    int outOff = qt * qDim + h * headSize;
                    for (int idx = 0; idx < ctxLen; idx++) {
                        float w = scores[idx] * inv;
                        int p = ctxStart + idx;
                        int vOff = (p % kvCapacity) * kvDim + kvHead * headSize;
                        for (int d = 0; d < headSize; d++) {
                            attnOut[outOff + d] += w * vLayerCache[vOff + d];
                        }
                    }
                    for (int bt = 0; bt < blockLen; bt++) {
                        float w = scores[ctxLen + bt] * inv;
                        int vOff = bt * kvDim + kvHead * headSize;
                        for (int d = 0; d < headSize; d++) {
                            attnOut[outOff + d] += w * vBlk[vOff + d];
                        }
                    }
                }
            }

            // Attention output projection + post-attn dynamic conv (side = 1) + residual.
            for (int t = 0; t < blockLen; t++) {
                System.arraycopy(attnOut, t * qDim, attnRow, 0, qDim);
                CpuOperations.matVec(lw.wo().host(), attnRowT, outRowT, dim, qDim);
                System.arraycopy(outRow, 0, branchOut, t * dim, dim);
            }
            dflash2Conv(
                    branchOut,
                    dyn,
                    lw.attnConvBase().host(),
                    convTmp,
                    blockLen,
                    dim,
                    convKernel,
                    convGroup,
                    1);
            for (int i = 0; i < blockLen * dim; i++) {
                inpL[i] += convTmp[i];
            }

            // Pre-FFN RMSNorm + dynamic conv proj + conv (side = 0).
            for (int t = 0; t < blockLen; t++) {
                System.arraycopy(inpL, t * dim, tmpRow, 0, dim);
                CpuOperations.rmsNorm(tmpRowT, tmpRowT, lw.ffnNorm().host(), 0, dim, eps);
                System.arraycopy(tmpRow, 0, normed, t * dim, dim);
                CpuOperations.matVec(lw.ffnConvProj().host(), tmpRowT, dynRowT, convProjDim, dim);
                System.arraycopy(dynRow, 0, dyn, t * convProjDim, convProjDim);
            }
            dflash2Conv(
                    normed,
                    dyn,
                    lw.ffnConvBase().host(),
                    convTmp,
                    blockLen,
                    dim,
                    convKernel,
                    convGroup,
                    0);

            // SwiGLU FFN + post-FFN dynamic conv (side = 1) + residual.
            for (int t = 0; t < blockLen; t++) {
                System.arraycopy(convTmp, t * dim, tmpRow, 0, dim);
                CpuOperations.matVec(lw.w1().host(), tmpRowT, hbT, hidden, dim);
                CpuOperations.matVec(lw.w3().host(), tmpRowT, hb2T, hidden, dim);
                CpuOperations.swiGLU(hbT, hb2T);
                CpuOperations.matVec(lw.w2().host(), hbT, outRowT, dim, hidden);
                System.arraycopy(outRow, 0, branchOut, t * dim, dim);
            }
            dflash2Conv(
                    branchOut,
                    dyn,
                    lw.ffnConvBase().host(),
                    convTmp,
                    blockLen,
                    dim,
                    convKernel,
                    convGroup,
                    1);
            for (int i = 0; i < blockLen * dim; i++) {
                inpL[i] += convTmp[i];
            }
        }

        // Final output_norm.
        float[] finalHidden = new float[blockLen * dim];
        for (int t = 0; t < blockLen; t++) {
            System.arraycopy(inpL, t * dim, tmpRow, 0, dim);
            CpuOperations.rmsNorm(tmpRowT, tmpRowT, weights.outputNorm.host(), 0, dim, eps);
            System.arraycopy(tmpRow, 0, finalHidden, t * dim, dim);
        }
        return finalHidden;
    }

    /**
     * Drafts {@code nDraft} tokens starting after {@code anchorToken} at {@code pos0}.
     *
     * @param anchorToken token placed in block slot 0
     * @param pos0 position of {@code anchorToken} (context KV cache holds {@code [validFrom .. pos0
     *     - 1]})
     * @param nDraft number of draft tokens to propose ({@code 1 .. blockSize - 1})
     * @param temperature 0 for greedy selector walk, &gt; 0 for stochastic proposal
     * @param rng random generator when {@code temperature > 0}
     */
    public DraftProposal draft(
            int anchorToken, int pos0, int nDraft, float temperature, RandomGenerator rng) {
        int blockLen = nDraft + 1;
        int[] blockTokens = new int[blockLen];
        blockTokens[0] = anchorToken;
        Arrays.fill(blockTokens, 1, blockLen, config.maskTokenId());

        float[] h = forwardBlockHidden(blockTokens, pos0);
        int dim = config.dim();
        int vocab = config.vocabSize();
        int topK = config.selectorTopK();
        int rank = config.selectorRank();

        int[][] candIds = new int[nDraft][topK];
        float[][] unary = new float[nDraft][topK];
        float[] gates = new float[nDraft * rank];

        float[] hRow = new float[dim];
        ArrayFloatTensor hRowT = new ArrayFloatTensor(hRow);
        float[] logitsRow = new float[vocab];
        ArrayFloatTensor logitsRowT = new ArrayFloatTensor(logitsRow);
        float[] gateRow = new float[rank];
        ArrayFloatTensor gateRowT = new ArrayFloatTensor(gateRow);

        for (int slot = 0; slot < nDraft; slot++) {
            System.arraycopy(h, (slot + 1) * dim, hRow, 0, dim);
            CpuOperations.vocabProjection(targetOutput, hRowT, logitsRowT, vocab, dim);
            if (config.logitScale() != 0.0f) {
                float s = config.logitScale();
                for (int v = 0; v < vocab; v++) {
                    logitsRow[v] *= s;
                }
            }
            if (config.finalLogitSoftcapping() > 0.0f && !config.selectorSoftcapAfterCorrection()) {
                float cap = config.finalLogitSoftcapping();
                for (int v = 0; v < vocab; v++) {
                    logitsRow[v] = cap * (float) Math.tanh(logitsRow[v] / cap);
                }
            }
            DFlash2Selector.topK(logitsRow, 0, vocab, topK, candIds[slot], unary[slot]);

            CpuOperations.matVec(weights.selectorHidden.host(), hRowT, gateRowT, rank, dim);
            System.arraycopy(gateRow, 0, gates, slot * rank, rank);
        }

        return DFlash2Selector.walk(
                anchorToken,
                nDraft,
                candIds,
                unary,
                gates,
                weights.selectorPredecessor.host(),
                weights.selectorSuccessor.host(),
                rank,
                temperature,
                rng,
                config.selectorSoftcapAfterCorrection(),
                config.finalLogitSoftcapping());
    }

    /**
     * DFlash2 dynamic grouped causal depthwise convolution (matches {@code build_dflash2_conv} in
     * {@code llama.cpp/src/models/dflash2.cpp}).
     *
     * <p>{@code out} must not alias {@code hidden}.
     */
    public static void dflash2Conv(
            float[] hidden,
            float[] dynamic,
            FloatTensor base,
            float[] out,
            int blockLen,
            int dim,
            int kernelSize,
            int groupSize,
            int side) {
        int nGroups = dim / groupSize;
        int nTaps = Math.min(kernelSize, blockLen);
        for (int t = 0; t < blockLen; t++) {
            int outBase = t * dim;
            for (int c = 0; c < dim; c++) {
                int g = c / groupSize;
                float acc = 0.0f;
                for (int tap = 0; tap < nTaps; tap++) {
                    if (t >= tap) {
                        float baseW = base.getFloat((side * kernelSize + tap) * dim + c);
                        float dynW = dynamic[((t * 2 + side) * kernelSize + tap) * nGroups + g];
                        acc += (baseW + dynW) * hidden[(t - tap) * dim + c];
                    }
                }
                out[outBase + c] = acc;
            }
        }
    }

    /** Applies per-head RMSNorm in place using {@code weight} of length {@code headSize}. */
    static void normPerHead(
            FloatTensor values, FloatTensor weight, int heads, int headSize, float eps) {
        for (int h = 0; h < heads; h++) {
            CpuOperations.rmsNorm(values, values, weight, h * headSize, headSize, eps);
        }
    }

    /** Applies GPT-NeoX split-half RoPE in place using per-pair inverse frequencies. */
    public static void ropeNeoxInPlace(
            float[] vec, int heads, int headSize, int pos, float[] invFreq) {
        int half = headSize / 2;
        for (int h = 0; h < heads; h++) {
            int base = h * headSize;
            for (int d = 0; d < half; d++) {
                float angle = pos * invFreq[d];
                float c = (float) Math.cos(angle);
                float s = (float) Math.sin(angle);
                float a = vec[base + d];
                float b = vec[base + d + half];
                vec[base + d] = a * c - b * s;
                vec[base + d + half] = a * s + b * c;
            }
        }
    }
}

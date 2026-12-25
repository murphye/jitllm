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

import java.util.random.RandomGenerator;
import org.beehive.jitllm.tensor.standard.ArrayFloatTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;

/**
 * DFlash2 low-rank sequential candidate selector.
 *
 * <p>For each draft slot {@code i = 0 .. nDraft - 1} (corresponding to noise-block positions {@code
 * 1 .. nDraft}), the selector scores the {@code topK} unary candidates from the draft lm_head using
 * a pairwise transition conditioned on the previously selected token and the slot's hidden gate:
 *
 * <pre>
 *   cond     = selector_predecessor[prevToken] * gate[i]         (width: rank)
 *   score[k] = unary[i][k] + dot(cond, selector_successor[candIds[i][k]])
 * </pre>
 *
 * <p>Matches {@code llama.cpp}'s {@code build_dflash2_selector} and lattice walk in {@code
 * dflash2.cpp} / {@code speculative.cpp}. Only the predecessor row of the chosen path (1 row per
 * slot) and the {@code topK} successor rows per slot are read, keeping the 206 MB selector
 * codebooks on host memory with negligible latency (&lt;0.1 ms per round).
 */
public final class DFlash2Selector {

    /**
     * Output of a selector walk: proposed draft token IDs, plus optional per-slot candidate IDs and
     * normalized proposal probabilities {@code q} when stochastic drafting is enabled.
     */
    public record DraftProposal(int[] tokens, int[][] candidateIds, float[][] candidateProbs) {}

    private DFlash2Selector() {}

    /**
     * Extracts the top-{@code k} (largest value, breaking ties by smaller token id) from {@code
     * logits[offset .. offset + vocabSize)} in descending order.
     */
    public static void topK(
            float[] logits,
            int offset,
            int vocabSize,
            int k,
            int[] outIds,
            float[] outVals) {
        int count = Math.min(k, vocabSize);
        for (int i = 0; i < count; i++) {
            outIds[i] = -1;
            outVals[i] = Float.NEGATIVE_INFINITY;
        }
        float minVal = Float.NEGATIVE_INFINITY;
        int minIdx = 0;
        for (int v = 0; v < vocabSize; v++) {
            float score = logits[offset + v];
            if (score > minVal || (score == minVal && outIds[minIdx] < 0)) {
                outVals[minIdx] = score;
                outIds[minIdx] = v;
                // Recompute current minimum slot in [0..count-1] (preferring larger id on tie so
                // smaller ids survive, matching ggml_top_k tie-breaking).
                minIdx = 0;
                minVal = outVals[0];
                int worstId = outIds[0];
                for (int j = 1; j < count; j++) {
                    float vj = outVals[j];
                    int idj = outIds[j];
                    if (vj < minVal || (vj == minVal && (worstId < 0 || idj > worstId))) {
                        minVal = vj;
                        worstId = idj;
                        minIdx = j;
                    }
                }
            }
        }
        // Insertion-sort descending by value, ascending by token id on ties.
        for (int i = 1; i < count; i++) {
            float val = outVals[i];
            int id = outIds[i];
            int j = i - 1;
            while (j >= 0 && (outVals[j] < val || (outVals[j] == val && outIds[j] > id))) {
                outVals[j + 1] = outVals[j];
                outIds[j + 1] = outIds[j];
                j--;
            }
            outVals[j + 1] = val;
            outIds[j + 1] = id;
        }
    }

    /**
     * Walks the selector over {@code nDraft} slots starting from {@code anchorToken}.
     *
     * @param anchorToken token at block slot 0
     * @param nDraft number of draft slots to walk ({@code <= candIds.length})
     * @param candIds top-k candidate token IDs per draft slot, shape {@code [nDraft][topK]}
     * @param unary unary logit scores for those candidates, shape {@code [nDraft][topK]}
     * @param gate hidden projection outputs {@code selector_hidden @ h[1..nDraft]}, flattened as
     *     {@code [nDraft * rank]}
     * @param predecessorCodebook {@code [vocabSize, rank]} row-major tensor
     * @param successorCodebook {@code [vocabSize, rank]} row-major tensor
     * @param rank selector rank
     * @param temperature 0 for greedy argmax walk; &gt;0 to sample from {@code softmax(score / T)}
     *     over the {@code topK} candidates
     * @param rng random generator (required when {@code temperature > 0})
     * @param softcapPost whether to apply tanh softcap after adding pairwise correction
     * @param softcap softcap value (&gt;0 when enabled)
     */
    public static DraftProposal walk(
            int anchorToken,
            int nDraft,
            int[][] candIds,
            float[][] unary,
            float[] gate,
            FloatTensor predecessorCodebook,
            FloatTensor successorCodebook,
            int rank,
            float temperature,
            RandomGenerator rng,
            boolean softcapPost,
            float softcap) {
        int[] drafted = new int[nDraft];
        boolean stochastic = temperature > 0.0f;
        int[][] outCandIds = stochastic ? new int[nDraft][] : null;
        float[][] outProbs = stochastic ? new float[nDraft][] : null;

        float[] condArr = new float[rank];
        ArrayFloatTensor condTensor = new ArrayFloatTensor(condArr);

        int prevToken = anchorToken;
        for (int slot = 0; slot < nDraft; slot++) {
            int[] cands = candIds[slot];
            float[] u = unary[slot];
            int k = cands.length;
            int prevOff = prevToken * rank;
            int gateOff = slot * rank;
            for (int r = 0; r < rank; r++) {
                condArr[r] = predecessorCodebook.getFloat(prevOff + r) * gate[gateOff + r];
            }

            float[] scores = new float[k];
            int bestIdx = 0;
            float bestScore = Float.NEGATIVE_INFINITY;
            for (int j = 0; j < k; j++) {
                int cand = cands[j];
                float pair = successorCodebook.dot(cand * rank, condTensor, 0, rank);
                float s = u[j] + pair;
                if (softcapPost && softcap > 0.0f) {
                    s = softcap * (float) Math.tanh(s / softcap);
                }
                scores[j] = s;
                if (s > bestScore) {
                    bestScore = s;
                    bestIdx = j;
                }
            }

            int chosenIdx;
            if (!stochastic) {
                chosenIdx = bestIdx;
            } else {
                float[] probs = new float[k];
                float maxScaled = bestScore / temperature;
                float sum = 0.0f;
                for (int j = 0; j < k; j++) {
                    float e = (float) Math.exp(scores[j] / temperature - maxScaled);
                    probs[j] = e;
                    sum += e;
                }
                float inv = 1.0f / sum;
                for (int j = 0; j < k; j++) {
                    probs[j] *= inv;
                }
                float r = rng.nextFloat();
                float cdf = 0.0f;
                chosenIdx = k - 1;
                for (int j = 0; j < k; j++) {
                    cdf += probs[j];
                    if (r < cdf) {
                        chosenIdx = j;
                        break;
                    }
                }
                outCandIds[slot] = cands.clone();
                outProbs[slot] = probs;
            }

            prevToken = cands[chosenIdx];
            drafted[slot] = prevToken;
        }
        return new DraftProposal(drafted, outCandIds, outProbs);
    }
}

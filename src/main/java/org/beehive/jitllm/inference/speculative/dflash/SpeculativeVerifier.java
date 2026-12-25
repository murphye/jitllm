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
import java.util.random.RandomGenerator;

/**
 * Lossless speculative verification (greedy exact match and Leviathan et al. stochastic rejection
 * sampling).
 *
 * <p>Given {@code nDraft} proposed tokens verified in parallel alongside the anchor (producing
 * {@code nDraft + 1} target distributions), verification always emits between {@code 1} and {@code
 * nDraft + 1} tokens from the exact target distribution:
 *
 * <ul>
 *   <li>Greedy ({@code temperature == 0}): accepts {@code draft[i]} iff {@code targetArgmax[i] ==
 *       draft[i]}; on the first mismatch at {@code i}, emits {@code targetArgmax[i]} and stops. If
 *       all {@code nDraft} tokens match, also emits the bonus token {@code targetArgmax[nDraft]}.
 *   <li>Stochastic ({@code temperature > 0}): accepts {@code draft[i]} with probability {@code
 *       min(1, p_target(draft[i]) / q_draft(draft[i]))}; on rejection, samples from {@code
 *       norm(max(0, p_target - q_draft))}. If all {@code nDraft} tokens are accepted, samples the
 *       bonus token from {@code p_target[nDraft]}.
 * </ul>
 */
public final class SpeculativeVerifier {

    /**
     * Result of verifying one speculative round.
     *
     * @param emittedTokens tokens to emit in order ({@code length == acceptedPositions})
     * @param matchedDrafts number of draft tokens accepted ({@code 0 .. nDraft})
     * @param acceptedPositions number of verified target positions that remain valid in the target
     *     KV cache and must be injected into the draft KV cache ({@code matchedDrafts + 1})
     */
    public record VerificationResult(
            int[] emittedTokens, int matchedDrafts, int acceptedPositions) {}

    private SpeculativeVerifier() {}

    /**
     * Lossless greedy verification. {@code targetArgmax} must have length at least {@code
     * draftTokens.length + 1}.
     */
    public static VerificationResult verifyGreedy(int[] draftTokens, int[] targetArgmax) {
        int nDraft = draftTokens.length;
        if (targetArgmax.length < nDraft + 1) {
            throw new IllegalArgumentException(
                    "targetArgmax length " + targetArgmax.length + " < " + (nDraft + 1));
        }
        int[] buf = new int[nDraft + 1];
        for (int i = 0; i < nDraft; i++) {
            int target = targetArgmax[i];
            if (target == draftTokens[i]) {
                buf[i] = target;
            } else {
                buf[i] = target;
                return new VerificationResult(Arrays.copyOf(buf, i + 1), i, i + 1);
            }
        }
        buf[nDraft] = targetArgmax[nDraft];
        return new VerificationResult(buf, nDraft, nDraft + 1);
    }

    /**
     * Lossless stochastic rejection sampling (Leviathan et al. 2023).
     *
     * @param proposal draft tokens and per-slot candidate proposal probabilities {@code q}
     * @param targetLogits {@code nDraft + 1} rows of target logits (each of length {@code
     *     vocabSize}); row arrays are NOT mutated
     * @param temperature sampling temperature (&gt; 0)
     * @param topP nucleus threshold in {@code (0, 1)}, or {@code <= 0 || >= 1} to disable
     * @param rng random generator
     */
    public static VerificationResult verifyStochastic(
            DFlash2Selector.DraftProposal proposal,
            float[][] targetLogits,
            float temperature,
            float topP,
            RandomGenerator rng) {
        int[] draft = proposal.tokens();
        int nDraft = draft.length;
        if (targetLogits.length < nDraft + 1) {
            throw new IllegalArgumentException(
                    "targetLogits rows " + targetLogits.length + " < " + (nDraft + 1));
        }
        int vocabSize = targetLogits[0].length;
        float[] probs = new float[vocabSize];
        int[] buf = new int[nDraft + 1];

        for (int i = 0; i < nDraft; i++) {
            computeTargetProbs(targetLogits[i], temperature, topP, probs);
            int dTok = draft[i];
            float pDraft = probs[dTok];
            float qDraft = lookupDraftProb(proposal.candidateIds()[i], proposal.candidateProbs()[i], dTok);

            boolean accept;
            if (qDraft <= 0.0f) {
                accept = false;
            } else if (pDraft >= qDraft) {
                accept = true;
            } else {
                accept = rng.nextFloat() * qDraft < pDraft;
            }

            if (accept) {
                buf[i] = dTok;
            } else {
                int corrected =
                        sampleResidual(
                                probs,
                                proposal.candidateIds()[i],
                                proposal.candidateProbs()[i],
                                rng);
                buf[i] = corrected;
                return new VerificationResult(Arrays.copyOf(buf, i + 1), i, i + 1);
            }
        }

        // All nDraft tokens accepted -> sample bonus token from targetLogits[nDraft].
        computeTargetProbs(targetLogits[nDraft], temperature, topP, probs);
        buf[nDraft] = sampleCategorical(probs, rng);
        return new VerificationResult(buf, nDraft, nDraft + 1);
    }

    /** Computes temperature-scaled (and optionally top-p truncated) target probabilities in-place. */
    public static void computeTargetProbs(float[] logits, float temperature, float topP, float[] out) {
        int n = logits.length;
        float invT = 1.0f / temperature;
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            float v = logits[i] * invT;
            out[i] = v;
            if (v > max) {
                max = v;
            }
        }
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            float e = (float) Math.exp(out[i] - max);
            out[i] = e;
            sum += e;
        }
        float invSum = (float) (1.0 / sum);
        for (int i = 0; i < n; i++) {
            out[i] *= invSum;
        }

        if (topP > 0.0f && topP < 1.0f) {
            applyTopP(out, topP);
        }
    }

    private static void applyTopP(float[] probs, float topP) {
        int n = probs.length;
        // Collect candidates above the ToppSampler cutoff (1 - topP) / (n - 1) to avoid O(n log n)
        // sorting of near-zero tail tokens.
        float cutoff = (1.0f - topP) / Math.max(1, n - 1);
        int count = 0;
        int[] indices = new int[Math.min(n, 256)];
        for (int i = 0; i < n; i++) {
            if (probs[i] >= cutoff) {
                if (count == indices.length) {
                    indices = Arrays.copyOf(indices, indices.length * 2);
                }
                indices[count++] = i;
            }
        }
        if (count == 0) {
            return;
        }
        // Sort surviving indices descending by probability.
        Integer[] boxed = new Integer[count];
        for (int i = 0; i < count; i++) {
            boxed[i] = indices[i];
        }
        Arrays.sort(boxed, (a, b) -> Float.compare(probs[b], probs[a]));
        float cum = 0.0f;
        int keep = count;
        for (int i = 0; i < count; i++) {
            cum += probs[boxed[i]];
            if (cum > topP) {
                keep = i + 1;
                break;
            }
        }
        float[] keptVals = new float[keep];
        float keptSum = 0.0f;
        for (int i = 0; i < keep; i++) {
            float v = probs[boxed[i]];
            keptVals[i] = v;
            keptSum += v;
        }
        Arrays.fill(probs, 0.0f);
        if (keptSum > 0.0f) {
            float inv = 1.0f / keptSum;
            for (int i = 0; i < keep; i++) {
                probs[boxed[i]] = keptVals[i] * inv;
            }
        }
    }

    private static float lookupDraftProb(int[] candIds, float[] candProbs, int token) {
        for (int i = 0; i < candIds.length; i++) {
            if (candIds[i] == token) {
                return candProbs[i];
            }
        }
        return 0.0f;
    }

    private static int sampleResidual(
            float[] targetProbs, int[] candIds, float[] candProbs, RandomGenerator rng) {
        // Subtract q on the sparse support of candIds, clamping at 0.
        for (int i = 0; i < candIds.length; i++) {
            int id = candIds[i];
            float diff = targetProbs[id] - candProbs[i];
            targetProbs[id] = diff > 0.0f ? diff : 0.0f;
        }
        double total = 0.0;
        for (float v : targetProbs) {
            total += v;
        }
        if (total <= 0.0) {
            // Degenerate numerical tie (p == q everywhere): fallback to highest-prob candidate.
            int best = candIds[0];
            float bestQ = candProbs[0];
            for (int i = 1; i < candIds.length; i++) {
                if (candProbs[i] > bestQ) {
                    bestQ = candProbs[i];
                    best = candIds[i];
                }
            }
            return best;
        }
        double r = rng.nextDouble() * total;
        double cdf = 0.0;
        int lastPositive = 0;
        for (int i = 0; i < targetProbs.length; i++) {
            float v = targetProbs[i];
            if (v > 0.0f) {
                lastPositive = i;
                cdf += v;
                if (r < cdf) {
                    return i;
                }
            }
        }
        return lastPositive;
    }

    private static int sampleCategorical(float[] probs, RandomGenerator rng) {
        double r = rng.nextDouble();
        double cdf = 0.0;
        int lastPositive = 0;
        for (int i = 0; i < probs.length; i++) {
            float v = probs[i];
            if (v > 0.0f) {
                lastPositive = i;
                cdf += v;
                if (r < cdf) {
                    return i;
                }
            }
        }
        return lastPositive;
    }
}

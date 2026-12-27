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
package org.beehive.jitllm.inference.speculative;

import java.util.Objects;

/**
 * Speculative draft tokens and their per-slot proposal distribution {@code q}, in sparse or dense
 * candidate form, for lossless stochastic rejection sampling in {@link SpeculativeVerifier}.
 *
 * @param tokens {@code nDraft} proposed token IDs in sequence order
 * @param candidateIds for each draft slot {@code i}, the candidate token IDs supporting {@code q_i}
 * @param candidateProbs for each draft slot {@code i}, the normalized proposal probability {@code
 *     q_i(candidateIds[i][k])} corresponding to {@code candidateIds[i][k]}
 */
public record DraftProposal(int[] tokens, int[][] candidateIds, float[][] candidateProbs) {

    public DraftProposal {
        Objects.requireNonNull(tokens, "tokens");
        Objects.requireNonNull(candidateIds, "candidateIds");
        Objects.requireNonNull(candidateProbs, "candidateProbs");
        if (candidateIds.length != tokens.length || candidateProbs.length != tokens.length) {
            throw new IllegalArgumentException(
                    "DraftProposal length mismatch: tokens="
                            + tokens.length
                            + ", candidateIds="
                            + candidateIds.length
                            + ", candidateProbs="
                            + candidateProbs.length);
        }
    }
}

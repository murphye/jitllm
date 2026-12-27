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
package org.beehive.jitllm.inference.speculative.mtp;

import java.util.Locale;

/** Per-generation telemetry for native Multi-Token Prediction speculative decoding. */
public final class MtpStats {

    private int rounds;
    private int draftedTokens;
    private int acceptedDraftTokens;
    private int emittedTokens;
    private int rollbacks;
    private long draftNanos;
    private long verifyNanos;
    private long postVerifyNanos;

    public void recordRound(
            int drafted,
            int acceptedDrafts,
            int emitted,
            boolean rolledBack,
            long draftNs,
            long verifyNs,
            long postVerifyNs) {
        this.rounds++;
        this.draftedTokens += drafted;
        this.acceptedDraftTokens += acceptedDrafts;
        this.emittedTokens += emitted;
        if (rolledBack) {
            this.rollbacks++;
        }
        this.draftNanos += draftNs;
        this.verifyNanos += verifyNs;
        this.postVerifyNanos += postVerifyNs;
    }

    public int rounds() {
        return rounds;
    }

    public int draftedTokens() {
        return draftedTokens;
    }

    public int acceptedDraftTokens() {
        return acceptedDraftTokens;
    }

    public int emittedTokens() {
        return emittedTokens;
    }

    public int rollbacks() {
        return rollbacks;
    }

    public double acceptanceRate() {
        return draftedTokens == 0 ? 0.0 : (double) acceptedDraftTokens / draftedTokens;
    }

    public double meanTokensPerRound() {
        return rounds == 0 ? 0.0 : (double) emittedTokens / rounds;
    }

    public long draftNanos() {
        return draftNanos;
    }

    public long verifyNanos() {
        return verifyNanos;
    }

    /**
     * Combined end-to-end post-verify duration covering asynchronous GPU recurrent-state rollback,
     * NextN KV catch-up, and the stream synchronization that drains both before the next round.
     */
    public long postVerifyNanos() {
        return postVerifyNanos;
    }

    public String summary() {
        return String.format(
                Locale.ROOT,
                "MTP rounds=%d emitted=%d meanTok/round=%.2f accepted=%d/%d (%.1f%%)"
                        + " rollbacks=%d draft=%.1fms verify=%.1fms rollback+catchup=%.1fms",
                rounds,
                emittedTokens,
                meanTokensPerRound(),
                acceptedDraftTokens,
                draftedTokens,
                100.0 * acceptanceRate(),
                rollbacks,
                draftNanos / 1e6,
                verifyNanos / 1e6,
                postVerifyNanos / 1e6);
    }
}

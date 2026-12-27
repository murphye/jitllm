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

import java.util.Locale;

/** Per-generation speculative decoding counters and phase timings for DFlash2. */
public final class DFlash2Stats {

    private int rounds;
    private int totalDrafted;
    private int totalMatchedDrafts;
    private int totalEmitted;
    private long draftNanos;
    private long verifyNanos;
    private long injectNanos;

    public void recordRound(
            int drafted,
            int matchedDrafts,
            int emitted,
            long draftNanos,
            long verifyNanos,
            long injectNanos) {
        this.rounds++;
        this.totalDrafted += drafted;
        this.totalMatchedDrafts += matchedDrafts;
        this.totalEmitted += emitted;
        this.draftNanos += draftNanos;
        this.verifyNanos += verifyNanos;
        this.injectNanos += injectNanos;
    }

    public int rounds() {
        return rounds;
    }

    public int totalDrafted() {
        return totalDrafted;
    }

    public int totalMatchedDrafts() {
        return totalMatchedDrafts;
    }

    public int totalEmitted() {
        return totalEmitted;
    }

    /** Mean tokens emitted per verification round (including the 1 guaranteed target token). */
    public double meanAcceptedPerRound() {
        return rounds == 0 ? 0.0 : (double) totalEmitted / rounds;
    }

    /** Fraction of proposed draft tokens accepted by the target model. */
    public double draftAcceptanceRate() {
        return totalDrafted == 0 ? 0.0 : (double) totalMatchedDrafts / totalDrafted;
    }

    public String summary() {
        double draftMs = rounds == 0 ? 0.0 : (draftNanos / 1e6) / rounds;
        double verifyMs = rounds == 0 ? 0.0 : (verifyNanos / 1e6) / rounds;
        double injectMs = rounds == 0 ? 0.0 : (injectNanos / 1e6) / rounds;
        return String.format(
                Locale.ROOT,
                "DFlash2 stats: rounds=%d, emitted=%d, matched=%d/%d (%.1f%%), meanAccepted=%.2f"
                        + " tok/round, avg draft=%.2f ms, verify=%.2f ms, inject=%.2f ms",
                rounds,
                totalEmitted,
                totalMatchedDrafts,
                totalDrafted,
                100.0 * draftAcceptanceRate(),
                meanAcceptedPerRound(),
                draftMs,
                verifyMs,
                injectMs);
    }
}

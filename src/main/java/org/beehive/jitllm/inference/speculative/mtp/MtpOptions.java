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

/**
 * Runtime opt-in options for native Multi-Token Prediction (MTP / NextN) speculative decoding on
 * the accelerator. Disabled by default so baseline memory footprint and execution paths are
 * unchanged.
 */
public final class MtpOptions {

    /** Opt-in system property enabling native GPU MTP speculative decoding ({@code false}). */
    public static final String ENABLED_PROPERTY = "jitllm.mtp";

    /**
     * Number of speculative draft tokens proposed per round ({@code 1 .. 3}, default {@code 1}).
     */
    public static final String DRAFT_TOKENS_PROPERTY = "jitllm.mtp.draftTokens";

    /**
     * Optional per-request diagnostic logging of MTP acceptance rate and timing ({@code false}).
     */
    public static final String STATS_PROPERTY = "jitllm.mtp.stats";

    public static final int DEFAULT_DRAFT_TOKENS = 1;
    public static final int MIN_DRAFT_TOKENS = 1;
    public static final int MAX_DRAFT_TOKENS = 3;

    /** Maximum parallel target verify rows ({@code MAX_DRAFT_TOKENS + 1 = 4}). */
    public static final int MAX_VERIFY_ROWS = MAX_DRAFT_TOKENS + 1;

    private MtpOptions() {}

    /** Whether native GPU MTP speculative decoding is enabled via {@link #ENABLED_PROPERTY}. */
    public static boolean enabled() {
        return Boolean.parseBoolean(System.getProperty(ENABLED_PROPERTY, "false"));
    }

    /** Configured draft lookahead {@code K} per round, clamped to {@code [1, 3]}. */
    public static int draftTokens() {
        String raw = System.getProperty(DRAFT_TOKENS_PROPERTY);
        if (raw == null || raw.isBlank()) {
            return DEFAULT_DRAFT_TOKENS;
        }
        try {
            int parsed = Integer.parseInt(raw.trim());
            return Math.max(MIN_DRAFT_TOKENS, Math.min(MAX_DRAFT_TOKENS, parsed));
        } catch (NumberFormatException e) {
            return DEFAULT_DRAFT_TOKENS;
        }
    }

    /** Parallel target verify batch width ({@code draftTokens() + 1}). */
    public static int verifyBatchSize() {
        return draftTokens() + 1;
    }

    /** Whether MTP statistics are logged at INFO level after each generation. */
    public static boolean statsEnabled() {
        return Boolean.parseBoolean(System.getProperty(STATS_PROPERTY, "false"));
    }
}

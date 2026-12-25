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
package org.beehive.jitllm.api;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.util.Collections;
import java.util.List;
import org.beehive.jitllm.inference.CancellableTokenConsumer;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.junit.Test;

/**
 * Verifies {@link DecisionSession#canSharePrefix} prevents branch prefix reuse when an earlier
 * branch would overwrite sliding-window ring slots still needed by later branches, and {@link
 * DecisionSession#scoredResult} reports actual ingested tokens when falling back to unshared
 * scoring.
 */
public class DecisionSessionRewindTest {

    private static MuseGlimmerConfiguration museGlimmer1M() {
        return new MuseGlimmerConfiguration(
                "Q8_0", 6656, 19968, 52, 32, 2, 128, 262144, 1_048_576, 1_048_576, 1e-5f, 500000f,
                2048, 4, 0.25f, 20f);
    }

    @Test
    public void cpuRingRejectsSharedPrefixWhenPriorBranchOverwritesNeededWindowEntry() {
        MuseGlimmerConfiguration config = museGlimmer1M();
        // On CPU (ring = 2048): a 2048-token prefix + 2-token first branch writes positions 2048
        // and 2049, overwriting ring slot 1 which the second branch needs at position 2048.
        assertFalse(
                DecisionSession.canSharePrefix(
                        config, 2048, List.of(List.of(10, 11), List.of(12)), false, 1));
        // A 1-token first branch only writes slot 0 (which pos 2048 no longer attends to).
        assertTrue(
                DecisionSession.canSharePrefix(
                        config, 2048, List.of(List.of(10), List.of(12)), false, 1));
        // A single branch never rewinds, so sharing is always safe.
        assertTrue(
                DecisionSession.canSharePrefix(
                        config, 2048, List.of(List.of(10, 11, 12)), false, 1));
        // Before the ring wraps (prefix + branch <= 2048), sharing is always safe.
        assertTrue(
                DecisionSession.canSharePrefix(
                        config, 1000, List.of(List.of(10, 11), List.of(12)), false, 1));
    }

    @Test
    public void singleTokenGpuRingUsesAllocatedDeviceHeadroom() {
        MuseGlimmerConfiguration config = museGlimmer1M();
        // On single-token GPU at 1M (block 32 -> ring 2112): 64 tokens of headroom past window.
        List<Integer> thirty = Collections.nCopies(30, 1);
        assertTrue(
                DecisionSession.canSharePrefix(
                        config, 2048, List.of(thirty, List.of(2)), true, 1));
        List<Integer> seventy = Collections.nCopies(70, 1);
        assertFalse(
                DecisionSession.canSharePrefix(
                        config, 2048, List.of(seventy, List.of(2)), true, 1));
    }

    @Test
    public void gpuBatchedRingAccountsForMarginAndAlignmentBeforeSharingPrefix() {
        MuseGlimmerConfiguration config = museGlimmer1M();
        // Batch 512 -> device ring = 2688, leaving 640 positions of slack past the 2048 window.
        // At afterPrefix = 10_000, a 50-token prior branch writes to 10_050 (16-aligned: 10_064),
        // safely below oldestNeeded (7_953) + ring (2_688) = 10_641.
        List<Integer> fifty = Collections.nCopies(50, 1);
        assertTrue(
                DecisionSession.canSharePrefix(
                        config, 10_000, List.of(fifty, List.of(2)), true, 512));

        // A 700-token prior branch writes to 10_700 (aligned 10_704 > 10_641) and evicts window
        // keys.
        List<Integer> sevenHundred = Collections.nCopies(700, 1);
        assertFalse(
                DecisionSession.canSharePrefix(
                        config, 10_000, List.of(sevenHundred, List.of(2)), true, 512));
    }

    @Test
    public void stopAfterFirstCancelsImmediatelyAfterFirstSampledLogits() {
        boolean[] seen = new boolean[1];
        CancellableTokenConsumer consumer = DecisionSession.stopAfterFirst(seen);
        assertFalse(consumer.cancellationRequested());
        seen[0] = true;
        consumer.accept(42);
        assertTrue(consumer.cancellationRequested());
    }

    @Test
    public void unsharedFallbackReportsFullPrefixPerBranchInTokenUsage() {
        float[][] logits = new float[][] {{1.0f}, {2.0f}};
        DecisionSession.Scored shared = DecisionSession.scoredResult(logits, 2048, 2, 3, true);
        assertEquals(2048, shared.sharedTokens());
        assertEquals(3, shared.branchTokens());

        DecisionSession.Scored unshared = DecisionSession.scoredResult(logits, 2048, 2, 3, false);
        assertEquals(0, unshared.sharedTokens());
        assertEquals(2 * 2048 + 3, unshared.branchTokens());
    }
}

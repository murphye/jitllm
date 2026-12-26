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
import org.beehive.jitllm.model.Configuration;
import org.junit.Test;

/**
 * Verifies {@link DecisionSession#canSharePrefix} respects {@link
 * Configuration#canRewindKeyValueCache}, {@link DecisionSession#scoredResult} reports actual
 * ingested tokens when falling back to unshared scoring, and {@link DecisionSession#stopAfterFirst}
 * cancels after the first sampled token even when EOS stopping is suppressed.
 */
public class DecisionSessionRewindTest {

    private static Configuration ringConfig(int window, int deviceRing, long recurrentBytes) {
        return new Configuration() {
            @Override
            public int dim() {
                return 256;
            }

            @Override
            public int hiddenDim() {
                return 512;
            }

            @Override
            public int numberOfLayers() {
                return 4;
            }

            @Override
            public int numberOfHeads() {
                return 4;
            }

            @Override
            public int numberOfKeyValueHeads() {
                return 2;
            }

            @Override
            public int numberOfHeadsKey() {
                return 2;
            }

            @Override
            public int vocabularySize() {
                return 1024;
            }

            @Override
            public int contextLength() {
                return 16_384;
            }

            @Override
            public int contextLengthModel() {
                return 16_384;
            }

            @Override
            public float rmsNormEps() {
                return 1e-5f;
            }

            @Override
            public float ropeTheta() {
                return 10000f;
            }

            @Override
            public int headSize() {
                return 64;
            }

            @Override
            public int kvDim() {
                return 128;
            }

            @Override
            public int kvMul() {
                return 2;
            }

            @Override
            public String quantization() {
                return "Q4_K";
            }

            @Override
            public long recurrentStateBytes() {
                return recurrentBytes;
            }

            @Override
            public boolean canRewindKeyValueCache(
                    int highWaterMark, int targetPosition, boolean device, int prefillBatchSize) {
                if (window <= 0) {
                    return Configuration.super.canRewindKeyValueCache(
                            highWaterMark, targetPosition, device, prefillBatchSize);
                }
                if (targetPosition >= highWaterMark) {
                    return true;
                }
                int capacity = device ? deviceRing : window;
                int earliestNeeded = Math.max(0, targetPosition - (window - 1));
                int earliestSurviving = highWaterMark - capacity;
                return earliestSurviving <= earliestNeeded;
            }
        };
    }

    @Test
    public void fullHistoryAllowsRewindWhileRecurrentRejectsIt() {
        Configuration full = ringConfig(0, 0, 0L);
        Configuration recurrent = ringConfig(0, 0, 4096L);
        List<List<Integer>> branches = List.of(List.of(10, 11), List.of(12, 13));

        assertTrue(DecisionSession.canSharePrefix(full, 128, branches, false, 1));
        assertFalse(DecisionSession.canSharePrefix(recurrent, 128, branches, false, 1));
        assertTrue(
                "single branch never rewinds",
                DecisionSession.canSharePrefix(recurrent, 128, List.of(List.of(10, 11)), false, 1));
    }

    @Test
    public void ringRejectsSharedPrefixWhenPriorBranchOverwritesNeededWindowEntry() {
        Configuration ring = ringConfig(2048, 2560, 0L);
        List<List<Integer>> twoShortBranches = List.of(List.of(10, 11), List.of(12, 13));

        // On CPU (ring = 2048): 2048-token prefix + 2-token branch overwrites slot 1.
        assertFalse(DecisionSession.canSharePrefix(ring, 2048, twoShortBranches, false, 1));
        // On GPU (ring = 2560): 2-token branch stays within the 512-slot slack.
        assertTrue(DecisionSession.canSharePrefix(ring, 2048, twoShortBranches, true, 512));
        // A 600-token prior branch exceeds the 512-slot slack even on GPU.
        List<List<Integer>> longPriorBranch = List.of(Collections.nCopies(600, 1), List.of(12, 13));
        assertFalse(DecisionSession.canSharePrefix(ring, 2048, longPriorBranch, true, 512));
    }

    @Test
    public void scoredResultAccountsForPrefixReingestionWhenUnshared() {
        float[][] logits = new float[][] {{1f}, {2f}, {3f}};
        DecisionSession.Scored shared = DecisionSession.scoredResult(logits, 100, 3, 15, true);
        assertEquals(100, shared.sharedTokens());
        assertEquals(15, shared.branchTokens());

        DecisionSession.Scored unshared = DecisionSession.scoredResult(logits, 100, 3, 15, false);
        assertEquals(0, unshared.sharedTokens());
        assertEquals(315, unshared.branchTokens());
    }

    @Test
    public void stopAfterFirstCancelsOnceSamplerHasCapturedTheLogits() {
        boolean[] seen = {false};
        CancellableTokenConsumer consumer = DecisionSession.stopAfterFirst(seen);
        assertFalse(consumer.cancellationRequested());
        seen[0] = true;
        assertTrue(consumer.cancellationRequested());
    }

    @Test
    public void museGlimmer1MRingGuardsSharedPrefixOnCpuAndGpu() {
        var museGlimmer1M =
                new org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration(
                        "Q8_0", 6656, 19968, 52, 32, 2, 128, 262144, 1_048_576, 1_048_576, 1e-5f,
                        500000f, 2048, 4, 0.25f, 20f);
        List<List<Integer>> shortBranches = List.of(List.of(10, 11), List.of(12, 13));
        // CPU ring (2048) evicts slot 1 once a 2-token branch follows a 2048-token prefix.
        assertFalse(DecisionSession.canSharePrefix(museGlimmer1M, 2048, shortBranches, false, 1));
        // GPU ring at batch 512 has 640+ slots of headroom beyond the 2048 window.
        assertTrue(DecisionSession.canSharePrefix(museGlimmer1M, 2048, shortBranches, true, 512));
        // A 700-token prior branch exceeds even the GPU batch ring slack.
        List<List<Integer>> longPrior = List.of(Collections.nCopies(700, 1), List.of(12, 13));
        assertFalse(DecisionSession.canSharePrefix(museGlimmer1M, 2048, longPrior, true, 512));
    }
}

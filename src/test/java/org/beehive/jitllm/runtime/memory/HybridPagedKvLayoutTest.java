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
package org.beehive.jitllm.runtime.memory;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

/** Unit tests for the architecture-neutral {@link HybridPagedKvLayout} geometry and rewind math. */
public class HybridPagedKvLayoutTest {

    @Test
    public void splitsSlidingRingAndPerLayerGlobalArraysForArbitraryHybridStack() {
        // Gemma-4-like hybrid stack: 40 sliding layers (window 1024), 8 global layers, kvDim 512.
        HybridPagedKvLayout layout = new HybridPagedKvLayout(1_048_576, 40, 8, 512, 1024);

        assertEquals(32, layout.privateBlockSize());
        assertEquals(32_768, layout.blocksPerSequence(32));
        assertEquals(1024, layout.hostSlidingCacheCapacity());
        // Device ring at batch 512: roundUp(1024 + 512 + 128, 32) = 1664.
        assertEquals(1664, layout.deviceSlidingCacheCapacity(512, 32));
        assertEquals(52, layout.slidingRingBlocks(512, 32));

        // Each global layer fits well under Integer.MAX_VALUE elements (1M * 512 = 536M).
        assertTrue(layout.globalElementsPerLayer(32) <= KeyValueAddressing.MAX_ARRAY_ELEMENTS);
        assertTrue(layout.slidingElements(512, 32) <= KeyValueAddressing.MAX_ARRAY_ELEMENTS);
        assertTrue(layout.largestAddressablePrivateContext(16, 512) >= 1_048_576);

        KeyValueReservation fp16Private = new KeyValueReservation(1, false, 16, true);
        long elements = layout.privateKeyValueElements(fp16Private, 512);
        long expected = (8L * 1_048_576L + 40L * 1664L) * 512L;
        assertEquals(expected, elements);
    }

    @Test
    public void rewindSafetyAccountsForWindowSizeAndBatchedPaddingMargin() {
        HybridPagedKvLayout layout = new HybridPagedKvLayout(131_072, 24, 6, 256, 2048);

        // Host ring = 2048: rewinding from 2050 to 2048 needs position 1, which was overwritten.
        assertFalse(layout.canRewindKeyValueCache(2050, 2048, false, 1));
        // Host ring = 2048: rewinding from 2048 to 1024 has never wrapped yet.
        assertTrue(layout.canRewindKeyValueCache(2048, 1024, false, 1));
        // Device ring at batch 512 = roundUp(2048 + 512 + 128, 16) = 2688: 2050 fits with margin.
        assertTrue(layout.canRewindKeyValueCache(2050, 2048, true, 512));
        // Device ring at batch 512: writing 2700 overwrites needed slot 1 for target 2048.
        assertFalse(layout.canRewindKeyValueCache(2700, 2048, true, 512));
    }

    @Test
    public void allGlobalLayoutAllowsUnlimitedRewindAndUsesSingleLayerAddressingLimit() {
        HybridPagedKvLayout globalOnly = new HybridPagedKvLayout(1_048_576, 0, 16, 256, 0);
        assertEquals(0L, globalOnly.slidingElements(512, 32));
        assertTrue(globalOnly.canRewindKeyValueCache(500_000, 128, true, 512));
        assertTrue(globalOnly.largestAddressablePrivateContext(16, 512) >= 8_000_000);
    }
}

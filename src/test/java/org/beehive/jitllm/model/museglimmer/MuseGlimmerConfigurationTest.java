package org.beehive.jitllm.model.museglimmer;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.runtime.memory.KeyValueAddressing;
import org.beehive.jitllm.runtime.memory.KeyValueReservation;
import org.junit.Test;

/** Which layers slide and rotate, the widths that do not follow from dim, and 1M KV layout. */
public class MuseGlimmerConfigurationTest {

    private static MuseGlimmerConfiguration config(int contextLength) {
        return new MuseGlimmerConfiguration(
                "Q4_K",
                6656,
                19968,
                52,
                32,
                2,
                128,
                202048,
                1_048_576,
                contextLength,
                1e-5f,
                500000f,
                2048,
                4,
                0.19611613f,
                20f);
    }

    @Test
    public void everyFourthLayerSeesTheWholeContext() {
        MuseGlimmerConfiguration c = config(4096);
        assertEquals(39, c.slidingWindowLayerCount());
        assertEquals(13, c.globalLayerCount());
        assertEquals(0, c.firstSlidingWindowLayer());
        assertEquals(50, c.lastSlidingWindowLayer());
        assertEquals(3, c.firstGlobalLayer());
        assertEquals(51, c.lastGlobalLayer());
        int slidingIdx = 0;
        int globalIdx = 0;
        for (int layer = 0; layer < 52; layer++) {
            boolean global = layer % 4 == 3;
            assertEquals("layer " + layer, !global, c.isSlidingWindowLayer(layer));
            assertEquals("layer " + layer, global ? 0 : 2048, c.window(layer));
            if (global) {
                assertEquals(globalIdx++, c.globalLayerIndex(layer));
                assertEquals(-1, c.slidingWindowLayerIndex(layer));
            } else {
                assertEquals(slidingIdx++, c.slidingWindowLayerIndex(layer));
                assertEquals(-1, c.globalLayerIndex(layer));
            }
        }
        assertFalse(c.isSlidingWindowLayer(51));
        assertTrue(c.isSlidingWindowLayer(0));
        assertEquals(-1, c.previousSlidingWindowLayer(0));
        assertEquals(2, c.previousSlidingWindowLayer(4));
        assertEquals(-1, c.previousGlobalLayer(3));
        assertEquals(3, c.previousGlobalLayer(7));
    }

    @Test
    public void theHeadsAreNarrowerThanTheModel() {
        MuseGlimmerConfiguration c = config(4096);
        assertEquals(4096, c.queryDim());
        assertEquals(256, c.kvDim());
        assertEquals(16, c.kvMul());
    }

    @Test
    public void oneMillionContextIsAddressableWithRingBufferedSlidingLayers() {
        MuseGlimmerConfiguration c = config(1_048_576);
        // Advertised addressing ceiling must itself be attainable under adaptive privateBlockSize.
        int addressable = c.largestAddressablePrivateContext(KeyValueReservation.BLOCK_SIZE_TOKENS);
        assertTrue(addressable >= 1_048_576);
        int blockAtCeiling =
                KeyValueAddressing.privateBlockSize(
                        addressable, KeyValueReservation.BLOCK_SIZE_TOKENS);
        assertTrue(
                KeyValueAddressing.privateElements(addressable, 1, c.kvDim(), blockAtCeiling)
                        <= KeyValueAddressing.MAX_ARRAY_ELEMENTS);
        int blockPastCeiling =
                KeyValueAddressing.privateBlockSize(
                        addressable + 1, KeyValueReservation.BLOCK_SIZE_TOKENS);
        assertTrue(
                KeyValueAddressing.privateElements(addressable + 1, 1, c.kvDim(), blockPastCeiling)
                        > KeyValueAddressing.MAX_ARRAY_ELEMENTS);
        assertEquals(32, c.privateBlockSize());
        assertTrue(1_048_576 / c.privateBlockSize() <= KeyValueAddressing.MAX_BLOCKS_PER_SLOT);
        assertEquals(2048, c.hostSlidingCacheCapacity());
        // 2048 window + 512 batch + 128 margin = 2688 (exact multiple of 32)
        assertEquals(2688, c.deviceSlidingCacheCapacity(512, 32));
        // Single-token GPU ring at 1M (block 32): 2048 + 1 + 32 rounded up to 32 = 2112.
        assertEquals(2112, c.deviceSlidingCacheCapacity(1, 32));
        // Short context never allocates more than the block-rounded context length.
        assertEquals(1024, config(1024).deviceSlidingCacheCapacity(512, 16));
        assertFalse(c.usesScalarAttentionWorkspace());
    }

    @Test
    public void rewindSafetyDetectsOverwrittenSlidingWindowEntries() {
        MuseGlimmerConfiguration c = config(1_048_576);
        // Host/CPU ring holds 2048 positions: before wrapping, any rewind is safe.
        assertTrue(c.canRewindKeyValueCache(2048, 100, false, 1));
        assertTrue(c.canRewindKeyValueCache(2048, 2048, false, 1));
        // Past 2048 on CPU, exact continuation is safe, while rewinding past evicted slots is not.
        assertTrue(c.canRewindKeyValueCache(3000, 3000, false, 1));
        assertTrue(c.canRewindKeyValueCache(3000, 2999, false, 1));
        assertFalse(c.canRewindKeyValueCache(3000, 2998, false, 1));
        assertTrue(c.canRewindKeyValueCache(3000, 0, false, 1));

        // Single-token GPU ring holds 2112 positions (64 positions of slack past the 2048 window),
        // so short rewinds stay valid instead of resetting like CPU's 2048-position ring.
        assertTrue(c.canRewindKeyValueCache(3000, 2950, true, 1));
        assertFalse(c.canRewindKeyValueCache(3000, 2934, true, 1));

        // Batched prefill (width 512, block 32 -> ring 2688): small rewinds stay intact while
        // rewinds past the surviving ring force a reset.
        // At highWaterMark = 10_000 (aligned 10_000), target = 9_400 needs oldest = 7_353;
        // 7_353 + 2_688 = 10_041 >= 10_000 (safe).
        assertTrue(c.canRewindKeyValueCache(10_000, 9_400, true, 512));
        // At target = 9_300, oldest = 7_253; 7_253 + 2_688 = 9_941 < 10_000 (overwritten).
        assertFalse(c.canRewindKeyValueCache(10_000, 9_300, true, 512));
        // Exact continuation at 1M is always safe.
        assertTrue(c.canRewindKeyValueCache(1_048_000, 1_048_000, true, 512));
    }

    @Test
    public void recurrentModelsAllowExactPrefixExtensionWithoutRewind() {
        Qwen35Configuration recurrent =
                new Qwen35Configuration(
                        "Q8_0",
                        5120,
                        17408,
                        64,
                        0,
                        24,
                        4,
                        256,
                        256,
                        4,
                        4,
                        128,
                        16,
                        48,
                        6144,
                        64,
                        248320,
                        262144,
                        8192,
                        1e-6f,
                        10_000_000f);
        assertTrue(recurrent.recurrentStateBytes() > 0);
        // Exact extension (no rewind) must stay permitted; rewinding earlier still resets.
        assertTrue(recurrent.canRewindKeyValueCache(500, 500, false, 1));
        assertTrue(recurrent.canRewindKeyValueCache(500, 500, true, 512));
        assertFalse(recurrent.canRewindKeyValueCache(500, 499, false, 1));
    }

    @Test
    public void extremeSlidingWindowRespectsPrefillBatchWidthInAddressingCeiling() {
        // 39 sliding layers x kvDim 256 x (window 214_528 + batch 512 + margin 128) = 2_148_237_312
        // elements, which exceeds MAX_ARRAY_ELEMENTS for batch 512 even though batch 1 fits.
        MuseGlimmerConfiguration hugeWindow =
                new MuseGlimmerConfiguration(
                        "Q8_0", 6656, 19968, 52, 32, 2, 128, 262144, 1_048_576, 1_048_576, 1e-5f,
                        500000f, 214_528, 4, 0.25f, 20f);
        int limit =
                hugeWindow.largestAddressablePrivateContext(
                        KeyValueReservation.BLOCK_SIZE_TOKENS, 512);
        assertTrue("expected sliding array limit below 1M, got " + limit, limit < 1_048_576);
        int block =
                KeyValueAddressing.privateBlockSize(limit, KeyValueReservation.BLOCK_SIZE_TOKENS);
        long elementsAtLimit =
                (long) hugeWindow.slidingWindowLayerCount()
                        * Math.min(limit, hugeWindow.deviceSlidingCacheCapacity(512, block))
                        * hugeWindow.kvDim();
        assertTrue(elementsAtLimit <= KeyValueAddressing.MAX_ARRAY_ELEMENTS);
    }
}

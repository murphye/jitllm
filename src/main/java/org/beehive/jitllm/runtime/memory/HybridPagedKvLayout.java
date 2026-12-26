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

/**
 * Addressing, sizing, and rewind geometry for a hybrid key/value cache that splits sliding-window
 * layers from full-context (global) layers:
 *
 * <ul>
 *   <li>All sliding-window layers share one bounded ring buffer (addressed through a wrapping block
 *       table) sized to the sliding window on the host and to the window plus prefill chunk width
 *       and alignment headroom on the device.
 *   <li>Each global attention layer keeps its own full-context array (addressed through an identity
 *       block table with adaptive block sizes), keeping every TornadoVM array within {@link
 *       KeyValueAddressing#MAX_ARRAY_ELEMENTS} at 1M+ token contexts.
 * </ul>
 *
 * <p>Architecture-neutral so any hybrid sliding-window/global model family (such as Muse Glimmer,
 * Gemma 4, or future hybrid transformers) shares one source of truth between memory preflight,
 * server context admission, rewind guards, and device allocation.
 */
public record HybridPagedKvLayout(
        int contextLength, int slidingLayers, int globalLayers, int kvDim, int slidingWindow) {

    /**
     * Alignment headroom added to the sliding-window ring capacity on batched prefill: 64-key
     * block-start alignment plus 16-key value-tail zeroing (at most 78 positions), rounded up to a
     * generous power of two so a chunk never overwrites keys still read by its own window.
     */
    public static final int SLIDING_BATCH_RING_MARGIN = 128;

    /** Block size for private key/value tables using the default 16-token base block. */
    public int privateBlockSize() {
        return privateBlockSize(KeyValueReservation.BLOCK_SIZE_TOKENS);
    }

    /** Block size stepping up from {@code baseBlockSize} before the 16-bit block count wraps. */
    public int privateBlockSize(int baseBlockSize) {
        return KeyValueAddressing.privateBlockSize(contextLength, baseBlockSize);
    }

    /** Logical blocks covering {@link #contextLength} at {@code blockSize}. */
    public int blocksPerSequence(int blockSize) {
        return (int) ((contextLength + (long) blockSize - 1) / blockSize);
    }

    /**
     * Positions retained in the host (CPU) ring buffer for each sliding-window layer: single-token
     * execution needs only the window itself, capped at the context length.
     */
    public int hostSlidingCacheCapacity() {
        return Math.min(contextLength, slidingWindow);
    }

    /**
     * Positions retained in the device ring buffer for each sliding-window layer, in whole blocks
     * of {@code blockSize}. Wide enough that a prefill chunk of {@code prefillBatchSize} tokens
     * (plus tile alignment and value-tail zeroing) never aliases an unread key in its own window,
     * and never larger than the block-rounded context length.
     */
    public int deviceSlidingCacheCapacity(int prefillBatchSize, int blockSize) {
        long roundedContext = roundUp(contextLength, blockSize);
        int batch = Math.max(prefillBatchSize, 1);
        long margin = batch > 1 ? SLIDING_BATCH_RING_MARGIN : blockSize;
        long required = roundUp((long) slidingWindow + batch + margin, blockSize);
        return (int) Math.min(roundedContext, required);
    }

    /** Physical blocks in the device sliding-window ring buffer. */
    public int slidingRingBlocks(int prefillBatchSize, int blockSize) {
        return deviceSlidingCacheCapacity(prefillBatchSize, blockSize) / blockSize;
    }

    /** Elements allocated in each global layer's key (or value) array. */
    public long globalElementsPerLayer(int blockSize) {
        return globalLayers > 0
                ? KeyValueAddressing.privateElements(contextLength, 1, kvDim, blockSize)
                : 0L;
    }

    /**
     * Total elements allocated across all sliding layers in the shared ring key (or value) array.
     */
    public long slidingElements(int prefillBatchSize, int blockSize) {
        return slidingLayers > 0
                ? (long) slidingLayers
                        * deviceSlidingCacheCapacity(prefillBatchSize, blockSize)
                        * kvDim
                : 0L;
    }

    /** Packed {@code blockSize | (blocksPerSeq << 16)} shared by both block tables. */
    public int blockConfig(int blockSize) {
        return blockSize | (blocksPerSequence(blockSize) << 16);
    }

    /** Stride in elements between physical blocks of a single global layer array. */
    public int globalBlockStride(int blockSize) {
        return blockSize * kvDim;
    }

    /** Stride in elements between physical blocks of the shared sliding-window ring array. */
    public int slidingBlockStride(int blockSize) {
        return slidingLayers * blockSize * kvDim;
    }

    /**
     * Longest private context addressable by this hybrid layout at {@code prefillBatchSize},
     * bounded by one global layer's {@code int}-indexed capacity and the shared sliding ring.
     */
    public int largestAddressablePrivateContext(int baseBlockSize, int prefillBatchSize) {
        int globalLimit = KeyValueAddressing.largestAdaptivePrivateContext(1, kvDim, baseBlockSize);
        if (slidingLayers == 0) {
            return globalLimit;
        }
        int batch = Math.max(prefillBatchSize, 1);
        int maxBlock = KeyValueAddressing.privateBlockSize(globalLimit, baseBlockSize);
        for (int block = maxBlock; block >= baseBlockSize; block >>>= 1) {
            long maxForBlock =
                    Math.min(
                            globalLimit,
                            Math.min(
                                    Integer.MAX_VALUE,
                                    (long) KeyValueAddressing.MAX_BLOCKS_PER_SLOT * block));
            long rounded = roundUp(maxForBlock, block);
            long margin = batch > 1 ? SLIDING_BATCH_RING_MARGIN : block;
            long ring = Math.min(rounded, roundUp((long) slidingWindow + batch + margin, block));
            long slidingElems = (long) slidingLayers * ring * kvDim;
            if (slidingElems <= KeyValueAddressing.MAX_ARRAY_ELEMENTS) {
                return (int) maxForBlock;
            }
        }
        return KeyValueAddressing.largestAdaptivePrivateContext(
                slidingLayers, kvDim, baseBlockSize);
    }

    /**
     * Total key (or value) elements allocated across global and sliding layers for a private
     * reservation.
     */
    public long privateKeyValueElements(KeyValueReservation reservation, int prefillBatchSize) {
        int blockSize = privateBlockSize(reservation.blockSizeTokens());
        long globalPositions = roundUp(contextLength, blockSize);
        long slidingPositions = deviceSlidingCacheCapacity(prefillBatchSize, blockSize);
        return ((long) globalLayers * globalPositions + (long) slidingLayers * slidingPositions)
                * kvDim;
    }

    /**
     * Whether rewinding to {@code targetPosition} after writing up to {@code highWaterMark}
     * (exclusive) preserves every sliding-window entry in {@code [max(0, targetPosition -
     * slidingWindow + 1), targetPosition)}.
     */
    public boolean canRewindKeyValueCache(
            int highWaterMark, int targetPosition, boolean device, int prefillBatchSize) {
        if (slidingLayers == 0
                || targetPosition <= 0
                || highWaterMark <= 0
                || targetPosition >= highWaterMark) {
            return true;
        }
        int blockSize = privateBlockSize();
        int ring =
                device
                        ? deviceSlidingCacheCapacity(prefillBatchSize, blockSize)
                        : hostSlidingCacheCapacity();
        long writtenBound =
                device && prefillBatchSize > 1 ? roundUp(highWaterMark, 16) : (long) highWaterMark;
        if (writtenBound <= ring) {
            return true;
        }
        long oldestNeeded = Math.max(0L, (long) targetPosition - slidingWindow + 1);
        return writtenBound <= oldestNeeded + ring;
    }

    private static long roundUp(long value, int multiple) {
        return ((value + multiple - 1) / multiple) * multiple;
    }
}

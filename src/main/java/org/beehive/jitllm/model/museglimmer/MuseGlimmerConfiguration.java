package org.beehive.jitllm.model.museglimmer;

import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.runtime.memory.KeyValueAddressing;
import org.beehive.jitllm.runtime.memory.KeyValueReservation;

/**
 * Muse Glimmer's text model: a dense stack whose layers attend over a sliding window with RoPE,
 * except every {@link #slidingWindowPattern}-th, which attends over the whole context with no
 * positional encoding. The head width is stated by the file and is not {@code dim / heads}.
 *
 * @param slidingWindowPattern the period of the layer pattern: 4 for three sliding layers and one
 *     global one
 * @param logitScale what the vocabulary projection is multiplied by before the soft cap
 * @param finalLogitSoftcapping {@code cap} in {@code cap * tanh(logit / cap)}, or 0 for none
 */
public record MuseGlimmerConfiguration(
        String quantization,
        int dim,
        int hiddenDim,
        int numberOfLayers,
        int numberOfHeads,
        int numberOfKeyValueHeads,
        int headSize,
        int vocabularySize,
        int contextLengthModel,
        int contextLength,
        float rmsNormEps,
        float ropeTheta,
        int slidingWindow,
        int slidingWindowPattern,
        float logitScale,
        float finalLogitSoftcapping)
        implements Configuration {

    /** The epsilon of the norms after attention and after the feed-forward; not in the file. */
    public static final float POST_NORM_EPS = 1e-8f;

    /**
     * Alignment headroom added to the sliding-window ring capacity on batched prefill: 64-key
     * block-start alignment plus 16-key value-tail zeroing (at most 78 positions), rounded up to a
     * generous power of two so a chunk never overwrites keys still read by its own window.
     */
    public static final int SLIDING_BATCH_RING_MARGIN = 128;

    /**
     * Whether {@code layer} attends over the sliding window. Those layers rotate queries and keys;
     * the global ones do not.
     */
    public boolean isSlidingWindowLayer(int layer) {
        return layer % slidingWindowPattern < slidingWindowPattern - 1;
    }

    /** The window of {@code layer} in positions, or 0 where it attends over the whole context. */
    public int window(int layer) {
        return isSlidingWindowLayer(layer) ? slidingWindow : 0;
    }

    /** How many layers attend over the sliding window. */
    public int slidingWindowLayerCount() {
        int count = 0;
        for (int l = 0; l < numberOfLayers; l++) {
            if (isSlidingWindowLayer(l)) {
                count++;
            }
        }
        return count;
    }

    /** How many layers attend over the whole context. */
    public int globalLayerCount() {
        return numberOfLayers - slidingWindowLayerCount();
    }

    /** Dense index of sliding-window layer {@code layer}, or {@code -1} if it is global. */
    public int slidingWindowLayerIndex(int layer) {
        if (!isSlidingWindowLayer(layer)) {
            return -1;
        }
        return layer - layer / slidingWindowPattern;
    }

    /** Dense index of global layer {@code layer}, or {@code -1} if it slides. */
    public int globalLayerIndex(int layer) {
        if (isSlidingWindowLayer(layer)) {
            return -1;
        }
        return layer / slidingWindowPattern;
    }

    /** First sliding-window layer index, or {@code -1} when every layer is global. */
    public int firstSlidingWindowLayer() {
        for (int l = 0; l < numberOfLayers; l++) {
            if (isSlidingWindowLayer(l)) {
                return l;
            }
        }
        return -1;
    }

    /** Last sliding-window layer index, or {@code -1} when every layer is global. */
    public int lastSlidingWindowLayer() {
        for (int l = numberOfLayers - 1; l >= 0; l--) {
            if (isSlidingWindowLayer(l)) {
                return l;
            }
        }
        return -1;
    }

    /** Previous sliding-window layer before {@code layer}, or {@code -1} if none. */
    public int previousSlidingWindowLayer(int layer) {
        for (int l = layer - 1; l >= 0; l--) {
            if (isSlidingWindowLayer(l)) {
                return l;
            }
        }
        return -1;
    }

    /** First global layer index, or {@code -1} when every layer slides. */
    public int firstGlobalLayer() {
        for (int l = 0; l < numberOfLayers; l++) {
            if (!isSlidingWindowLayer(l)) {
                return l;
            }
        }
        return -1;
    }

    /** Last global layer index, or {@code -1} when every layer slides. */
    public int lastGlobalLayer() {
        for (int l = numberOfLayers - 1; l >= 0; l--) {
            if (!isSlidingWindowLayer(l)) {
                return l;
            }
        }
        return -1;
    }

    /** Previous global layer before {@code layer}, or {@code -1} if none. */
    public int previousGlobalLayer(int layer) {
        for (int l = layer - 1; l >= 0; l--) {
            if (!isSlidingWindowLayer(l)) {
                return l;
            }
        }
        return -1;
    }

    /** Block size for this configuration's private key/value tables. */
    public int privateBlockSize() {
        return KeyValueAddressing.privateBlockSize(
                contextLength, KeyValueReservation.BLOCK_SIZE_TOKENS);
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

    private static long roundUp(long value, int multiple) {
        return ((value + multiple - 1) / multiple) * multiple;
    }

    /**
     * Each global layer has its own key/value array and sliding layers share a bounded ring buffer,
     * so one global layer's {@code int}-indexed capacity sets the addressing bound (over 8M tokens
     * at {@code kvDim = 256}).
     */
    @Override
    public int largestAddressablePrivateContext(int blockSize) {
        return largestAddressablePrivateContext(blockSize, 1);
    }

    @Override
    public int largestAddressablePrivateContext(int blockSize, int prefillBatchSize) {
        int globalLimit = KeyValueAddressing.largestAdaptivePrivateContext(1, kvDim(), blockSize);
        if (slidingWindowLayerCount() == 0) {
            return globalLimit;
        }
        int batch = Math.max(prefillBatchSize, 1);
        int maxBlock = KeyValueAddressing.privateBlockSize(globalLimit, blockSize);
        for (int block = maxBlock; block >= blockSize; block >>>= 1) {
            long maxForBlock =
                    Math.min(
                            globalLimit,
                            Math.min(
                                    Integer.MAX_VALUE,
                                    (long) KeyValueAddressing.MAX_BLOCKS_PER_SLOT * block));
            long rounded = roundUp(maxForBlock, block);
            long margin = batch > 1 ? SLIDING_BATCH_RING_MARGIN : block;
            long ring = Math.min(rounded, roundUp((long) slidingWindow + batch + margin, block));
            long slidingElements = (long) slidingWindowLayerCount() * ring * kvDim();
            if (slidingElements <= KeyValueAddressing.MAX_ARRAY_ELEMENTS) {
                return (int) maxForBlock;
            }
        }
        return KeyValueAddressing.largestAdaptivePrivateContext(
                slidingWindowLayerCount(), kvDim(), blockSize);
    }

    /**
     * Global layers hold the full block-rounded context (one array per layer); sliding-window
     * layers hold only the bounded ring buffer.
     */
    @Override
    public long keyValueElements(KeyValueReservation reservation, int prefillBatchSize) {
        if (reservation.pooled()) {
            return Configuration.super.keyValueElements(reservation, prefillBatchSize);
        }
        int blockSize =
                KeyValueAddressing.privateBlockSize(contextLength, reservation.blockSizeTokens());
        long globalPositions = roundUp(contextLength, blockSize);
        long slidingPositions = deviceSlidingCacheCapacity(prefillBatchSize, blockSize);
        return ((long) globalLayerCount() * globalPositions
                        + (long) slidingWindowLayerCount() * slidingPositions)
                * kvDim();
    }

    /** Decode attention is always split-KV and never allocates {@code wrapAtt}. */
    @Override
    public boolean usesScalarAttentionWorkspace() {
        return false;
    }

    /**
     * Rewinding to {@code targetPosition} is safe only when none of the sliding-window keys needed
     * at {@code targetPosition} ({@code [max(0, targetPosition - slidingWindow + 1),
     * targetPosition)}) were overwritten by positions up to {@code highWaterMark}.
     */
    @Override
    public boolean canRewindKeyValueCache(
            int highWaterMark, int targetPosition, boolean device, int prefillBatchSize) {
        if (slidingWindowLayerCount() == 0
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

    /** One: the decode graphs consume the weights the prefill graphs uploaded. */
    @Override
    public int weightBindingFamilies(int layerGraphFamilies) {
        return 1;
    }

    /** The batched prefill's output gates and normalized attention inputs, in FP32. */
    @Override
    public long additionalBatchWorkspaceBytes(int batchSize) {
        long rows = (batchSize + 127L) & ~127L;
        return batchSize > 1 ? rows * (queryDim() + (long) dim) * Float.BYTES : 0;
    }

    @Override
    public int numberOfHeadsKey() {
        return numberOfKeyValueHeads;
    }

    @Override
    public int kvDim() {
        return numberOfKeyValueHeads * headSize;
    }

    @Override
    public int kvMul() {
        return numberOfHeads / numberOfKeyValueHeads;
    }

    @Override
    public int queryWidth() {
        return queryDim();
    }

    /** The shared projections and the attention output gate. */
    @Override
    public long projectionWeights() {
        long d = dim;
        long q = queryDim();
        return (d * (q + 2L * kvDim()) + 2 * q * d + 3 * d * hiddenDim) * numberOfLayers;
    }
}

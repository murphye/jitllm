package org.beehive.jitllm.inference.state;

import java.util.function.Supplier;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspaces;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.kv.KvLease;
import org.beehive.jitllm.runtime.memory.KeyValueAddressing;
import org.beehive.jitllm.tensor.standard.ArrayFloatTensor;
import org.beehive.jitllm.tensor.standard.ArrayHalfFloatTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;

/**
 * Muse Glimmer's state. The query, the output gate and the attention output are {@code heads *
 * headSize} wide, which is narrower than the residual stream.
 *
 * <p>Key/value storage splits by layer kind: the sliding-window layers live in a bounded ring
 * buffer (sized to the window on the host, and to the window plus prefill batch and alignment
 * margin on the device, addressed through a wrapping block table), while each global attention
 * layer keeps its own full-context array so contexts up to 1M tokens stay inside {@code int}-sized
 * TornadoVM arrays.
 */
public final class MuseGlimmerState extends State {

    /**
     * Execution target handed in for one construction: {@code TRUE} allocates device caches only
     * (avoiding multi-gigabyte host heap arrays on GPU runs), {@code FALSE} allocates host caches
     * only, and {@code null} allocates both for direct test construction.
     */
    private static final ThreadLocal<Boolean> DEVICE_FOR_CONSTRUCTION = new ThreadLocal<>();

    /** Builds a state targeting the device ({@code true}) or host ({@code false}) exclusively. */
    public static <T> T withDeviceArrays(boolean device, Supplier<T> build) {
        Boolean previous = DEVICE_FOR_CONSTRUCTION.get();
        DEVICE_FOR_CONSTRUCTION.set(device);
        try {
            return build.get();
        } finally {
            if (previous == null) {
                DEVICE_FOR_CONSTRUCTION.remove();
            } else {
                DEVICE_FOR_CONSTRUCTION.set(previous);
            }
        }
    }

    /** The attention output, before the output projection ({@code queryDim}). */
    public final FloatTensor attentionOut;

    /** The projection whose sigmoid multiplies the attention output ({@code queryDim}). */
    public final FloatTensor outputGate;

    /** Positions retained per sliding-window layer in the host key/value ring buffer. */
    public final int cpuSlidingCacheCapacity;

    /**
     * Packed block config ({@code blockSize | (blocksPerSeq << 16)}) for the sliding ring cache.
     */
    public final int slidingKvBlockCfg;

    /** Stride between physical blocks in the shared sliding-window ring cache. */
    public final int slidingKvBlockStride;

    public MuseGlimmerState(Configuration config, int batchsize) {
        this(config, batchsize, null);
    }

    /**
     * @param lease the KV lease whose shared storage this state addresses, or {@code null} to
     *     allocate its own arrays
     */
    public MuseGlimmerState(Configuration config, int batchsize, KvLease lease) {
        super(config, batchsize, rejectPooledLease(lease));
        MuseGlimmerConfiguration c = (MuseGlimmerConfiguration) config;
        // The logits graph's RMS reduction runs one work-group of this many threads.
        this.localSize = 256;
        this.attentionOut = ArrayFloatTensor.allocate(config.queryDim());
        this.outputGate = ArrayFloatTensor.allocate(config.queryDim());
        this.cpuSlidingCacheCapacity = c.hostSlidingCacheCapacity();
        this.slidingKvBlockCfg = this.kvBlockCfg;
        int blockSize = c.privateBlockSize();
        this.slidingKvBlockStride =
                this.kvBlockCfg == 0 ? 0 : c.slidingWindowLayerCount() * blockSize * c.kvDim();
        if (prefillBatchWidth > 1 && allocateDevice()) {
            // Whole 128-row tiles, as the tensor-core GEMMs write them.
            int rows = (prefillBatchWidth + 127) & ~127;
            workspace.wrapAttnGateBatch = TornadoWorkspaces.floats(rows * config.queryDim());
            workspace.wrapNormedBatch = TornadoWorkspaces.floats(rows * config.dim());
        }
    }

    private static KvLease rejectPooledLease(KvLease lease) {
        if (lease != null && lease.storage() != null) {
            throw new UnsupportedOperationException(
                    "muse-glimmer's split sliding/global key/value layout does not support pooled"
                            + " KvLease storage");
        }
        return lease;
    }

    private static boolean allocateHost() {
        Boolean target = DEVICE_FOR_CONSTRUCTION.get();
        return target == null || !target;
    }

    private static boolean allocateDevice() {
        Boolean target = DEVICE_FOR_CONSTRUCTION.get();
        return target == null || target;
    }

    /**
     * Muse Glimmer keeps its FP16 cache split across the shared sliding ring and per-layer global
     * arrays rather than in {@code wrapKeyCacheFP16}. Host-only CPU states report from their host
     * key cache tensors.
     */
    @Override
    public boolean usesFp16KeyValueCache() {
        if (workspace.wrapSlidingKeyCacheFP16 != null
                || (workspace.wrapGlobalKeyCachesFP16 != null
                        && workspace.wrapGlobalKeyCachesFP16.length > 0)) {
            return true;
        }
        return workspace.wrapX == null
                && keyCache != null
                && keyCache.length > 0
                && keyCache[0] instanceof ArrayHalfFloatTensor;
    }

    @Override
    protected int batchQDim(Configuration config) {
        return config.queryDim();
    }

    @Override
    protected int batchKvDim(Configuration config) {
        return config.kvDim();
    }

    @Override
    protected StateFields createStateFields(Configuration configuration) {
        MuseGlimmerConfiguration config = (MuseGlimmerConfiguration) configuration;
        StateFields fields = new StateFields();
        int dim = config.dim();
        int qDim = config.queryDim();
        int kvDim = config.kvDim();
        int hidden = config.hiddenDim();

        fields.x = ArrayFloatTensor.allocate(dim);
        fields.xb = ArrayFloatTensor.allocate(dim);
        fields.xb2 = ArrayFloatTensor.allocate(dim);
        fields.hb = ArrayFloatTensor.allocate(hidden);
        fields.hb2 = ArrayFloatTensor.allocate(hidden);
        fields.q = ArrayFloatTensor.allocate(qDim);
        fields.k = ArrayFloatTensor.allocate(kvDim);
        fields.v = ArrayFloatTensor.allocate(kvDim);
        fields.logits = ArrayFloatTensor.allocate(config.vocabularySize());

        if (allocateHost()) {
            fields.att = ArrayFloatTensor.allocate(config.numberOfHeads(), config.contextLength());
            fields.keyCache = hostKeyValues(config);
            fields.valueCache = hostKeyValues(config);
        }

        if (!allocateDevice()) {
            fields.kvBlockCfg = 0;
            fields.kvBlockStride = 0;
            return fields;
        }

        switch (config.quantization()) {
            case "FP16" -> TornadoWorkspaces.activationFP16(workspace, dim);
            case "Q8_0" -> TornadoWorkspaces.activationQ8_0(workspace, dim);
            default ->
                    throw new UnsupportedOperationException(
                            "Unsupported quantization format: " + config.quantization());
        }
        workspace.wrapX = TornadoWorkspaces.floats(dim);
        workspace.wrapXb = TornadoWorkspaces.floats(dim);
        workspace.wrapXb2 = TornadoWorkspaces.floats(dim);
        workspace.wrapHb = TornadoWorkspaces.floats(hidden);
        workspace.wrapHb2 = TornadoWorkspaces.floats(hidden);
        workspace.wrapXFP16 = TornadoWorkspaces.halfFloats(dim);
        workspace.wrapXbFP16 = TornadoWorkspaces.halfFloats(dim);
        workspace.wrapLogits = TornadoWorkspaces.floats(config.vocabularySize());
        workspace.wrapQ = TornadoWorkspaces.floats(qDim);
        workspace.wrapK = TornadoWorkspaces.floats(kvDim);
        workspace.wrapV = TornadoWorkspaces.floats(kvDim);
        workspace.wrapAttnGate = TornadoWorkspaces.floats(qDim);
        // The packed-integer projections' quantized activation, sized for the widest they read.
        TornadoWorkspaces.packedActivation(workspace, Math.max(Math.max(dim, hidden), qDim));

        allocateDeviceKeyValues(fields, config, kvDim);

        // Per head and partition: the head's weighted values, its running max and its sum.
        // Decode attention is always split-KV, so the scalar heads x contextLength wrapAtt is not
        // allocated (which saves 128 MiB at 1M context).
        workspace.wrapAttSplit =
                TornadoWorkspaces.floats(
                        config.numberOfHeads() * SPLIT_KV * (config.headSize() + 2));
        // [0] = position, [1] = table-local KV slot.
        workspace.positionHolder = TornadoWorkspaces.ints(2);

        int partials = 1 + (dim + localSize - 1) / localSize;
        workspace.temp = TornadoWorkspaces.floats(partials);
        workspace.tempFFN = TornadoWorkspaces.floats(partials);
        workspace.tempLogits = TornadoWorkspaces.floats(partials);
        return fields;
    }

    private void allocateDeviceKeyValues(
            StateFields fields, MuseGlimmerConfiguration config, int kvDim) {
        int blockSize = config.privateBlockSize();
        int blocksPerSeq = (config.contextLength() + blockSize - 1) / blockSize;
        int globalLayers = config.globalLayerCount();
        int slidingLayers = config.slidingWindowLayerCount();

        long globalElementsPerLayer =
                globalLayers > 0
                        ? KeyValueAddressing.privateElements(
                                config.contextLength(), 1, kvDim, blockSize)
                        : 0L;
        int slidingCapacity = config.deviceSlidingCacheCapacity(prefillBatchWidth, blockSize);
        int slidingRingBlocks = slidingCapacity / blockSize;
        long slidingElements =
                slidingLayers > 0 ? (long) slidingLayers * slidingCapacity * kvDim : 0L;

        if (globalElementsPerLayer > KeyValueAddressing.MAX_ARRAY_ELEMENTS
                || slidingElements > KeyValueAddressing.MAX_ARRAY_ELEMENTS) {
            throw new IllegalArgumentException(
                    KeyValueAddressing.tooLongMessage(
                            config.contextLength(),
                            config.largestAddressablePrivateContext(blockSize, prefillBatchWidth)));
        }

        fields.kvBlockCfg = blockSize | (blocksPerSeq << 16);
        fields.kvBlockStride = blockSize * kvDim;

        if (globalLayers > 0) {
            TornadoWorkspaces.identityBlockTable(workspace, blocksPerSeq);
        }
        if (slidingLayers > 0) {
            TornadoWorkspaces.slidingRingBlockTable(workspace, blocksPerSeq, slidingRingBlocks);
        }
        if (storageOptions().usesFp16KeyValueCache()) {
            TornadoWorkspaces.museGlimmerKeyValueFP16(
                    workspace, globalLayers, (int) globalElementsPerLayer, (int) slidingElements);
        }
    }

    private FloatTensor[] hostKeyValues(MuseGlimmerConfiguration config) {
        int layers = config.numberOfLayers();
        int slidingPositions = config.hostSlidingCacheCapacity();
        int globalPositions = config.contextLength();
        int kvDim = config.kvDim();
        FloatTensor[] caches = new FloatTensor[layers];
        for (int l = 0; l < layers; l++) {
            int positions = config.isSlidingWindowLayer(l) ? slidingPositions : globalPositions;
            caches[l] = allocateKeyValue(positions, kvDim);
        }
        return caches;
    }
}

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
package org.beehive.jitllm.backend.tornado.workspace;

import org.beehive.jitllm.backend.tornado.kv.TornadoKvStore;
import org.beehive.jitllm.runtime.kv.KvLease;
import org.beehive.jitllm.runtime.kv.KvStorage;
import org.beehive.jitllm.runtime.memory.HybridPagedKvLayout;
import org.beehive.jitllm.runtime.memory.KeyValueAddressing;
import org.beehive.jitllm.runtime.memory.KeyValueReservation;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Allocates the device arrays a workspace is made of.
 *
 * <p>Deliberately small and concrete. Four allocators and two shape-specific helpers, named for
 * what they make. Not a builder DSL, not a property bag, and not a generic allocator interface: the
 * families call it directly, and the sizes they pass are the sizes they passed before.
 */
public final class TornadoWorkspaces {

    private TornadoWorkspaces() {}

    public static FloatArray floats(int size) {
        return new FloatArray(size);
    }

    public static HalfFloatArray halfFloats(int size) {
        return new HalfFloatArray(size);
    }

    public static IntArray ints(int size) {
        return new IntArray(size);
    }

    public static ByteArray bytes(int size) {
        return new ByteArray(size);
    }

    /**
     * Writes the decode position, keeping the key/value slot alongside it.
     *
     * <p>The two live in one control array, and a write that sets the position and forgets the slot
     * points the kernels at slot 0 — another session's key/value once storage is shared. Keeping
     * them in one method is what stops that being possible.
     */
    public static void setPosition(TornadoWorkspace workspace, int position, int kvSlot) {
        workspace.positionHolder.set(0, position);
        if (workspace.positionHolder.getSize() > 1) {
            workspace.positionHolder.set(1, kvSlot);
        }
    }

    /** Clears the position for a fresh execution, preserving the slot. */
    public static void resetPosition(TornadoWorkspace workspace, int kvSlot) {
        workspace.positionHolder.init(0);
        if (workspace.positionHolder.getSize() > 1) {
            workspace.positionHolder.set(1, kvSlot);
        }
    }

    /** Writes the slot into an already-allocated control array, if it has room for one. */
    public static void writeSlot(TornadoWorkspace workspace, int kvSlot) {
        if (workspace.positionHolder != null && workspace.positionHolder.getSize() > 1) {
            workspace.positionHolder.set(1, kvSlot);
        }
    }

    /** An identity-mapped block table: logical block i is physical block i. */
    public static void identityBlockTable(TornadoWorkspace workspace, int blocks) {
        workspace.wrapBlockTable = identityBlockTableArray(blocks);
    }

    private static IntArray identityBlockTableArray(int blocks) {
        IntArray table = new IntArray(blocks);
        for (int b = 0; b < blocks; b++) {
            table.set(b, b);
        }
        return table;
    }

    /** A wrapping block table for a sliding-window ring: logical block b maps to b % ring. */
    private static IntArray slidingRingBlockTableArray(int logicalBlocks, int ringBlocks) {
        IntArray table = new IntArray(logicalBlocks);
        for (int b = 0; b < logicalBlocks; b++) {
            table.set(b, b % ringBlocks);
        }
        return table;
    }

    /**
     * Allocates a {@link HybridPagedKvCache} on {@code workspace} matching {@code layout} and
     * {@code prefillBatchSize}, validating array sizes against {@link
     * KeyValueAddressing#MAX_ARRAY_ELEMENTS}. Also publishes the global identity table on {@code
     * workspace.wrapBlockTable} when global layers exist.
     */
    public static HybridPagedKvCache hybridPagedKeyValueFP16(
            TornadoWorkspace workspace,
            HybridPagedKvLayout layout,
            int prefillBatchSize,
            boolean fp16Cache) {
        int blockSize = layout.privateBlockSize();
        int blocksPerSeq = layout.blocksPerSequence(blockSize);
        long globalElementsPerLayer = layout.globalElementsPerLayer(blockSize);
        long slidingElements = layout.slidingElements(prefillBatchSize, blockSize);

        if (globalElementsPerLayer > KeyValueAddressing.MAX_ARRAY_ELEMENTS
                || slidingElements > KeyValueAddressing.MAX_ARRAY_ELEMENTS) {
            throw new IllegalArgumentException(
                    KeyValueAddressing.tooLongMessage(
                            layout.contextLength(),
                            layout.largestAddressablePrivateContext(
                                    KeyValueReservation.BLOCK_SIZE_TOKENS, prefillBatchSize)));
        }

        IntArray globalTable =
                layout.globalLayers() > 0 ? identityBlockTableArray(blocksPerSeq) : null;
        workspace.wrapBlockTable = globalTable;

        IntArray slidingTable =
                layout.slidingLayers() > 0
                        ? slidingRingBlockTableArray(
                                blocksPerSeq, layout.slidingRingBlocks(prefillBatchSize, blockSize))
                        : null;

        HalfFloatArray[] globalK = null;
        HalfFloatArray[] globalV = null;
        HalfFloatArray slidingK = null;
        HalfFloatArray slidingV = null;
        if (fp16Cache) {
            if (layout.globalLayers() > 0) {
                globalK = new HalfFloatArray[layout.globalLayers()];
                globalV = new HalfFloatArray[layout.globalLayers()];
                for (int g = 0; g < layout.globalLayers(); g++) {
                    globalK[g] = zeroedHalfFloats((int) globalElementsPerLayer);
                    globalV[g] = zeroedHalfFloats((int) globalElementsPerLayer);
                }
            }
            if (slidingElements > 0) {
                slidingK = zeroedHalfFloats((int) slidingElements);
                slidingV = zeroedHalfFloats((int) slidingElements);
            }
        }

        int blockCfg = layout.blockConfig(blockSize);
        HybridPagedKvCache cache =
                new HybridPagedKvCache(
                        slidingK,
                        slidingV,
                        slidingTable,
                        blockCfg,
                        layout.slidingBlockStride(blockSize),
                        globalK,
                        globalV,
                        globalTable,
                        blockCfg,
                        layout.globalBlockStride(blockSize));
        workspace.hybridKv = cache;
        return cache;
    }

    /** A session's own zeroed FP32 key/value pair. */
    public static void privateKeyValueFP32(TornadoWorkspace workspace, int elements) {
        workspace.wrapKeyCache = new FloatArray(elements);
        workspace.wrapValueCache = new FloatArray(elements);
    }

    /**
     * Allocates per-KV-layer FP16 key/value arrays for KV layers in {@code [firstKvLayer,
     * endKvLayer)}, leaving other stages' entries {@code null}.
     */
    public static void perLayerKeyValueFP16(
            TornadoWorkspace workspace,
            int totalKvLayers,
            int firstKvLayer,
            int endKvLayer,
            int elementsPerLayer) {
        HalfFloatArray[] k = new HalfFloatArray[totalKvLayers];
        HalfFloatArray[] v = new HalfFloatArray[totalKvLayers];
        for (int l = firstKvLayer; l < endKvLayer; l++) {
            k[l] = new HalfFloatArray(elementsPerLayer);
            v[l] = new HalfFloatArray(elementsPerLayer);
        }
        workspace.wrapKeyCacheFP16PerLayer = k;
        workspace.wrapValueCacheFP16PerLayer = v;
    }

    /**
     * Allocates per-KV-layer Q8_0 key/value byte arrays (34 bytes per 32 elements) for KV layers in
     * {@code [firstKvLayer, endKvLayer)}, leaving other stages' entries {@code null}.
     */
    public static void perLayerKeyValueQ8_0(
            TornadoWorkspace workspace,
            int totalKvLayers,
            int firstKvLayer,
            int endKvLayer,
            int bytesPerLayer) {
        ByteArray[] k = new ByteArray[totalKvLayers];
        ByteArray[] v = new ByteArray[totalKvLayers];
        for (int l = firstKvLayer; l < endKvLayer; l++) {
            k[l] = new ByteArray(bytesPerLayer);
            v[l] = new ByteArray(bytesPerLayer);
        }
        workspace.wrapKeyCacheQ8PerLayer = k;
        workspace.wrapValueCacheQ8PerLayer = v;
    }

    /**
     * Maximum query rows tiled at once in {@code qwen4exp}'s batched indexer score scratch (keeps
     * 1M-context score scratch at 64 MiB instead of 2.0 GiB and avoids int32 overflow).
     */
    public static final int QWEN4_INDEX_SCORE_TILE_ROWS = 64;

    /** Element count of {@code wrapIndexScoresBatch} for a chunk width and block count. */
    public static int qwen4IndexScoresElements(int batch, int blocks) {
        return Math.toIntExact((long) Math.min(batch, QWEN4_INDEX_SCORE_TILE_ROWS) * blocks);
    }

    /**
     * The Q8-block activation the packed-integer projections read, four quants per int with one
     * scale and one sum of quants per block of 32, sized for the widest activation any of them
     * reads; the narrower ones use a prefix, so one set serves every projection of a layer.
     */
    public static void packedActivation(TornadoWorkspace workspace, int widest) {
        workspace.wrapXbQuants = ints(widest / 4);
        workspace.wrapXbScales = floats(widest / 32);
        workspace.wrapXbSums = ints(widest / 32);
    }

    /**
     * A zeroed float array. A new TornadoVM array is already zeroed, since its memory comes from
     * {@code Arena.allocate}; writing the zeros again costs a {@code MemorySegment} store per
     * element, which some native-image builds run through a method handle.
     *
     * <p>Here rather than {@code floats(n).init(0)} at the call site for the reason every allocator
     * in this class is here: naming a TornadoVM type outside the backend is Rule 1, and its
     * allowlist is empty. A family says how large; the backend says what with.
     */
    public static FloatArray zeroedFloats(int size) {
        return new FloatArray(size);
    }

    /**
     * Zeroes a family's recurrent state, if it has any.
     *
     * <p>For {@code qwen35}, whose convolution windows and delta-net matrices are updated in place
     * and have no position to rewind: a reset must clear them or the next sequence continues the
     * last one. Null-safe, because the same state serves a host-only session that allocated none.
     */
    public static void zeroRecurrentState(TornadoWorkspace workspace) {
        if (workspace.wrapConvState != null) {
            workspace.wrapConvState.init(0.f);
        }
        if (workspace.wrapDeltaState != null) {
            workspace.wrapDeltaState.init(0.f);
        }
    }

    /** Zeroes {@code qwen4exp}'s device-side PLE convolution history and sparse indexer state. */
    public static void zeroQwen4RecurrentState(TornadoWorkspace workspace) {
        if (workspace.wrapPleHistory != null) {
            workspace.wrapPleHistory.init(0.f);
        }
        if (workspace.wrapIndexRing != null) {
            workspace.wrapIndexRing.init(0.f);
        }
        if (workspace.wrapIndexBlockKeys != null) {
            workspace.wrapIndexBlockKeys.init(0.f);
        }
    }

    /** Updates {@code qwen4exp}'s per-chunk dense-row header for a pipeline stage. */
    public static void setIndexDenseRows(
            TornadoWorkspace workspace, int startPos, int denseRows, int kvSlot) {
        if (workspace.wrapIndexDenseRows != null) {
            workspace.wrapIndexDenseRows.set(0, startPos);
            workspace.wrapIndexDenseRows.set(1, denseRows);
            workspace.wrapIndexDenseRows.set(2, kvSlot);
        }
    }

    /** Sets the active batch size an MoE plan reads. */
    public static void activeBatchSize(TornadoWorkspace workspace, int size) {
        workspace.activeBatchSizeHolder.init(size);
    }

    /**
     * A zeroed half-precision array; already zeroed when new, as {@link #zeroedFloats} explains.
     */
    public static HalfFloatArray zeroedHalfFloats(int size) {
        return new HalfFloatArray(size);
    }

    /** The staging activation for an FP16 model. */
    public static void activationFP16(TornadoWorkspace workspace, int size) {
        workspace.embeddingX = new HalfFloatArray(size);
    }

    /** The staging activation for a Q8_0 model: 2 bytes of scale plus 32 quants per block. */
    public static void activationQ8_0(TornadoWorkspace workspace, int size) {
        int blockSize = 32;
        int q8BlockBytes = 34;
        int blocksNeeded = (size + blockSize - 1) / blockSize;
        workspace.embeddingX = new ByteArray(blocksNeeded * q8BlockBytes);
    }

    /**
     * Makes a Q8_0 model's byte staging row hold an {@code embedding} row of {@code size} values:
     * F16 needs 2 bytes per value, more than a Q8_0 row, and a UD-Q8_K_XL file keeps its embeddings
     * in F16 beside Q8_0 layers. Called by the graphs that bind the row, before they bind it.
     */
    public static void stagingHolds(TornadoWorkspace workspace, DataType embedding, int size) {
        if (embedding == DataType.F16
                && workspace.embeddingX instanceof ByteArray bytes
                && bytes.getSize() < size * Short.BYTES) {
            workspace.embeddingX = new ByteArray(size * Short.BYTES);
        }
    }

    /**
     * Binds leased key/value storage into a workspace, or reports that there is none to bind.
     *
     * <p>This replaces the {@code KvFieldBinder} seam. That existed because {@code State} could not
     * name {@code TornadoKvStore} and something had to resolve a lease to arrays without putting a
     * cast outside the backend. Inside the backend the cast needs no ceremony, so the seam, its
     * resolver and its service registration are gone.
     *
     * @return whether leased storage was bound; {@code false} means the caller allocates its own,
     *     which is what a CPU-only runtime and an unleased state both do
     */
    public static boolean bindLeasedKeyValue(TornadoWorkspace workspace, KvLease lease) {
        return bindLeasedKeyValue(workspace, lease, null);
    }

    /**
     * As above, also reporting the store's block layout.
     *
     * <p>The layout is <b>the store's</b>, not something the state recomputes: block size, blocks
     * per slot and the stride between blocks are what the pool was built with, and a state that
     * derived its own would address a pool laid out differently. The two values reach the host side
     * through {@code layout}, which is why they are an output parameter rather than a field here —
     * they are read by the key/value addressing on both paths.
     */
    public static boolean bindLeasedKeyValue(
            TornadoWorkspace workspace, KvLease lease, int[] layout) {
        KvStorage storage = lease != null ? lease.storage() : null;
        if (storage == null) {
            return false;
        }
        if (!(storage instanceof TornadoKvStore store)) {
            throw new IllegalStateException(
                    "no compatible backend binding exists for key/value"
                            + " storage "
                            + storage.getClass().getName()
                            + "; this backend binds "
                            + TornadoKvStore.class.getName()
                            + ". A backend/storage mismatch is a configuration error, not a capacity one");
        }
        workspace.wrapKeyCache = store.keyPool();
        workspace.wrapValueCache = store.valuePool();
        workspace.wrapKeyCacheFP16 = store.keyPoolFP16();
        workspace.wrapValueCacheFP16 = store.valuePoolFP16();
        workspace.wrapBlockTable = store.blockTable();
        if (layout != null) {
            layout[0] = store.blockCfg();
            layout[1] = store.blockStride();
        }
        return true;
    }
}

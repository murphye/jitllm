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

import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Device-side storage and {@link TaskGraph} binding helper for a hybrid paged FP16 key/value cache:
 * one shared ring-buffered pair for sliding-window layers addressed through a wrapping block table,
 * and one full-context pair per global layer addressed through an identity block table.
 *
 * <p>Owned by {@link TornadoWorkspace#hybridKv} and reusable by any hybrid sliding-window/global
 * architecture without repeating per-layer cache selection or device residency wiring.
 */
public final class HybridPagedKvCache {

    /** Resolved device arrays and paging metadata for one transformer layer. */
    public record LayerSlice(
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            IntArray blockTable,
            int cacheLayer,
            int blockCfg,
            int blockStride) {}

    private final HalfFloatArray slidingKeyCacheFP16;
    private final HalfFloatArray slidingValueCacheFP16;
    private final IntArray slidingBlockTable;
    private final int slidingBlockCfg;
    private final int slidingBlockStride;

    private final HalfFloatArray[] globalKeyCachesFP16;
    private final HalfFloatArray[] globalValueCachesFP16;
    private final IntArray globalBlockTable;
    private final int globalBlockCfg;
    private final int globalBlockStride;

    public HybridPagedKvCache(
            HalfFloatArray slidingKeyCacheFP16,
            HalfFloatArray slidingValueCacheFP16,
            IntArray slidingBlockTable,
            int slidingBlockCfg,
            int slidingBlockStride,
            HalfFloatArray[] globalKeyCachesFP16,
            HalfFloatArray[] globalValueCachesFP16,
            IntArray globalBlockTable,
            int globalBlockCfg,
            int globalBlockStride) {
        this.slidingKeyCacheFP16 = slidingKeyCacheFP16;
        this.slidingValueCacheFP16 = slidingValueCacheFP16;
        this.slidingBlockTable = slidingBlockTable;
        this.slidingBlockCfg = slidingBlockCfg;
        this.slidingBlockStride = slidingBlockStride;
        this.globalKeyCachesFP16 = globalKeyCachesFP16;
        this.globalValueCachesFP16 = globalValueCachesFP16;
        this.globalBlockTable = globalBlockTable;
        this.globalBlockCfg = globalBlockCfg;
        this.globalBlockStride = globalBlockStride;
    }

    public boolean hasFp16Storage() {
        return slidingKeyCacheFP16 != null
                || (globalKeyCachesFP16 != null && globalKeyCachesFP16.length > 0);
    }

    public HalfFloatArray slidingKeyCacheFP16() {
        return slidingKeyCacheFP16;
    }

    public HalfFloatArray slidingValueCacheFP16() {
        return slidingValueCacheFP16;
    }

    public IntArray slidingBlockTable() {
        return slidingBlockTable;
    }

    public int slidingBlockCfg() {
        return slidingBlockCfg;
    }

    public int slidingBlockStride() {
        return slidingBlockStride;
    }

    public HalfFloatArray[] globalKeyCachesFP16() {
        return globalKeyCachesFP16;
    }

    public HalfFloatArray[] globalValueCachesFP16() {
        return globalValueCachesFP16;
    }

    public IntArray globalBlockTable() {
        return globalBlockTable;
    }

    public int globalBlockCfg() {
        return globalBlockCfg;
    }

    public int globalBlockStride() {
        return globalBlockStride;
    }

    /** Cache arrays and addressing metadata for a sliding-window layer at dense index {@code s}. */
    public LayerSlice sliceForSliding(int slidingLayerIndex) {
        return new LayerSlice(
                slidingKeyCacheFP16,
                slidingValueCacheFP16,
                slidingBlockTable,
                slidingLayerIndex,
                slidingBlockCfg,
                slidingBlockStride);
    }

    /** Cache arrays and addressing metadata for global layer at dense index {@code g}. */
    public LayerSlice sliceForGlobal(int globalLayerIndex) {
        return new LayerSlice(
                globalKeyCachesFP16[globalLayerIndex],
                globalValueCachesFP16[globalLayerIndex],
                globalBlockTable,
                0,
                globalBlockCfg,
                globalBlockStride);
    }

    /** Convenience selector for a layer given whether it is sliding and its dense index. */
    public LayerSlice slice(boolean sliding, int denseIndex) {
        return sliding ? sliceForSliding(denseIndex) : sliceForGlobal(denseIndex);
    }

    public void transferSlidingToDevice(TaskGraph graph) {
        graph.transferToDevice(
                DataTransferMode.FIRST_EXECUTION,
                slidingKeyCacheFP16,
                slidingValueCacheFP16,
                slidingBlockTable);
    }

    public void consumeSlidingFrom(TaskGraph graph, String sourceGraph) {
        graph.consumeFromDevice(
                sourceGraph, slidingKeyCacheFP16, slidingValueCacheFP16, slidingBlockTable);
    }

    public void persistSlidingOnDevice(TaskGraph graph) {
        graph.persistOnDevice(slidingKeyCacheFP16, slidingValueCacheFP16, slidingBlockTable);
    }

    public void transferGlobalBlockTableToDevice(TaskGraph graph) {
        graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, globalBlockTable);
    }

    public void consumeGlobalBlockTableFrom(TaskGraph graph, String sourceGraph) {
        graph.consumeFromDevice(sourceGraph, globalBlockTable);
    }

    public void persistGlobalBlockTableOnDevice(TaskGraph graph) {
        graph.persistOnDevice(globalBlockTable);
    }

    public void transferGlobalLayerToDevice(TaskGraph graph, int globalIndex) {
        graph.transferToDevice(
                DataTransferMode.FIRST_EXECUTION,
                globalKeyCachesFP16[globalIndex],
                globalValueCachesFP16[globalIndex]);
    }

    public void consumeGlobalLayerFrom(TaskGraph graph, String sourceGraph, int globalIndex) {
        graph.consumeFromDevice(
                sourceGraph, globalKeyCachesFP16[globalIndex], globalValueCachesFP16[globalIndex]);
    }

    public void persistGlobalLayerOnDevice(TaskGraph graph, int globalIndex) {
        graph.persistOnDevice(globalKeyCachesFP16[globalIndex], globalValueCachesFP16[globalIndex]);
    }

    /**
     * Binds one per-layer prefill graph's cache inputs: sliding layers consume the shared ring from
     * {@code prevSlidingGraph} (or upload on first execution when {@code null}), while global
     * layers upload their dedicated K/V pair and consume the shared global block table from {@code
     * prevGlobalGraph}.
     */
    public void bindPrefillLayer(
            TaskGraph graph,
            boolean sliding,
            int globalIndex,
            String prevSlidingGraph,
            String prevGlobalGraph) {
        if (sliding) {
            if (prevSlidingGraph == null) {
                transferSlidingToDevice(graph);
            } else {
                consumeSlidingFrom(graph, prevSlidingGraph);
            }
        } else {
            transferGlobalLayerToDevice(graph, globalIndex);
            if (prevGlobalGraph == null) {
                transferGlobalBlockTableToDevice(graph);
            } else {
                consumeGlobalBlockTableFrom(graph, prevGlobalGraph);
            }
        }
    }

    /** Persists the cache buffers written by one per-layer prefill graph on the device. */
    public void persistPrefillLayer(TaskGraph graph, boolean sliding, int globalIndex) {
        if (sliding) {
            persistSlidingOnDevice(graph);
        } else {
            persistGlobalLayerOnDevice(graph, globalIndex);
            persistGlobalBlockTableOnDevice(graph);
        }
    }
}

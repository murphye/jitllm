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
package org.beehive.jitllm.backend.tornado.dflash;

import java.util.Optional;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.speculative.FeatureTapSink;
import org.beehive.jitllm.backend.tornado.speculative.SpeculativeWorkspace;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2Configuration;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2DraftModel;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Per-session device buffers, prefill feature tap sink, and live KV-tracking state for experimental
 * DFlash2 speculative decoding.
 */
public final class DFlash2Workspace implements SpeculativeWorkspace, FeatureTapSink {

    public final DFlash2Configuration config;
    public final DFlash2TornadoWeights weights;
    public final int maxBlock;
    public final int maxDraft;
    public final int draftKvCapacity;
    public final int prefillCaptureRows;

    // ── Prefill target feature capture buffer ─────────────────────────────────
    public final FloatArray prefillFeatures;

    // ── Target parallel verify buffers (B <= maxBlock) ───────────────────────
    /** {@code [0]=pos0, [1]=activeRows, [2]=kvSlot, [3]=0}. */
    public final IntArray verifyInfo;

    public final FloatArray verifyX;
    public final FloatArray verifyXb;
    public final FloatArray verifyQ;
    public final FloatArray verifyK;
    public final FloatArray verifyV;
    public final FloatArray verifyGate;
    public final FloatArray verifyAttSplit;
    public final FloatArray verifyAttnOut;
    public final FloatArray verifyWoOut;
    public final FloatArray verifyHb;
    public final FloatArray verifyW2Out;
    public final HalfFloatArray verifyAct16;
    public final HalfFloatArray verifyHb16;
    public final IntArray verifyXbQuants;
    public final FloatArray verifyXbScales;
    public final IntArray verifyXbSums;
    public final FloatArray verifyFeatures;
    public final FloatArray verifyLogits;
    public final IntArray verifyArgmax;

    // ── Draft KV injection buffers (up to maxBlock rows per launch) ──────────
    /** {@code [0]=startPos, [1]=activeRows, [2]=0, [3]=srcRowOffset}. */
    public final IntArray injectInfo;

    public final HalfFloatArray injectAct16;
    public final IntArray injectQuants;
    public final FloatArray injectScales;
    public final IntArray injectSums;
    public final FloatArray draftEncOut;
    public final HalfFloatArray draftKeyCache;
    public final HalfFloatArray draftValueCache;

    // ── Draft block diffusion + top-k + selector gate buffers ────────────────
    /** {@code [0]=pos0, [1]=blockLen, [2]=validFrom, [3]=0}. */
    public final IntArray draftInfo;

    /** {@code [0]=pos0, [1]=nDraft, [2]=0, [3]=0}. */
    public final IntArray draftLogitInfo;

    public final FloatArray draftX;
    public final FloatArray draftNormed;
    public final FloatArray draftConvOut;
    public final FloatArray draftDyn;
    public final FloatArray draftQ;
    public final FloatArray draftK;
    public final FloatArray draftV;
    public final FloatArray draftAttnOut;
    public final FloatArray draftBranchOut;
    public final FloatArray draftHb;
    public final HalfFloatArray draftAct16;
    public final HalfFloatArray draftHb16;
    public final IntArray draftQuants;
    public final FloatArray draftScales;
    public final IntArray draftSums;
    public final FloatArray draftTopKTileVals;
    public final IntArray draftTopKTileIds;
    public final FloatArray draftTopKVals;
    public final IntArray draftTopKIds;
    public final FloatArray draftSelectorGate;

    /** Pre-decoded raw target embedding row for {@code maskTokenId}, copied into draftX[1..15]. */
    public float[] cachedMaskEmbedding;

    /** Earliest valid context position currently in {@code draftKeyCache} (inclusive). */
    public int draftValidFrom;

    /** Next expected sequence position to inject into {@code draftKeyCache} (exclusive). */
    public int draftInjectedUpTo;

    public DFlash2Workspace(
            DFlash2DraftModel draftModel,
            MuseGlimmerConfiguration targetConfig,
            int prefillBatchSize) {
        this.config = draftModel.configuration();
        this.weights = DFlash2TornadoWeights.fromStandard(draftModel.weights());
        this.maxBlock = config.blockSize();
        this.maxDraft = config.maxDraftTokens();
        this.draftKvCapacity = config.draftKvCapacity();
        this.prefillCaptureRows = Math.max(1, prefillBatchSize);

        int dim = targetConfig.dim();
        int qDim = targetConfig.queryDim();
        int kvDim = targetConfig.kvDim();
        int hidden = targetConfig.hiddenDim();
        int vocab = targetConfig.vocabularySize();
        int encIn = config.encoderInputDim();

        // Prefill feature capture buffer: [prefillBatchSize, encIn].
        this.prefillFeatures = new FloatArray(prefillCaptureRows * encIn);

        // Target verify workspace.
        int maxVerifyActWidth = Math.max(dim, Math.max(qDim, hidden));
        this.verifyInfo = new IntArray(4);
        this.verifyX = new FloatArray(maxBlock * dim);
        this.verifyXb = new FloatArray(maxBlock * dim);
        this.verifyQ = new FloatArray(maxBlock * qDim);
        this.verifyK = new FloatArray(maxBlock * kvDim);
        this.verifyV = new FloatArray(maxBlock * kvDim);
        this.verifyGate = new FloatArray(maxBlock * qDim);
        this.verifyAttSplit =
                new FloatArray(
                        maxBlock
                                * targetConfig.numberOfHeads()
                                * DFlash2Kernels.VERIFY_SPLITS
                                * (targetConfig.headSize() + 2));
        this.verifyAttnOut = new FloatArray(maxBlock * qDim);
        this.verifyWoOut = new FloatArray(maxBlock * dim);
        this.verifyHb = new FloatArray(maxBlock * hidden);
        this.verifyW2Out = new FloatArray(maxBlock * dim);
        this.verifyAct16 = new HalfFloatArray(maxBlock * Math.max(dim, qDim));
        this.verifyHb16 = new HalfFloatArray(maxBlock * hidden);
        this.verifyXbQuants = new IntArray(maxBlock * (maxVerifyActWidth / 4));
        this.verifyXbScales = new FloatArray(maxBlock * (maxVerifyActWidth / 32));
        this.verifyXbSums = new IntArray(maxBlock * (maxVerifyActWidth / 32));
        this.verifyFeatures = new FloatArray(maxBlock * encIn);
        this.verifyLogits = new FloatArray(maxBlock * vocab);
        this.verifyArgmax = new IntArray(maxBlock);

        // Draft KV injection workspace.
        int maxInjectWidth = Math.max(encIn, dim);
        this.injectInfo = new IntArray(4);
        this.injectAct16 = new HalfFloatArray(maxBlock * maxInjectWidth);
        this.injectQuants = new IntArray(maxBlock * (maxInjectWidth / 4));
        this.injectScales = new FloatArray(maxBlock * (maxInjectWidth / 32));
        this.injectSums = new IntArray(maxBlock * (maxInjectWidth / 32));
        this.draftEncOut = new FloatArray(maxBlock * dim);
        this.draftKeyCache =
                new HalfFloatArray(config.blockCount() * draftKvCapacity * config.kvDim());
        this.draftValueCache =
                new HalfFloatArray(config.blockCount() * draftKvCapacity * config.kvDim());

        // Draft block diffusion workspace.
        int dQDim = config.qDim();
        int dKvDim = config.kvDim();
        int dHidden = config.hiddenDim();
        int maxDraftActWidth = Math.max(dim, Math.max(dQDim, dHidden));
        int topK = config.selectorTopK();
        this.draftInfo = new IntArray(4);
        this.draftLogitInfo = new IntArray(4);
        this.draftX = new FloatArray(maxBlock * dim);
        this.draftNormed = new FloatArray(maxBlock * dim);
        this.draftConvOut = new FloatArray(maxBlock * dim);
        this.draftDyn = new FloatArray(maxBlock * config.convProjectedDim());
        this.draftQ = new FloatArray(maxBlock * dQDim);
        this.draftK = new FloatArray(maxBlock * dKvDim);
        this.draftV = new FloatArray(maxBlock * dKvDim);
        this.draftAttnOut = new FloatArray(maxBlock * dQDim);
        this.draftBranchOut = new FloatArray(maxBlock * dim);
        this.draftHb = new FloatArray(maxBlock * dHidden);
        this.draftAct16 = new HalfFloatArray(maxBlock * Math.max(dim, dQDim));
        this.draftHb16 = new HalfFloatArray(maxBlock * dHidden);
        this.draftQuants = new IntArray(maxBlock * (maxDraftActWidth / 4));
        this.draftScales = new FloatArray(maxBlock * (maxDraftActWidth / 32));
        this.draftSums = new IntArray(maxBlock * (maxDraftActWidth / 32));
        this.draftTopKTileVals = new FloatArray(maxDraft * DFlash2Kernels.TOPK_TILES * topK);
        this.draftTopKTileIds = new IntArray(maxDraft * DFlash2Kernels.TOPK_TILES * topK);
        this.draftTopKVals = new FloatArray(maxDraft * topK);
        this.draftTopKIds = new IntArray(maxDraft * topK);
        this.draftSelectorGate = new FloatArray(maxBlock * config.selectorRank());
    }

    public void resetKvTracking() {
        this.draftValidFrom = 0;
        this.draftInjectedUpTo = 0;
    }

    @Override
    public void resetSequenceState() {
        resetKvTracking();
    }

    @Override
    public Optional<FeatureTapSink> featureTap() {
        return Optional.of(this);
    }

    @Override
    public boolean tapsLayer(int layer) {
        return config.targetLayerSlot(layer) >= 0;
    }

    @Override
    public int previousTappedLayer(int layer) {
        int slot = config.targetLayerSlot(layer);
        return slot > 0 ? config.targetLayers()[slot - 1] : -1;
    }

    @Override
    public void emitPrefillTap(
            TaskGraph graph,
            int layer,
            String previousTapGraphId,
            KernelContext context,
            FloatArray xBatch,
            IntArray batchInfo,
            int dim) {
        int tapSlot = config.targetLayerSlot(layer);
        if (tapSlot < 0) {
            return;
        }
        if (tapSlot == 0 || previousTapGraphId == null) {
            graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, prefillFeatures);
        } else {
            graph.consumeFromDevice(previousTapGraphId, prefillFeatures);
        }
        graph.task(
                "dflash_tap",
                DFlash2Kernels::copyLayerFeatures,
                context,
                xBatch,
                prefillFeatures,
                batchInfo,
                dim,
                config.targetLayerCount(),
                tapSlot);
        graph.persistOnDevice(prefillFeatures);
    }

    @Override
    public void registerPrefillTapGrid(
            GridScheduler scheduler, String graphName, int layer, int batchSize, int dim) {
        if (config.targetLayerSlot(layer) < 0) {
            return;
        }
        int elems = batchSize * dim;
        int local = DFlash2Kernels.NORM_LOCAL;
        int global = ((elems + local - 1) / local) * local;
        scheduler.addWorkerGrid(
                graphName + ".dflash_tap", WorkerGridFactory.genericWorker(global, local));
    }

    /**
     * Exact device byte footprint of all per-plan DFlash2 KV cache, feature capture, verification,
     * and drafting workspace buffers (excluding the drafter's weights, which are accounted for
     * separately by {@code DFlash2Loader.describeDeviceFootprint}).
     */
    public static long deviceWorkspaceBytes(
            DFlash2Configuration cfg, MuseGlimmerConfiguration targetCfg, int prefillBatchSize) {
        long maxBlock = cfg.blockSize();
        long maxDraft = cfg.maxDraftTokens();
        long kvCap = cfg.draftKvCapacity();
        long captureRows = Math.max(1, prefillBatchSize);

        long dim = targetCfg.dim();
        long qDim = targetCfg.queryDim();
        long kvDim = targetCfg.kvDim();
        long hidden = targetCfg.hiddenDim();
        long vocab = targetCfg.vocabularySize();
        long encIn = cfg.encoderInputDim();

        long dQDim = cfg.qDim();
        long dKvDim = cfg.kvDim();
        long dHidden = cfg.hiddenDim();
        long topK = cfg.selectorTopK();

        long bytes = 0L;
        // Prefill feature capture buffer: [prefillBatchSize, encIn] FP32.
        bytes += captureRows * encIn * Float.BYTES;

        // Target verify buffers.
        long verifyAttSplit =
                maxBlock
                        * targetCfg.numberOfHeads()
                        * DFlash2Kernels.VERIFY_SPLITS
                        * (targetCfg.headSize() + 2L);
        bytes += 4L * Integer.BYTES; // verifyInfo
        bytes +=
                (maxBlock * (dim * 3L + qDim * 3L + kvDim * 2L + hidden + encIn + vocab)
                                + verifyAttSplit)
                        * Float.BYTES;
        bytes += maxBlock * Integer.BYTES; // verifyArgmax

        // Verify activation staging (conservative max of FP16-fragment vs DP4A-Q8 staging).
        long verifyFragAct = (maxBlock * Math.max(dim, qDim) + maxBlock * hidden) * Short.BYTES;
        long maxVerifyActWidth = Math.max(dim, Math.max(qDim, hidden));
        long verifyDp4aAct =
                maxBlock * dim * Float.BYTES
                        + maxBlock * (maxVerifyActWidth / 4L) * Integer.BYTES
                        + maxBlock * (maxVerifyActWidth / 32L) * (Float.BYTES + Integer.BYTES);
        bytes += Math.max(verifyFragAct, verifyDp4aAct);

        // Draft KV injection + sliding ring KV caches.
        long maxInjectWidth = Math.max(encIn, dim);
        bytes += 4L * Integer.BYTES; // injectInfo
        bytes += maxBlock * dim * Float.BYTES; // draftEncOut
        long injectFragAct = maxBlock * maxInjectWidth * Short.BYTES;
        long injectDp4aAct =
                maxBlock * (maxInjectWidth / 4L) * Integer.BYTES
                        + maxBlock * (maxInjectWidth / 32L) * (Float.BYTES + Integer.BYTES);
        bytes += Math.max(injectFragAct, injectDp4aAct);
        bytes += 2L * cfg.blockCount() * kvCap * dKvDim * Short.BYTES; // draft K + V caches

        // Draft block diffusion + 2-stage top-k + selector gate buffers.
        bytes += 8L * Integer.BYTES; // draftInfo + draftLogitInfo
        bytes +=
                maxBlock
                        * (dim * 4L
                                + cfg.convProjectedDim()
                                + dQDim * 2L
                                + dKvDim * 2L
                                + dHidden
                                + cfg.selectorRank())
                        * Float.BYTES;
        bytes += maxDraft * (DFlash2Kernels.TOPK_TILES + 1L) * topK * (Float.BYTES + Integer.BYTES);
        long draftFragAct = (maxBlock * Math.max(dim, dQDim) + maxBlock * dHidden) * Short.BYTES;
        long maxDraftActWidth = Math.max(dim, Math.max(dQDim, dHidden));
        long draftDp4aAct =
                maxBlock * (maxDraftActWidth / 4L) * Integer.BYTES
                        + maxBlock * (maxDraftActWidth / 32L) * (Float.BYTES + Integer.BYTES);
        bytes += Math.max(draftFragAct, draftDp4aAct);

        return bytes;
    }
}

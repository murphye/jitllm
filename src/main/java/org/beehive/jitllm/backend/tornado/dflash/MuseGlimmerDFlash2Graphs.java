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

import java.util.ArrayList;
import java.util.List;
import org.beehive.jitllm.backend.tornado.kernels.MuseGlimmerKernels;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.layers.PrefillFragments;
import org.beehive.jitllm.backend.tornado.layers.museglimmer.MuseGlimmerLayers;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2Configuration;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.weights.tornado.MuseGlimmerTornadoWeights;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Builds the TornadoVM {@link ImmutableTaskGraph}s appended to Muse Glimmer's batched
 * prefill/decode execution plan when experimental DFlash2 speculative decoding is enabled:
 *
 * <ol>
 *   <li>{@code dflash_verify_act}: embedding upload + unweighted RMSNorm ({@code B <= 16})
 *   <li>{@code dflash_verify_0 ..}: 52 target Muse Glimmer layers grouped into 4 graphs (reusing
 *       target weights and paged FP16 KV caches in place via {@code consumeFromDevice}), capturing
 *       target residual inputs at {@code targetLayers}
 *   <li>{@code dflash_verify_logits}: final norm + Q4_K lm_head + scale/softcap + GPU argmax
 *   <li>{@code dflash_inject_verify}: fuses accepted verify target features into the draft sliding
 *       KV cache
 *   <li>{@code dflash_inject_prefill}: fuses prompt prefill target features into the draft sliding
 *       KV cache (sharing all draft weights/buffers from {@code dflash_inject_verify})
 *   <li>{@code dflash_draft}: 5-layer non-causal DFlash2 block-diffusion drafter + shared target
 *       lm_head + GPU 2-stage top-k + {@code selector_hidden} gate projection in a single launch
 * </ol>
 *
 * <p>On RDNA 4 / HIP devices supporting 32-lane hardware matrix fragments ({@link
 * PrefillFragments#enabled()}), every Q4_K and FP16 projection runs through {@link
 * DFlash2FragmentQ4KKernels} (fused on-the-fly Q4_K super-block decode into LDS + 16x16x16 WMMA
 * with FP16 activations), delivering ~3.5x speedup and lower quantization error against FP32 than
 * Q8_0 activations, with exact lossless speculative parity to the FP16-activation target model.
 * Because non-speculative single-token decode uses Q8_0 DP4A activations, borderline logit ties can
 * occasionally diverge between the two target numeric paths; pass {@code
 * -Djitllm.museglimmer.dflash2.fragments=false} to force the Q8_0 DP4A verification path ({@link
 * DFlash2BatchQ4KKernels}) when strict Q8_0 decode arithmetic is required.
 */
public final class MuseGlimmerDFlash2Graphs {

    private static final System.Logger LOGGER =
            System.getLogger(MuseGlimmerDFlash2Graphs.class.getName());

    private static final String VERIFY_ACT = "dflash_verify_act";
    private static final String VERIFY_LAYER_PREFIX = "dflash_verify_";
    private static final String VERIFY_LOGITS = "dflash_verify_logits";
    private static final String INJECT_VERIFY = "dflash_inject_verify";
    private static final String INJECT_PREFILL = "dflash_inject_prefill";
    private static final String DRAFT_BLOCK = "dflash_draft";

    private static final int VERIFY_LAYERS_PER_GRAPH =
            Math.max(1, Integer.getInteger("jitllm.museglimmer.layersPerGraph", 13));

    private final List<ImmutableTaskGraph> graphs;
    private final int baseIndex;
    private final int verifyActIdx;
    private final int verifyLayerStartIdx;
    private final int verifyLayerCount;
    private final int verifyLogitsIdx;
    private final int injectVerifyIdx;
    private final int injectPrefillIdx;
    private final int draftIdx;
    private final boolean usingFragments;

    private MuseGlimmerDFlash2Graphs(
            List<ImmutableTaskGraph> graphs,
            int baseIndex,
            int verifyLayerCount,
            boolean usingFragments) {
        this.graphs = List.copyOf(graphs);
        this.baseIndex = baseIndex;
        this.verifyActIdx = baseIndex;
        this.verifyLayerStartIdx = baseIndex + 1;
        this.verifyLayerCount = verifyLayerCount;
        this.verifyLogitsIdx = verifyLayerStartIdx + verifyLayerCount;
        this.injectVerifyIdx = verifyLogitsIdx + 1;
        this.injectPrefillIdx = injectVerifyIdx + 1;
        this.draftIdx = injectPrefillIdx + 1;
        this.usingFragments = usingFragments;
    }

    public MuseGlimmerDFlash2Graphs withBaseIndex(int newBaseIndex) {
        return new MuseGlimmerDFlash2Graphs(graphs, newBaseIndex, verifyLayerCount, usingFragments);
    }

    public List<ImmutableTaskGraph> graphs() {
        return graphs;
    }

    public boolean usingFragments() {
        return usingFragments;
    }

    public int firstIdx() {
        return baseIndex;
    }

    public int lastIdx() {
        return draftIdx;
    }

    public int verifyActIdx() {
        return verifyActIdx;
    }

    public int verifyLayerStartIdx() {
        return verifyLayerStartIdx;
    }

    public int verifyLayerCount() {
        return verifyLayerCount;
    }

    public int verifyLogitsIdx() {
        return verifyLogitsIdx;
    }

    public int injectVerifyIdx() {
        return injectVerifyIdx;
    }

    public int injectPrefillIdx() {
        return injectPrefillIdx;
    }

    public int draftIdx() {
        return draftIdx;
    }

    private static boolean canUseFragments(
            MuseGlimmerConfiguration targetCfg, DFlash2Workspace dflash) {
        if ("false".equalsIgnoreCase(System.getProperty("jitllm.museglimmer.dflash2.fragments"))) {
            return false;
        }
        if (!PrefillFragments.enabled()) {
            return false;
        }
        DFlash2Configuration dc = dflash.config;
        if (dflash.maxBlock != DFlash2FragmentQ4KKernels.TILE_M) {
            return false;
        }
        int tn = DFlash2FragmentQ4KKernels.TILE_N;
        return (targetCfg.dim() % 256 == 0)
                && (targetCfg.queryDim() % 256 == 0)
                && (targetCfg.hiddenDim() % 256 == 0)
                && (dc.encoderInputDim() % 256 == 0)
                && (dc.qDim() % 256 == 0)
                && (dc.hiddenDim() % 256 == 0)
                && (targetCfg.dim() % tn == 0)
                && (targetCfg.queryDim() % tn == 0)
                && (targetCfg.kvDim() % tn == 0)
                && (targetCfg.hiddenDim() % tn == 0)
                && (targetCfg.vocabularySize() % tn == 0)
                && (dc.qDim() % tn == 0)
                && (dc.kvDim() % tn == 0)
                && (dc.hiddenDim() % tn == 0)
                && (dc.convProjectedDim() % tn == 0)
                && (dc.selectorRank() % tn == 0);
    }

    /**
     * Builds all DFlash2 TaskGraphs, registers every task's {@link WorkerGrid} in {@code
     * scheduler}, and returns the graph bundle anchored at {@code baseIndex}.
     */
    public static MuseGlimmerDFlash2Graphs build(
            MuseGlimmerState state,
            MuseGlimmerTornadoWeights targetWeights,
            MuseGlimmerConfiguration targetConfig,
            DFlash2Workspace dflash,
            GridScheduler scheduler,
            int baseIndex) {
        boolean useFragments = canUseFragments(targetConfig, dflash);
        LOGGER.log(
                System.Logger.Level.INFO,
                "Building Muse Glimmer DFlash2 graphs with {0} projections (block={1})",
                useFragments ? "fused Q4_K WMMA matrix-fragment" : "DP4A batch",
                dflash.maxBlock);

        KernelContext ctx = new KernelContext();
        List<ImmutableTaskGraph> built = new ArrayList<>();

        // 1. Target verify activation.
        built.add(buildVerifyActivation(ctx, targetConfig, dflash, scheduler));

        // 2. Target verify transformer layers (grouped by VERIFY_LAYERS_PER_GRAPH).
        int nl = targetConfig.numberOfLayers();
        int nGroups = (nl + VERIFY_LAYERS_PER_GRAPH - 1) / VERIFY_LAYERS_PER_GRAPH;
        String lastVerifyGraph = VERIFY_ACT;
        String lastSlidingVerifyGraph = null;
        String lastGlobalBlockTableGraph = null;
        String lastVerifyFeaturesGraph = null;

        for (int g = 0; g < nGroups; g++) {
            int startL = g * VERIFY_LAYERS_PER_GRAPH;
            int endL = Math.min(startL + VERIFY_LAYERS_PER_GRAPH, nl);
            String graphName = VERIFY_LAYER_PREFIX + startL;
            TaskGraph tg = new TaskGraph(graphName);

            boolean hasSliding = hasSliding(targetConfig, startL, endL);
            boolean hasGlobal = hasGlobal(targetConfig, startL, endL);
            boolean hasTap = hasTap(dflash.config, startL, endL);

            tg.consumeFromDevice(lastVerifyGraph, ctx, dflash.verifyX, dflash.verifyInfo);
            tg.consumeFromDevice(
                    GraphNames.batchPrefillLayer(0),
                    targetWeights.freq_cis_realFlat.asFloatArray());
            Object[] scratch = verifyScratch(dflash, useFragments);
            if (g == 0) {
                tg.transferToDevice(DataTransferMode.FIRST_EXECUTION, scratch);
            } else {
                tg.consumeFromDevice(lastVerifyGraph, scratch);
            }

            if (hasTap) {
                if (lastVerifyFeaturesGraph == null) {
                    tg.transferToDevice(DataTransferMode.FIRST_EXECUTION, dflash.verifyFeatures);
                } else {
                    tg.consumeFromDevice(lastVerifyFeaturesGraph, dflash.verifyFeatures);
                }
            }

            var ws = state.workspace;
            if (hasSliding) {
                String src =
                        lastSlidingVerifyGraph != null
                                ? lastSlidingVerifyGraph
                                : GraphNames.batchPrefillLayer(
                                        targetConfig.lastSlidingWindowLayer());
                tg.consumeFromDevice(
                        src,
                        ws.wrapSlidingKeyCacheFP16,
                        ws.wrapSlidingValueCacheFP16,
                        ws.wrapSlidingBlockTable);
            }
            if (hasGlobal) {
                String btSrc =
                        lastGlobalBlockTableGraph != null
                                ? lastGlobalBlockTableGraph
                                : GraphNames.batchPrefillLayer(targetConfig.lastGlobalLayer());
                tg.consumeFromDevice(btSrc, ws.wrapBlockTable);
            }

            for (int l = startL; l < endL; l++) {
                if (!targetConfig.isSlidingWindowLayer(l)) {
                    int gi = targetConfig.globalLayerIndex(l);
                    tg.consumeFromDevice(
                            GraphNames.batchPrefillLayer(l),
                            ws.wrapGlobalKeyCachesFP16[gi],
                            ws.wrapGlobalValueCachesFP16[gi]);
                }
                bindTargetLayerWeights(tg, state, targetWeights, l);
                appendVerifyLayerTasks(
                        tg,
                        graphName,
                        ctx,
                        state,
                        targetWeights,
                        targetConfig,
                        dflash,
                        scheduler,
                        l,
                        useFragments);
            }

            tg.persistOnDevice(dflash.verifyX, dflash.verifyInfo, ctx);
            tg.persistOnDevice(scratch);
            if (hasTap) {
                tg.persistOnDevice(dflash.verifyFeatures);
                lastVerifyFeaturesGraph = graphName;
            }
            if (hasSliding) {
                tg.persistOnDevice(
                        ws.wrapSlidingKeyCacheFP16,
                        ws.wrapSlidingValueCacheFP16,
                        ws.wrapSlidingBlockTable);
                lastSlidingVerifyGraph = graphName;
            }
            if (hasGlobal) {
                tg.persistOnDevice(ws.wrapBlockTable);
                for (int l = startL; l < endL; l++) {
                    if (!targetConfig.isSlidingWindowLayer(l)) {
                        int gi = targetConfig.globalLayerIndex(l);
                        tg.persistOnDevice(
                                ws.wrapGlobalKeyCachesFP16[gi], ws.wrapGlobalValueCachesFP16[gi]);
                    }
                }
                lastGlobalBlockTableGraph = graphName;
            }

            built.add(tg.snapshot());
            lastVerifyGraph = graphName;
        }

        // 3. Target verify logits + scale/cap + GPU argmax.
        built.add(
                buildVerifyLogits(
                        ctx,
                        targetWeights,
                        targetConfig,
                        dflash,
                        lastVerifyGraph,
                        scheduler,
                        useFragments));

        // 4. Draft KV injection from verifyFeatures (owns all draft inject weights + KV cache).
        built.add(
                buildInjectGraph(
                        INJECT_VERIFY,
                        true,
                        ctx,
                        dflash,
                        dflash.verifyFeatures,
                        lastVerifyFeaturesGraph,
                        scheduler,
                        useFragments));

        // 5. Draft KV injection from prefillFeatures (consumes everything from INJECT_VERIFY).
        int[] targetLayers = dflash.config.targetLayers();
        String lastPrefillTapGraph =
                GraphNames.batchPrefillLayer(targetLayers[targetLayers.length - 1]);
        built.add(
                buildInjectGraph(
                        INJECT_PREFILL,
                        false,
                        ctx,
                        dflash,
                        dflash.prefillFeatures,
                        lastPrefillTapGraph,
                        scheduler,
                        useFragments));

        // 6. Draft 5-layer block diffusion + shared target lm_head + top-k + selector_hidden.
        built.add(buildDraftBlock(ctx, targetWeights, dflash, scheduler, useFragments));

        return new MuseGlimmerDFlash2Graphs(built, baseIndex, nGroups, useFragments);
    }

    private static Object[] verifyScratch(DFlash2Workspace d, boolean useFragments) {
        if (useFragments) {
            return new Object[] {
                d.verifyQ,
                d.verifyK,
                d.verifyV,
                d.verifyGate,
                d.verifyAttSplit,
                d.verifyAttnOut,
                d.verifyWoOut,
                d.verifyHb,
                d.verifyW2Out,
                d.verifyAct16,
                d.verifyHb16
            };
        }
        return new Object[] {
            d.verifyXb,
            d.verifyQ,
            d.verifyK,
            d.verifyV,
            d.verifyGate,
            d.verifyAttSplit,
            d.verifyAttnOut,
            d.verifyWoOut,
            d.verifyHb,
            d.verifyW2Out,
            d.verifyXbQuants,
            d.verifyXbScales,
            d.verifyXbSums
        };
    }

    private static boolean hasSliding(MuseGlimmerConfiguration c, int start, int end) {
        for (int l = start; l < end; l++) {
            if (c.isSlidingWindowLayer(l)) {
                return true;
            }
        }
        return false;
    }

    private static boolean hasGlobal(MuseGlimmerConfiguration c, int start, int end) {
        for (int l = start; l < end; l++) {
            if (!c.isSlidingWindowLayer(l)) {
                return true;
            }
        }
        return false;
    }

    private static boolean hasTap(DFlash2Configuration c, int start, int end) {
        for (int l = start; l < end; l++) {
            if (c.targetLayerSlot(l) >= 0) {
                return true;
            }
        }
        return false;
    }

    private static void bindTargetLayerWeights(
            TaskGraph graph,
            MuseGlimmerState state,
            MuseGlimmerTornadoWeights weights,
            int l) {
        Object[] lw = MuseGlimmerLayers.layerWeights(weights, l);
        lw = UnifiedMemoryWeights.consume(graph, state.workspace, lw);
        String source = GraphNames.batchPrefillLayer(l);
        var bindings = state.workspace.weightBindings;
        List<Object> consumed = new ArrayList<>(lw.length);
        List<Object> uploaded = new ArrayList<>();
        for (Object w : lw) {
            (bindings.replaced(w) ? uploaded : consumed).add(w);
        }
        if (!consumed.isEmpty()) {
            graph.consumeFromDevice(source, consumed.toArray());
        }
        if (!uploaded.isEmpty()) {
            graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, uploaded.toArray());
        }
    }

    private static ImmutableTaskGraph buildVerifyActivation(
            KernelContext ctx,
            MuseGlimmerConfiguration targetConfig,
            DFlash2Workspace dflash,
            GridScheduler scheduler) {
        int dim = targetConfig.dim();
        TaskGraph tg = new TaskGraph(VERIFY_ACT);
        tg.transferToDevice(DataTransferMode.FIRST_EXECUTION, ctx);
        tg.transferToDevice(DataTransferMode.EVERY_EXECUTION, dflash.verifyInfo, dflash.verifyX);
        tg.task(
                "embd_norm",
                DFlash2Kernels::normalizeEmbeddingRows,
                ctx,
                dflash.verifyX,
                dflash.verifyInfo,
                dim,
                targetConfig.rmsNormEps());
        tg.persistOnDevice(dflash.verifyX, dflash.verifyInfo, ctx);

        scheduler.addWorkerGrid(
                VERIFY_ACT + ".embd_norm",
                WorkerGridFactory.genericWorker(
                        dflash.maxBlock * DFlash2Kernels.NORM_LOCAL, DFlash2Kernels.NORM_LOCAL));
        return tg.snapshot();
    }

    private static void appendVerifyLayerTasks(
            TaskGraph tg,
            String graphName,
            KernelContext ctx,
            MuseGlimmerState state,
            MuseGlimmerTornadoWeights weights,
            MuseGlimmerConfiguration cfg,
            DFlash2Workspace dflash,
            GridScheduler scheduler,
            int l,
            boolean useFragments) {
        var ws = state.workspace;
        var extra = weights.layers();
        int dim = cfg.dim();
        int qDim = cfg.queryDim();
        int kvDim = cfg.kvDim();
        int hidden = cfg.hiddenDim();
        int heads = cfg.numberOfHeads();
        int kvHeads = cfg.numberOfKeyValueHeads();
        int headSize = cfg.headSize();
        float eps = cfg.rmsNormEps();
        boolean sliding = cfg.isSlidingWindowLayer(l);
        String p = "v" + l + "_";
        String gDot = graphName + ".";
        String gp = gDot + p;

        WorkerGrid normRowsGrid =
                WorkerGridFactory.genericWorker(
                        dflash.maxBlock * DFlash2Kernels.NORM_LOCAL, DFlash2Kernels.NORM_LOCAL);

        int tapSlot = dflash.config.targetLayerSlot(l);
        if (tapSlot >= 0) {
            tg.task(
                    p + "tap",
                    DFlash2Kernels::copyLayerFeatures,
                    ctx,
                    dflash.verifyX,
                    dflash.verifyFeatures,
                    dflash.verifyInfo,
                    dim,
                    dflash.config.targetLayerCount(),
                    tapSlot);
            scheduler.addWorkerGrid(gp + "tap", elemGrid(dflash.maxBlock * dim));
        }

        // Pre-attention RMSNorm + Q, K, V, output gate.
        if (useFragments) {
            tg.task(
                    p + "attn_norm",
                    DFlash2FragmentQ4KKernels::rmsNormRowsToFP16Pad16,
                    ctx,
                    dflash.verifyAct16,
                    dflash.verifyX,
                    weights.rms_att_weightLayered[l].asFloatArray(),
                    dflash.verifyInfo,
                    dim,
                    eps,
                    0);
            scheduler.addWorkerGrid(gp + "attn_norm", normRowsGrid);

            addFragQ4K(tg, scheduler, gDot, p + "q", ctx, dflash.verifyAct16, dflash.verifyQ, weights.wqLayered[l].asByteArray(), dim, qDim);
            addFragQ4K(tg, scheduler, gDot, p + "k", ctx, dflash.verifyAct16, dflash.verifyK, weights.wkLayered[l].asByteArray(), dim, kvDim);
            addFragQ4K(tg, scheduler, gDot, p + "v", ctx, dflash.verifyAct16, dflash.verifyV, weights.wvLayered[l].asByteArray(), dim, kvDim);
            addFragQ4K(tg, scheduler, gDot, p + "gate", ctx, dflash.verifyAct16, dflash.verifyGate, extra.outputGate()[l].asByteArray(), dim, qDim);
        } else {
            tg.task(
                    p + "attn_norm",
                    DFlash2Kernels::rmsNormRows,
                    ctx,
                    dflash.verifyXb,
                    dflash.verifyX,
                    weights.rms_att_weightLayered[l].asFloatArray(),
                    dflash.verifyInfo,
                    dim,
                    eps);
            scheduler.addWorkerGrid(gp + "attn_norm", normRowsGrid);

            tg.task(
                    p + "attn_q8",
                    DFlash2BatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                    ctx,
                    dflash.verifyXb,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyInfo,
                    dim,
                    0);
            scheduler.addWorkerGrid(gp + "attn_q8", quantizeGrid(dflash.maxBlock, dim));

            addBatchQ4K(tg, scheduler, gDot, p + "q", ctx, dflash.verifyXbQuants, dflash.verifyXbScales, dflash.verifyXbSums, dflash.verifyQ, weights.wqLayered[l].asByteArray(), dflash.verifyInfo, dim, qDim);
            addBatchQ4K(tg, scheduler, gDot, p + "k", ctx, dflash.verifyXbQuants, dflash.verifyXbScales, dflash.verifyXbSums, dflash.verifyK, weights.wkLayered[l].asByteArray(), dflash.verifyInfo, dim, kvDim);
            addBatchQ4K(tg, scheduler, gDot, p + "v", ctx, dflash.verifyXbQuants, dflash.verifyXbScales, dflash.verifyXbSums, dflash.verifyV, weights.wvLayered[l].asByteArray(), dflash.verifyInfo, dim, kvDim);
            addBatchQ4K(tg, scheduler, gDot, p + "gate", ctx, dflash.verifyXbQuants, dflash.verifyXbScales, dflash.verifyXbSums, dflash.verifyGate, extra.outputGate()[l].asByteArray(), dflash.verifyInfo, dim, qDim);
        }

        // QK-norm + interleaved RoPE (sliding layers) + write FP16 KV cache.
        HalfFloatArray keyCache;
        HalfFloatArray valueCache;
        IntArray blockTable;
        int cacheLayer;
        int blockCfg;
        int blockStride;
        if (sliding) {
            keyCache = ws.wrapSlidingKeyCacheFP16;
            valueCache = ws.wrapSlidingValueCacheFP16;
            blockTable = ws.wrapSlidingBlockTable;
            cacheLayer = cfg.slidingWindowLayerIndex(l);
            blockCfg = state.slidingKvBlockCfg;
            blockStride = state.slidingKvBlockStride;
        } else {
            int gi = cfg.globalLayerIndex(l);
            keyCache = ws.wrapGlobalKeyCachesFP16[gi];
            valueCache = ws.wrapGlobalValueCachesFP16[gi];
            blockTable = ws.wrapBlockTable;
            cacheLayer = 0;
            blockCfg = state.kvBlockCfg;
            blockStride = state.kvBlockStride;
        }

        tg.task(
                p + "qk_rope",
                MuseGlimmerKernels::normRotateCacheRows,
                ctx,
                dflash.verifyInfo,
                dflash.verifyQ,
                dflash.verifyK,
                dflash.verifyV,
                extra.queryNorm()[l].asFloatArray(),
                extra.keyNorm()[l].asFloatArray(),
                weights.freq_cis_realFlat.asFloatArray(),
                keyCache,
                valueCache,
                heads | (kvHeads << 16),
                headSize,
                0,
                eps,
                sliding ? 1 : 0,
                cacheLayer,
                blockTable,
                blockCfg,
                blockStride);
        scheduler.addWorkerGrid(
                gp + "qk_rope",
                WorkerGridFactory.genericWorker(
                        dflash.maxBlock * (heads + kvHeads) * MuseGlimmerKernels.HEAD_LOCAL,
                        MuseGlimmerKernels.HEAD_LOCAL));

        // Causal split-KV attention + fused gated combine.
        int window = sliding ? cfg.slidingWindow() : Integer.MAX_VALUE;
        tg.task(
                p + "attn",
                DFlash2Kernels::verifyAttentionSplitHead128Window,
                ctx,
                dflash.verifyInfo,
                dflash.verifyQ,
                keyCache,
                valueCache,
                dflash.verifyAttSplit,
                heads,
                headSize,
                kvDim,
                cfg.kvMul(),
                cacheLayer,
                blockTable,
                blockCfg,
                blockStride,
                DFlash2Kernels.VERIFY_SPLITS,
                window);
        scheduler.addWorkerGrid(
                gp + "attn",
                WorkerGridFactory.genericWorker(
                        dflash.maxBlock
                                * heads
                                * DFlash2Kernels.VERIFY_SPLITS
                                * DFlash2Kernels.ATTN_LOCAL,
                        DFlash2Kernels.ATTN_LOCAL));

        tg.task(
                p + "attn_comb",
                DFlash2Kernels::verifyCombineSplitsGated,
                ctx,
                dflash.verifyInfo,
                dflash.verifyAttSplit,
                dflash.verifyGate,
                dflash.verifyAttnOut,
                heads,
                headSize,
                DFlash2Kernels.VERIFY_SPLITS);
        scheduler.addWorkerGrid(
                gp + "attn_comb",
                WorkerGridFactory.genericWorker(
                        dflash.maxBlock * heads * DFlash2Kernels.ATTN_LOCAL,
                        DFlash2Kernels.ATTN_LOCAL));

        // Output projection + post-attention RMSNorm + residual add.
        if (useFragments) {
            tg.task(
                    p + "o_fp16",
                    DFlash2FragmentQ4KKernels::floatRowsToFP16Pad16,
                    ctx,
                    dflash.verifyAttnOut,
                    dflash.verifyAct16,
                    dflash.verifyInfo,
                    qDim,
                    0);
            scheduler.addWorkerGrid(gp + "o_fp16", fp16PairGrid(qDim));

            addFragQ4K(tg, scheduler, gDot, p + "o", ctx, dflash.verifyAct16, dflash.verifyWoOut, weights.woLayered[l].asByteArray(), qDim, dim);
        } else {
            tg.task(
                    p + "o_q8",
                    DFlash2BatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                    ctx,
                    dflash.verifyAttnOut,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyInfo,
                    qDim,
                    0);
            scheduler.addWorkerGrid(gp + "o_q8", quantizeGrid(dflash.maxBlock, qDim));

            addBatchQ4K(tg, scheduler, gDot, p + "o", ctx, dflash.verifyXbQuants, dflash.verifyXbScales, dflash.verifyXbSums, dflash.verifyWoOut, weights.woLayered[l].asByteArray(), dflash.verifyInfo, qDim, dim);
        }

        tg.task(
                p + "attn_post",
                MuseGlimmerKernels::normalizeBranchRows,
                ctx,
                dflash.verifyInfo,
                dflash.verifyWoOut,
                dflash.verifyX,
                extra.postAttentionNorm()[l].asFloatArray(),
                dim,
                MuseGlimmerConfiguration.POST_NORM_EPS,
                1);
        scheduler.addWorkerGrid(gp + "attn_post", normRowsGrid);

        // Pre-FFN RMSNorm + SwiGLU FFN + post-FFN RMSNorm + residual add.
        if (useFragments) {
            tg.task(
                    p + "ffn_norm",
                    DFlash2FragmentQ4KKernels::rmsNormRowsToFP16Pad16,
                    ctx,
                    dflash.verifyAct16,
                    dflash.verifyX,
                    weights.rms_ffn_weightLayered[l].asFloatArray(),
                    dflash.verifyInfo,
                    dim,
                    eps,
                    0);
            scheduler.addWorkerGrid(gp + "ffn_norm", normRowsGrid);

            addFragQ4K(tg, scheduler, gDot, p + "w1", ctx, dflash.verifyAct16, dflash.verifyHb, weights.w1Layered[l].asByteArray(), dim, hidden);

            tg.task(
                    p + "w3_swiglu",
                    DFlash2FragmentQ4KKernels::gemm16Q4KSwiGLUToFP16,
                    ctx,
                    dflash.verifyAct16,
                    dflash.verifyHb,
                    dflash.verifyHb16,
                    weights.w3Layered[l].asByteArray(),
                    dflash.verifyInfo,
                    dim,
                    hidden);
            scheduler.addWorkerGrid(gp + "w3_swiglu", fragGrid(hidden));

            addFragQ4K(tg, scheduler, gDot, p + "w2", ctx, dflash.verifyHb16, dflash.verifyW2Out, weights.w2Layered[l].asByteArray(), hidden, dim);
        } else {
            tg.task(
                    p + "ffn_norm",
                    DFlash2Kernels::rmsNormRows,
                    ctx,
                    dflash.verifyXb,
                    dflash.verifyX,
                    weights.rms_ffn_weightLayered[l].asFloatArray(),
                    dflash.verifyInfo,
                    dim,
                    eps);
            scheduler.addWorkerGrid(gp + "ffn_norm", normRowsGrid);

            tg.task(
                    p + "ffn_q8",
                    DFlash2BatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                    ctx,
                    dflash.verifyXb,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyInfo,
                    dim,
                    0);
            scheduler.addWorkerGrid(gp + "ffn_q8", quantizeGrid(dflash.maxBlock, dim));

            addBatchQ4K(tg, scheduler, gDot, p + "w1", ctx, dflash.verifyXbQuants, dflash.verifyXbScales, dflash.verifyXbSums, dflash.verifyHb, weights.w1Layered[l].asByteArray(), dflash.verifyInfo, dim, hidden);

            tg.task(
                    p + "w3_swiglu",
                    DFlash2BatchQ4KKernels::matrixVectorBatchSwiGLUQ4_KDP4A,
                    ctx,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyHb,
                    weights.w3Layered[l].asByteArray(),
                    dflash.verifyInfo,
                    dim,
                    hidden);
            scheduler.addWorkerGrid(gp + "w3_swiglu", waveGrid(hidden));

            tg.task(
                    p + "w2_q8",
                    DFlash2BatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                    ctx,
                    dflash.verifyHb,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyInfo,
                    hidden,
                    0);
            scheduler.addWorkerGrid(gp + "w2_q8", quantizeGrid(dflash.maxBlock, hidden));

            addBatchQ4K(tg, scheduler, gDot, p + "w2", ctx, dflash.verifyXbQuants, dflash.verifyXbScales, dflash.verifyXbSums, dflash.verifyW2Out, weights.w2Layered[l].asByteArray(), dflash.verifyInfo, hidden, dim);
        }

        tg.task(
                p + "ffn_post",
                MuseGlimmerKernels::normalizeBranchRows,
                ctx,
                dflash.verifyInfo,
                dflash.verifyW2Out,
                dflash.verifyX,
                extra.postFeedForwardNorm()[l].asFloatArray(),
                dim,
                MuseGlimmerConfiguration.POST_NORM_EPS,
                1);
        scheduler.addWorkerGrid(gp + "ffn_post", normRowsGrid);
    }

    private static ImmutableTaskGraph buildVerifyLogits(
            KernelContext ctx,
            MuseGlimmerTornadoWeights targetWeights,
            MuseGlimmerConfiguration targetConfig,
            DFlash2Workspace dflash,
            String lastVerifyGraph,
            GridScheduler scheduler,
            boolean useFragments) {
        int dim = targetConfig.dim();
        int vocab = targetConfig.vocabularySize();
        TaskGraph tg = new TaskGraph(VERIFY_LOGITS);

        if (useFragments) {
            tg.consumeFromDevice(
                    lastVerifyGraph, ctx, dflash.verifyX, dflash.verifyInfo, dflash.verifyAct16);
        } else {
            tg.consumeFromDevice(
                    lastVerifyGraph,
                    ctx,
                    dflash.verifyX,
                    dflash.verifyInfo,
                    dflash.verifyXb,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums);
        }
        // Share the 756 MB target lm_head already uploaded by the decode logits graph.
        tg.consumeFromDevice(GraphNames.LOGITS, targetWeights.wclsByteArray.asByteArray());
        // Final RMS norm weight is 26 KB; bind its FloatArray directly.
        tg.transferToDevice(
                DataTransferMode.FIRST_EXECUTION,
                targetWeights.rms_final_weight_as_floatArray.asFloatArray(),
                dflash.verifyLogits,
                dflash.verifyArgmax);

        String gp = VERIFY_LOGITS + ".";
        if (useFragments) {
            tg.task(
                    "final_norm",
                    DFlash2FragmentQ4KKernels::rmsNormRowsToFP16Pad16,
                    ctx,
                    dflash.verifyAct16,
                    dflash.verifyX,
                    targetWeights.rms_final_weight_as_floatArray.asFloatArray(),
                    dflash.verifyInfo,
                    dim,
                    targetConfig.rmsNormEps(),
                    0);
            addFragQ4K(
                    tg,
                    scheduler,
                    gp,
                    "lm_head",
                    ctx,
                    dflash.verifyAct16,
                    dflash.verifyLogits,
                    targetWeights.wclsByteArray.asByteArray(),
                    dim,
                    vocab);
        } else {
            tg.task(
                    "final_norm",
                    DFlash2Kernels::rmsNormRows,
                    ctx,
                    dflash.verifyXb,
                    dflash.verifyX,
                    targetWeights.rms_final_weight_as_floatArray.asFloatArray(),
                    dflash.verifyInfo,
                    dim,
                    targetConfig.rmsNormEps());
            tg.task(
                    "lm_q8",
                    DFlash2BatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                    ctx,
                    dflash.verifyXb,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyInfo,
                    dim,
                    0);
            tg.task(
                    "lm_head",
                    DFlash2BatchQ4KKernels::matrixVectorBatchQ4_KDP4A,
                    ctx,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyLogits,
                    targetWeights.wclsByteArray.asByteArray(),
                    dflash.verifyInfo,
                    dim,
                    vocab);
            scheduler.addWorkerGrid(gp + "lm_q8", quantizeGrid(dflash.maxBlock, dim));
            scheduler.addWorkerGrid(gp + "lm_head", waveGrid(vocab));
        }

        tg.task(
                "scale_cap",
                DFlash2Kernels::scaleAndCapLogitsRows,
                ctx,
                dflash.verifyLogits,
                dflash.verifyInfo,
                targetConfig.logitScale(),
                targetConfig.finalLogitSoftcapping(),
                vocab);
        tg.task(
                "argmax",
                DFlash2Kernels::argmaxRows,
                ctx,
                dflash.verifyLogits,
                dflash.verifyArgmax,
                dflash.verifyInfo,
                vocab);

        tg.persistOnDevice(dflash.verifyLogits);
        tg.transferToHost(DataTransferMode.EVERY_EXECUTION, dflash.verifyArgmax);

        scheduler.addWorkerGrid(
                gp + "final_norm",
                WorkerGridFactory.genericWorker(
                        dflash.maxBlock * DFlash2Kernels.NORM_LOCAL, DFlash2Kernels.NORM_LOCAL));
        scheduler.addWorkerGrid(gp + "scale_cap", elemGrid(dflash.maxBlock * vocab));
        scheduler.addWorkerGrid(
                gp + "argmax",
                WorkerGridFactory.genericWorker(
                        dflash.maxBlock * DFlash2Kernels.NORM_LOCAL, DFlash2Kernels.NORM_LOCAL));
        return tg.snapshot();
    }

    private static ImmutableTaskGraph buildInjectGraph(
            String graphName,
            boolean ownsDraftResources,
            KernelContext ctx,
            DFlash2Workspace dflash,
            FloatArray featuresSrc,
            String featuresProducer,
            GridScheduler scheduler,
            boolean useFragments) {
        DFlash2Configuration cfg = dflash.config;
        DFlash2TornadoWeights dw = dflash.weights;
        int dim = cfg.dim();
        int encIn = cfg.encoderInputDim();
        int kvDim = cfg.kvDim();
        int kvHeads = cfg.kvHeads();
        int headSize = cfg.headSize();
        float eps = cfg.rmsNormEps();
        int nl = cfg.blockCount();

        TaskGraph tg = new TaskGraph(graphName);
        tg.transferToDevice(DataTransferMode.EVERY_EXECUTION, dflash.injectInfo);
        tg.consumeFromDevice(featuresProducer, featuresSrc);

        Object[] sharedInjectResources = draftInjectResources(dflash, useFragments);
        if (ownsDraftResources) {
            tg.consumeFromDevice(VERIFY_ACT, ctx);
            tg.transferToDevice(DataTransferMode.FIRST_EXECUTION, sharedInjectResources);
        } else {
            tg.consumeFromDevice(INJECT_VERIFY, ctx);
            tg.consumeFromDevice(INJECT_VERIFY, sharedInjectResources);
        }

        String gp = graphName + ".";
        WorkerGrid normRowsGrid =
                WorkerGridFactory.genericWorker(
                        dflash.maxBlock * DFlash2Kernels.NORM_LOCAL, DFlash2Kernels.NORM_LOCAL);
        if (useFragments) {
            tg.task(
                    "fc_fp16",
                    DFlash2FragmentQ4KKernels::floatRowsToFP16Pad16DynamicOffset,
                    ctx,
                    featuresSrc,
                    dflash.injectAct16,
                    dflash.injectInfo,
                    encIn);
            scheduler.addWorkerGrid(gp + "fc_fp16", fp16PairGrid(encIn));

            addFragQ4K(tg, scheduler, gp, "fc", ctx, dflash.injectAct16, dflash.draftEncOut, dw.fc, encIn, dim);

            tg.task(
                    "enc_norm",
                    DFlash2FragmentQ4KKernels::rmsNormRowsToFP16Pad16,
                    ctx,
                    dflash.injectAct16,
                    dflash.draftEncOut,
                    dw.encOutputNorm,
                    dflash.injectInfo,
                    dim,
                    eps,
                    0);
            scheduler.addWorkerGrid(gp + "enc_norm", normRowsGrid);
        } else {
            tg.task(
                    "fc_q8",
                    DFlash2BatchQ4KKernels::quantizeActivationQ8BlocksBatchDynamicOffset,
                    ctx,
                    featuresSrc,
                    dflash.injectQuants,
                    dflash.injectScales,
                    dflash.injectSums,
                    dflash.injectInfo,
                    encIn);
            scheduler.addWorkerGrid(gp + "fc_q8", quantizeGrid(dflash.maxBlock, encIn));

            tg.task(
                    "fc",
                    DFlash2BatchQ4KKernels::matrixVectorBatchQ4_KDP4A,
                    ctx,
                    dflash.injectQuants,
                    dflash.injectScales,
                    dflash.injectSums,
                    dflash.draftEncOut,
                    dw.fc,
                    dflash.injectInfo,
                    encIn,
                    dim);
            scheduler.addWorkerGrid(gp + "fc", waveGrid(dim));

            tg.task(
                    "enc_norm",
                    DFlash2Kernels::rmsNormRows,
                    ctx,
                    dflash.draftEncOut,
                    dflash.draftEncOut,
                    dw.encOutputNorm,
                    dflash.injectInfo,
                    dim,
                    eps);
            scheduler.addWorkerGrid(gp + "enc_norm", normRowsGrid);

            tg.task(
                    "kv_q8",
                    DFlash2BatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                    ctx,
                    dflash.draftEncOut,
                    dflash.injectQuants,
                    dflash.injectScales,
                    dflash.injectSums,
                    dflash.injectInfo,
                    dim,
                    0);
            scheduler.addWorkerGrid(gp + "kv_q8", quantizeGrid(dflash.maxBlock, dim));
        }

        WorkerGrid ropeGrid =
                WorkerGridFactory.genericWorker(
                        dflash.maxBlock * kvHeads * DFlash2Kernels.HEAD_LOCAL,
                        DFlash2Kernels.HEAD_LOCAL);
        for (int l = 0; l < nl; l++) {
            var lw = dw.layers[l];
            String lp = "l" + l + "_";
            if (useFragments) {
                addFragQ4K(tg, scheduler, gp, lp + "k", ctx, dflash.injectAct16, dflash.draftK, lw.wk(), dim, kvDim);
                addFragQ4K(tg, scheduler, gp, lp + "v", ctx, dflash.injectAct16, dflash.draftV, lw.wv(), dim, kvDim);
            } else {
                addBatchQ4K(tg, scheduler, gp, lp + "k", ctx, dflash.injectQuants, dflash.injectScales, dflash.injectSums, dflash.draftK, lw.wk(), dflash.injectInfo, dim, kvDim);
                addBatchQ4K(tg, scheduler, gp, lp + "v", ctx, dflash.injectQuants, dflash.injectScales, dflash.injectSums, dflash.draftV, lw.wv(), dflash.injectInfo, dim, kvDim);
            }

            tg.task(
                    lp + "rope_kv",
                    DFlash2Kernels::draftInjectNormRopeKv,
                    ctx,
                    dflash.injectInfo,
                    dflash.draftK,
                    dflash.draftV,
                    lw.attnKNorm(),
                    dw.ropeInvFreq,
                    dflash.draftKeyCache,
                    dflash.draftValueCache,
                    kvHeads,
                    headSize,
                    eps,
                    l,
                    dflash.draftKvCapacity);
            scheduler.addWorkerGrid(gp + lp + "rope_kv", ropeGrid);
        }

        if (ownsDraftResources) {
            tg.persistOnDevice(ctx);
            tg.persistOnDevice(sharedInjectResources);
        } else {
            tg.persistOnDevice(dflash.draftKeyCache, dflash.draftValueCache);
        }
        return tg.snapshot();
    }

    private static Object[] draftInjectResources(DFlash2Workspace d, boolean useFragments) {
        int nl = d.config.blockCount();
        List<Object> list = new ArrayList<>(12 + nl * 3);
        list.add(d.weights.fc);
        list.add(d.weights.encOutputNorm);
        list.add(d.weights.ropeInvFreq);
        if (useFragments) {
            list.add(d.injectAct16);
        } else {
            list.add(d.injectQuants);
            list.add(d.injectScales);
            list.add(d.injectSums);
        }
        list.add(d.draftEncOut);
        list.add(d.draftK);
        list.add(d.draftV);
        list.add(d.draftKeyCache);
        list.add(d.draftValueCache);
        for (int l = 0; l < nl; l++) {
            var lw = d.weights.layers[l];
            list.add(lw.wk());
            list.add(lw.wv());
            list.add(lw.attnKNorm());
        }
        return list.toArray();
    }

    private static ImmutableTaskGraph buildDraftBlock(
            KernelContext ctx,
            MuseGlimmerTornadoWeights targetWeights,
            DFlash2Workspace dflash,
            GridScheduler scheduler,
            boolean useFragments) {
        DFlash2Configuration cfg = dflash.config;
        DFlash2TornadoWeights dw = dflash.weights;
        int dim = cfg.dim();
        int qDim = cfg.qDim();
        int kvDim = cfg.kvDim();
        int heads = cfg.heads();
        int kvHeads = cfg.kvHeads();
        int headSize = cfg.headSize();
        int hidden = cfg.hiddenDim();
        int convKernel = cfg.convKernelSize();
        int convGroup = cfg.convGroupSize();
        int convProjDim = cfg.convProjectedDim();
        int vocab = cfg.vocabSize();
        int topK = cfg.selectorTopK();
        int rank = cfg.selectorRank();
        float eps = cfg.rmsNormEps();
        int nl = cfg.blockCount();

        TaskGraph tg = new TaskGraph(DRAFT_BLOCK);
        tg.transferToDevice(
                DataTransferMode.EVERY_EXECUTION,
                dflash.draftInfo,
                dflash.draftLogitInfo,
                dflash.draftX);

        // Consume shared draft KV cache + K/V weights from INJECT_VERIFY.
        List<Object> fromInject = new ArrayList<>(6 + nl * 3);
        fromInject.add(ctx);
        fromInject.add(dflash.draftKeyCache);
        fromInject.add(dflash.draftValueCache);
        fromInject.add(dw.ropeInvFreq);
        fromInject.add(dflash.draftK);
        fromInject.add(dflash.draftV);
        for (int l = 0; l < nl; l++) {
            var lw = dw.layers[l];
            fromInject.add(lw.wk());
            fromInject.add(lw.wv());
            fromInject.add(lw.attnKNorm());
        }
        tg.consumeFromDevice(INJECT_VERIFY, fromInject.toArray());

        // Share target lm_head from LOGITS and logits scratch buffer from VERIFY_LOGITS.
        tg.consumeFromDevice(GraphNames.LOGITS, targetWeights.wclsByteArray.asByteArray());
        tg.consumeFromDevice(VERIFY_LOGITS, dflash.verifyLogits);

        // Upload remaining draft weights & scratch buffers once.
        List<Object> ownFirst = new ArrayList<>(24 + nl * 12);
        ownFirst.add(dw.outputNorm);
        ownFirst.add(dw.selectorHidden);
        ownFirst.add(dflash.draftNormed);
        ownFirst.add(dflash.draftConvOut);
        ownFirst.add(dflash.draftDyn);
        ownFirst.add(dflash.draftQ);
        ownFirst.add(dflash.draftAttnOut);
        ownFirst.add(dflash.draftBranchOut);
        ownFirst.add(dflash.draftHb);
        if (useFragments) {
            ownFirst.add(dflash.draftAct16);
            ownFirst.add(dflash.draftHb16);
        } else {
            ownFirst.add(dflash.draftQuants);
            ownFirst.add(dflash.draftScales);
            ownFirst.add(dflash.draftSums);
        }
        ownFirst.add(dflash.draftTopKTileVals);
        ownFirst.add(dflash.draftTopKTileIds);
        ownFirst.add(dflash.draftTopKVals);
        ownFirst.add(dflash.draftTopKIds);
        ownFirst.add(dflash.draftSelectorGate);
        for (int l = 0; l < nl; l++) {
            var lw = dw.layers[l];
            ownFirst.add(lw.attnNorm());
            ownFirst.add(lw.attnConvBase());
            ownFirst.add(lw.attnConvProj());
            ownFirst.add(lw.wq());
            ownFirst.add(lw.wo());
            ownFirst.add(lw.attnQNorm());
            ownFirst.add(lw.ffnNorm());
            ownFirst.add(lw.ffnConvBase());
            ownFirst.add(lw.ffnConvProj());
            ownFirst.add(lw.w1());
            ownFirst.add(lw.w2());
            ownFirst.add(lw.w3());
        }
        tg.transferToDevice(DataTransferMode.FIRST_EXECUTION, ownFirst.toArray());

        String gp = DRAFT_BLOCK + ".";
        WorkerGrid normRowsGrid =
                WorkerGridFactory.genericWorker(
                        dflash.maxBlock * DFlash2Kernels.NORM_LOCAL, DFlash2Kernels.NORM_LOCAL);
        WorkerGrid blockElemGrid = elemGrid(dflash.maxBlock * dim);
        WorkerGrid qkRopeGrid =
                WorkerGridFactory.genericWorker(
                        dflash.maxBlock * (heads + kvHeads) * DFlash2Kernels.HEAD_LOCAL,
                        DFlash2Kernels.HEAD_LOCAL);
        WorkerGrid attnGrid =
                WorkerGridFactory.genericWorker(
                        dflash.maxBlock * heads * DFlash2Kernels.ATTN_LOCAL,
                        DFlash2Kernels.ATTN_LOCAL);

        for (int l = 0; l < nl; l++) {
            var lw = dw.layers[l];
            String p = "d" + l + "_";
            String tgp = gp + p;

            // Pre-attention RMSNorm + dynamic conv proj + conv(side = 0).
            tg.task(
                    p + "attn_norm",
                    DFlash2Kernels::rmsNormRows,
                    ctx,
                    dflash.draftNormed,
                    dflash.draftX,
                    lw.attnNorm(),
                    dflash.draftInfo,
                    dim,
                    eps);
            scheduler.addWorkerGrid(tgp + "attn_norm", normRowsGrid);

            if (useFragments) {
                tg.task(
                        p + "attn_cproj_fp16",
                        DFlash2FragmentQ4KKernels::floatRowsToFP16Pad16,
                        ctx,
                        dflash.draftNormed,
                        dflash.draftAct16,
                        dflash.draftInfo,
                        dim,
                        0);
                scheduler.addWorkerGrid(tgp + "attn_cproj_fp16", fp16PairGrid(dim));

                addFragFP16(tg, scheduler, gp, p + "attn_cproj", ctx, dflash.draftAct16, dflash.draftDyn, lw.attnConvProj(), dim, convProjDim);
            } else {
                tg.task(
                        p + "attn_cproj",
                        DFlash2BatchQ4KKernels::matrixVectorBatchFP16,
                        ctx,
                        dflash.draftNormed,
                        dflash.draftDyn,
                        lw.attnConvProj(),
                        dflash.draftInfo,
                        dim,
                        convProjDim,
                        0);
                scheduler.addWorkerGrid(tgp + "attn_cproj", waveGrid(convProjDim));
            }

            tg.task(
                    p + "attn_c0",
                    DFlash2Kernels::dflash2Conv,
                    ctx,
                    dflash.draftNormed,
                    dflash.draftDyn,
                    lw.attnConvBase(),
                    dflash.draftConvOut,
                    dflash.draftInfo,
                    dim,
                    convKernel,
                    convGroup,
                    0);
            scheduler.addWorkerGrid(tgp + "attn_c0", blockElemGrid);

            // Q, K, V projections + QK-norm + NeoX RoPE.
            if (useFragments) {
                tg.task(
                        p + "qkv_fp16",
                        DFlash2FragmentQ4KKernels::floatRowsToFP16Pad16,
                        ctx,
                        dflash.draftConvOut,
                        dflash.draftAct16,
                        dflash.draftInfo,
                        dim,
                        0);
                scheduler.addWorkerGrid(tgp + "qkv_fp16", fp16PairGrid(dim));

                addFragQ4K(tg, scheduler, gp, p + "q", ctx, dflash.draftAct16, dflash.draftQ, lw.wq(), dim, qDim);
                addFragQ4K(tg, scheduler, gp, p + "k", ctx, dflash.draftAct16, dflash.draftK, lw.wk(), dim, kvDim);
                addFragQ4K(tg, scheduler, gp, p + "v", ctx, dflash.draftAct16, dflash.draftV, lw.wv(), dim, kvDim);
            } else {
                tg.task(
                        p + "qkv_q8",
                        DFlash2BatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                        ctx,
                        dflash.draftConvOut,
                        dflash.draftQuants,
                        dflash.draftScales,
                        dflash.draftSums,
                        dflash.draftInfo,
                        dim,
                        0);
                scheduler.addWorkerGrid(tgp + "qkv_q8", quantizeGrid(dflash.maxBlock, dim));

                addBatchQ4K(tg, scheduler, gp, p + "q", ctx, dflash.draftQuants, dflash.draftScales, dflash.draftSums, dflash.draftQ, lw.wq(), dflash.draftInfo, dim, qDim);
                addBatchQ4K(tg, scheduler, gp, p + "k", ctx, dflash.draftQuants, dflash.draftScales, dflash.draftSums, dflash.draftK, lw.wk(), dflash.draftInfo, dim, kvDim);
                addBatchQ4K(tg, scheduler, gp, p + "v", ctx, dflash.draftQuants, dflash.draftScales, dflash.draftSums, dflash.draftV, lw.wv(), dflash.draftInfo, dim, kvDim);
            }

            tg.task(
                    p + "qk_rope",
                    DFlash2Kernels::draftBlockNormRopeNeox,
                    ctx,
                    dflash.draftInfo,
                    dflash.draftQ,
                    dflash.draftK,
                    lw.attnQNorm(),
                    lw.attnKNorm(),
                    dw.ropeInvFreq,
                    heads | (kvHeads << 16),
                    headSize,
                    eps);
            scheduler.addWorkerGrid(tgp + "qk_rope", qkRopeGrid);

            // Non-causal attention over [sliding context KV union block KV].
            tg.task(
                    p + "attn",
                    DFlash2Kernels::draftNonCausalAttention,
                    ctx,
                    dflash.draftInfo,
                    dflash.draftQ,
                    dflash.draftK,
                    dflash.draftV,
                    dflash.draftKeyCache,
                    dflash.draftValueCache,
                    dflash.draftAttnOut,
                    heads,
                    headSize,
                    kvDim,
                    cfg.kvMul(),
                    l,
                    dflash.draftKvCapacity,
                    cfg.slidingWindow());
            scheduler.addWorkerGrid(tgp + "attn", attnGrid);

            // wo + post-attn conv(side = 1) + residual.
            if (useFragments) {
                tg.task(
                        p + "o_fp16",
                        DFlash2FragmentQ4KKernels::floatRowsToFP16Pad16,
                        ctx,
                        dflash.draftAttnOut,
                        dflash.draftAct16,
                        dflash.draftInfo,
                        qDim,
                        0);
                scheduler.addWorkerGrid(tgp + "o_fp16", fp16PairGrid(qDim));

                addFragQ4K(tg, scheduler, gp, p + "o", ctx, dflash.draftAct16, dflash.draftBranchOut, lw.wo(), qDim, dim);
            } else {
                tg.task(
                        p + "o_q8",
                        DFlash2BatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                        ctx,
                        dflash.draftAttnOut,
                        dflash.draftQuants,
                        dflash.draftScales,
                        dflash.draftSums,
                        dflash.draftInfo,
                        qDim,
                        0);
                scheduler.addWorkerGrid(tgp + "o_q8", quantizeGrid(dflash.maxBlock, qDim));

                addBatchQ4K(tg, scheduler, gp, p + "o", ctx, dflash.draftQuants, dflash.draftScales, dflash.draftSums, dflash.draftBranchOut, lw.wo(), dflash.draftInfo, qDim, dim);
            }

            tg.task(
                    p + "attn_c1",
                    DFlash2Kernels::dflash2Conv,
                    ctx,
                    dflash.draftBranchOut,
                    dflash.draftDyn,
                    lw.attnConvBase(),
                    dflash.draftConvOut,
                    dflash.draftInfo,
                    dim,
                    convKernel,
                    convGroup,
                    1);
            scheduler.addWorkerGrid(tgp + "attn_c1", blockElemGrid);

            tg.task(
                    p + "attn_res",
                    DFlash2Kernels::residualAddRows,
                    ctx,
                    dflash.draftX,
                    dflash.draftConvOut,
                    dflash.draftInfo,
                    dim);
            scheduler.addWorkerGrid(tgp + "attn_res", blockElemGrid);

            // Pre-FFN RMSNorm + dynamic conv proj + conv(side = 0).
            tg.task(
                    p + "ffn_norm",
                    DFlash2Kernels::rmsNormRows,
                    ctx,
                    dflash.draftNormed,
                    dflash.draftX,
                    lw.ffnNorm(),
                    dflash.draftInfo,
                    dim,
                    eps);
            scheduler.addWorkerGrid(tgp + "ffn_norm", normRowsGrid);

            if (useFragments) {
                tg.task(
                        p + "ffn_cproj_fp16",
                        DFlash2FragmentQ4KKernels::floatRowsToFP16Pad16,
                        ctx,
                        dflash.draftNormed,
                        dflash.draftAct16,
                        dflash.draftInfo,
                        dim,
                        0);
                scheduler.addWorkerGrid(tgp + "ffn_cproj_fp16", fp16PairGrid(dim));

                addFragFP16(tg, scheduler, gp, p + "ffn_cproj", ctx, dflash.draftAct16, dflash.draftDyn, lw.ffnConvProj(), dim, convProjDim);
            } else {
                tg.task(
                        p + "ffn_cproj",
                        DFlash2BatchQ4KKernels::matrixVectorBatchFP16,
                        ctx,
                        dflash.draftNormed,
                        dflash.draftDyn,
                        lw.ffnConvProj(),
                        dflash.draftInfo,
                        dim,
                        convProjDim,
                        0);
                scheduler.addWorkerGrid(tgp + "ffn_cproj", waveGrid(convProjDim));
            }

            tg.task(
                    p + "ffn_c0",
                    DFlash2Kernels::dflash2Conv,
                    ctx,
                    dflash.draftNormed,
                    dflash.draftDyn,
                    lw.ffnConvBase(),
                    dflash.draftConvOut,
                    dflash.draftInfo,
                    dim,
                    convKernel,
                    convGroup,
                    0);
            scheduler.addWorkerGrid(tgp + "ffn_c0", blockElemGrid);

            // SwiGLU FFN + post-FFN conv(side = 1) + residual.
            if (useFragments) {
                tg.task(
                        p + "ffn_fp16",
                        DFlash2FragmentQ4KKernels::floatRowsToFP16Pad16,
                        ctx,
                        dflash.draftConvOut,
                        dflash.draftAct16,
                        dflash.draftInfo,
                        dim,
                        0);
                scheduler.addWorkerGrid(tgp + "ffn_fp16", fp16PairGrid(dim));

                addFragQ4K(tg, scheduler, gp, p + "w1", ctx, dflash.draftAct16, dflash.draftHb, lw.w1(), dim, hidden);

                tg.task(
                        p + "w3_swiglu",
                        DFlash2FragmentQ4KKernels::gemm16Q4KSwiGLUToFP16,
                        ctx,
                        dflash.draftAct16,
                        dflash.draftHb,
                        dflash.draftHb16,
                        lw.w3(),
                        dflash.draftInfo,
                        dim,
                        hidden);
                scheduler.addWorkerGrid(tgp + "w3_swiglu", fragGrid(hidden));

                addFragQ4K(tg, scheduler, gp, p + "w2", ctx, dflash.draftHb16, dflash.draftBranchOut, lw.w2(), hidden, dim);
            } else {
                tg.task(
                        p + "ffn_q8",
                        DFlash2BatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                        ctx,
                        dflash.draftConvOut,
                        dflash.draftQuants,
                        dflash.draftScales,
                        dflash.draftSums,
                        dflash.draftInfo,
                        dim,
                        0);
                scheduler.addWorkerGrid(tgp + "ffn_q8", quantizeGrid(dflash.maxBlock, dim));

                addBatchQ4K(tg, scheduler, gp, p + "w1", ctx, dflash.draftQuants, dflash.draftScales, dflash.draftSums, dflash.draftHb, lw.w1(), dflash.draftInfo, dim, hidden);

                tg.task(
                        p + "w3_swiglu",
                        DFlash2BatchQ4KKernels::matrixVectorBatchSwiGLUQ4_KDP4A,
                        ctx,
                        dflash.draftQuants,
                        dflash.draftScales,
                        dflash.draftSums,
                        dflash.draftHb,
                        lw.w3(),
                        dflash.draftInfo,
                        dim,
                        hidden);
                scheduler.addWorkerGrid(tgp + "w3_swiglu", waveGrid(hidden));

                tg.task(
                        p + "w2_q8",
                        DFlash2BatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                        ctx,
                        dflash.draftHb,
                        dflash.draftQuants,
                        dflash.draftScales,
                        dflash.draftSums,
                        dflash.draftInfo,
                        hidden,
                        0);
                scheduler.addWorkerGrid(tgp + "w2_q8", quantizeGrid(dflash.maxBlock, hidden));

                addBatchQ4K(tg, scheduler, gp, p + "w2", ctx, dflash.draftQuants, dflash.draftScales, dflash.draftSums, dflash.draftBranchOut, lw.w2(), dflash.draftInfo, hidden, dim);
            }

            tg.task(
                    p + "ffn_c1",
                    DFlash2Kernels::dflash2Conv,
                    ctx,
                    dflash.draftBranchOut,
                    dflash.draftDyn,
                    lw.ffnConvBase(),
                    dflash.draftConvOut,
                    dflash.draftInfo,
                    dim,
                    convKernel,
                    convGroup,
                    1);
            scheduler.addWorkerGrid(tgp + "ffn_c1", blockElemGrid);

            tg.task(
                    p + "ffn_res",
                    DFlash2Kernels::residualAddRows,
                    ctx,
                    dflash.draftX,
                    dflash.draftConvOut,
                    dflash.draftInfo,
                    dim);
            scheduler.addWorkerGrid(tgp + "ffn_res", blockElemGrid);
        }

        // Final output_norm + selector_hidden + shared target lm_head on draft slots [1..nDraft].
        if (useFragments) {
            tg.task(
                    "out_norm",
                    DFlash2FragmentQ4KKernels::rmsNormRowsToFP16Pad16,
                    ctx,
                    dflash.draftAct16,
                    dflash.draftX,
                    dw.outputNorm,
                    dflash.draftLogitInfo,
                    dim,
                    eps,
                    1);
            scheduler.addWorkerGrid(gp + "out_norm", normRowsGrid);

            addFragFP16(
                    tg,
                    scheduler,
                    gp,
                    "sel_hidden",
                    ctx,
                    dflash.draftAct16,
                    dflash.draftSelectorGate,
                    dw.selectorHidden,
                    dim,
                    rank);
            addFragQ4K(
                    tg,
                    scheduler,
                    gp,
                    "lm_head",
                    ctx,
                    dflash.draftAct16,
                    dflash.verifyLogits,
                    targetWeights.wclsByteArray.asByteArray(),
                    dim,
                    vocab);
        } else {
            tg.task(
                    "out_norm",
                    DFlash2Kernels::rmsNormRows,
                    ctx,
                    dflash.draftNormed,
                    dflash.draftX,
                    dw.outputNorm,
                    dflash.draftInfo,
                    dim,
                    eps);
            scheduler.addWorkerGrid(gp + "out_norm", normRowsGrid);

            tg.task(
                    "sel_hidden",
                    DFlash2BatchQ4KKernels::matrixVectorBatchFP16,
                    ctx,
                    dflash.draftNormed,
                    dflash.draftSelectorGate,
                    dw.selectorHidden,
                    dflash.draftLogitInfo,
                    dim,
                    rank,
                    1);
            scheduler.addWorkerGrid(gp + "sel_hidden", waveGrid(rank));

            tg.task(
                    "lm_q8",
                    DFlash2BatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                    ctx,
                    dflash.draftNormed,
                    dflash.draftQuants,
                    dflash.draftScales,
                    dflash.draftSums,
                    dflash.draftLogitInfo,
                    dim,
                    1);
            scheduler.addWorkerGrid(gp + "lm_q8", quantizeGrid(dflash.maxDraft, dim));

            tg.task(
                    "lm_head",
                    DFlash2BatchQ4KKernels::matrixVectorBatchQ4_KDP4A,
                    ctx,
                    dflash.draftQuants,
                    dflash.draftScales,
                    dflash.draftSums,
                    dflash.verifyLogits,
                    targetWeights.wclsByteArray.asByteArray(),
                    dflash.draftLogitInfo,
                    dim,
                    vocab);
            scheduler.addWorkerGrid(gp + "lm_head", waveGrid(vocab));
        }

        // Optional draft logit scale / pre-selector softcap (0/off for Muse Glimmer DFlash2).
        boolean applyScaleCap =
                cfg.logitScale() != 0.0f
                        || (cfg.finalLogitSoftcapping() > 0.0f
                                && !cfg.selectorSoftcapAfterCorrection());
        if (applyScaleCap) {
            float lScale = cfg.logitScale() != 0.0f ? cfg.logitScale() : 1.0f;
            float lCap =
                    cfg.selectorSoftcapAfterCorrection() ? 0.0f : cfg.finalLogitSoftcapping();
            tg.task(
                    "lm_cap",
                    DFlash2Kernels::scaleAndCapLogitsRows,
                    ctx,
                    dflash.verifyLogits,
                    dflash.draftLogitInfo,
                    lScale,
                    lCap,
                    vocab);
            scheduler.addWorkerGrid(gp + "lm_cap", elemGrid(dflash.maxDraft * vocab));
        }

        // Exact 2-stage GPU tiled top-k per draft slot -> only ~17 KB crosses PCIe!
        tg.task(
                "topk_s1",
                DFlash2Kernels::topKTileStage1,
                ctx,
                dflash.verifyLogits,
                dflash.draftTopKTileVals,
                dflash.draftTopKTileIds,
                dflash.draftLogitInfo,
                vocab,
                DFlash2Kernels.TOPK_TILES,
                topK);
        scheduler.addWorkerGrid(
                gp + "topk_s1",
                WorkerGridFactory.genericWorker(
                        dflash.maxDraft * DFlash2Kernels.TOPK_TILES * DFlash2Kernels.TOPK_LOCAL,
                        DFlash2Kernels.TOPK_LOCAL));

        tg.task(
                "topk_s2",
                DFlash2Kernels::topKReduceStage2,
                ctx,
                dflash.draftTopKTileVals,
                dflash.draftTopKTileIds,
                dflash.draftTopKVals,
                dflash.draftTopKIds,
                dflash.draftLogitInfo,
                DFlash2Kernels.TOPK_TILES * topK,
                topK);
        scheduler.addWorkerGrid(
                gp + "topk_s2",
                WorkerGridFactory.genericWorker(
                        dflash.maxDraft * DFlash2Kernels.TOPK_LOCAL, DFlash2Kernels.TOPK_LOCAL));

        tg.persistOnDevice(dflash.verifyLogits);
        tg.transferToHost(
                DataTransferMode.EVERY_EXECUTION,
                dflash.draftTopKVals,
                dflash.draftTopKIds,
                dflash.draftSelectorGate);
        return tg.snapshot();
    }

    private static void addFragQ4K(
            TaskGraph tg,
            GridScheduler scheduler,
            String graphPrefix,
            String taskName,
            KernelContext ctx,
            HalfFloatArray a16,
            FloatArray out,
            ByteArray weight,
            int n,
            int d) {
        tg.task(taskName, DFlash2FragmentQ4KKernels::gemm16Q4K, ctx, a16, out, weight, n, d);
        scheduler.addWorkerGrid(graphPrefix + taskName, fragGrid(d));
    }

    private static void addFragFP16(
            TaskGraph tg,
            GridScheduler scheduler,
            String graphPrefix,
            String taskName,
            KernelContext ctx,
            HalfFloatArray a16,
            FloatArray out,
            HalfFloatArray weight16,
            int n,
            int d) {
        tg.task(taskName, DFlash2FragmentQ4KKernels::gemm16FP16, ctx, a16, out, weight16, n, d);
        scheduler.addWorkerGrid(graphPrefix + taskName, fragGrid(d));
    }

    private static void addBatchQ4K(
            TaskGraph tg,
            GridScheduler scheduler,
            String graphPrefix,
            String taskName,
            KernelContext ctx,
            IntArray xQuants,
            FloatArray xScales,
            IntArray xSums,
            FloatArray out,
            ByteArray weight,
            IntArray batchInfo,
            int n,
            int d) {
        tg.task(
                taskName,
                DFlash2BatchQ4KKernels::matrixVectorBatchQ4_KDP4A,
                ctx,
                xQuants,
                xScales,
                xSums,
                out,
                weight,
                batchInfo,
                n,
                d);
        scheduler.addWorkerGrid(graphPrefix + taskName, waveGrid(d));
    }

    private static WorkerGrid fragGrid(int d) {
        return WorkerGridFactory.genericWorker(
                (d / DFlash2FragmentQ4KKernels.TILE_N) * DFlash2FragmentQ4KKernels.LOCAL,
                DFlash2FragmentQ4KKernels.LOCAL);
    }

    private static WorkerGrid fp16PairGrid(int n) {
        return elemGrid((DFlash2FragmentQ4KKernels.TILE_M * n) >> 1);
    }

    private static WorkerGrid waveGrid(int rows) {
        return WorkerGridFactory.genericWorker(
                rows * DFlash2BatchQ4KKernels.WAVE_LOCAL, DFlash2BatchQ4KKernels.WAVE_LOCAL);
    }

    private static WorkerGrid quantizeGrid(int maxRows, int n) {
        return WorkerGridFactory.genericWorker(maxRows * n, DFlash2BatchQ4KKernels.WAVE_LOCAL);
    }

    private static WorkerGrid elemGrid(int elements) {
        int local = DFlash2Kernels.NORM_LOCAL;
        int global = ((elements + local - 1) / local) * local;
        return WorkerGridFactory.genericWorker(global, local);
    }
}

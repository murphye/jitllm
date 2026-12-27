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
import org.beehive.jitllm.backend.tornado.kernels.SmallBatchFragmentQ4KKernels;
import org.beehive.jitllm.backend.tornado.kernels.SmallBatchQ4KKernels;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.layers.PrefillFragments;
import org.beehive.jitllm.backend.tornado.layers.museglimmer.MuseGlimmerLayers;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.workspace.HybridPagedKvCache;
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
 * SmallBatchFragmentQ4KKernels} (fused on-the-fly Q4_K super-block decode into LDS + 16x16x16 WMMA
 * with FP16 activations), delivering ~3.5x speedup and lower quantization error against FP32 than
 * Q8_0 activations, with exact lossless speculative parity to the FP16-activation target model.
 * Because non-speculative single-token decode uses Q8_0 DP4A activations, borderline logit ties can
 * occasionally diverge between the two target numeric paths; pass {@code
 * -Djitllm.museglimmer.dflash2.fragments=false} to force the Q8_0 DP4A verification path ({@link
 * SmallBatchQ4KKernels}) when strict Q8_0 decode arithmetic is required.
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
        if (!DFlash2DraftGraphs.fragmentsRequested()) {
            return false;
        }
        if (!PrefillFragments.enabled()) {
            return false;
        }
        DFlash2Configuration dc = dflash.config;
        if (dflash.maxBlock != SmallBatchFragmentQ4KKernels.TILE_M) {
            return false;
        }
        int tn = SmallBatchFragmentQ4KKernels.TILE_N;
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
                ws.hybridKv.consumeSlidingFrom(tg, src);
            }
            if (hasGlobal) {
                String btSrc =
                        lastGlobalBlockTableGraph != null
                                ? lastGlobalBlockTableGraph
                                : GraphNames.batchPrefillLayer(targetConfig.lastGlobalLayer());
                ws.hybridKv.consumeGlobalBlockTableFrom(tg, btSrc);
            }

            for (int l = startL; l < endL; l++) {
                if (!targetConfig.isSlidingWindowLayer(l)) {
                    int gi = targetConfig.globalLayerIndex(l);
                    ws.hybridKv.consumeGlobalLayerFrom(tg, GraphNames.batchPrefillLayer(l), gi);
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
                ws.hybridKv.persistSlidingOnDevice(tg);
                lastSlidingVerifyGraph = graphName;
            }
            if (hasGlobal) {
                ws.hybridKv.persistGlobalBlockTableOnDevice(tg);
                for (int l = startL; l < endL; l++) {
                    if (!targetConfig.isSlidingWindowLayer(l)) {
                        ws.hybridKv.persistGlobalLayerOnDevice(
                                tg, targetConfig.globalLayerIndex(l));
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
                DFlash2DraftGraphs.buildInjectGraph(
                        INJECT_VERIFY,
                        true,
                        VERIFY_ACT,
                        INJECT_VERIFY,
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
                DFlash2DraftGraphs.buildInjectGraph(
                        INJECT_PREFILL,
                        false,
                        VERIFY_ACT,
                        INJECT_VERIFY,
                        ctx,
                        dflash,
                        dflash.prefillFeatures,
                        lastPrefillTapGraph,
                        scheduler,
                        useFragments));

        // 6. Draft 5-layer block diffusion + shared target lm_head + top-k + selector_hidden.
        built.add(
                DFlash2DraftGraphs.buildDraftBlock(
                        DRAFT_BLOCK,
                        INJECT_VERIFY,
                        GraphNames.LOGITS,
                        VERIFY_LOGITS,
                        ctx,
                        targetWeights.wclsByteArray.asByteArray(),
                        dflash,
                        scheduler,
                        useFragments));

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
            TaskGraph graph, MuseGlimmerState state, MuseGlimmerTornadoWeights weights, int l) {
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
            scheduler.addWorkerGrid(gp + "tap", DFlash2DraftGraphs.elemGrid(dflash.maxBlock * dim));
        }

        // Pre-attention RMSNorm + Q, K, V, output gate.
        if (useFragments) {
            tg.task(
                    p + "attn_norm",
                    SmallBatchFragmentQ4KKernels::rmsNormRowsToFP16Pad16,
                    ctx,
                    dflash.verifyAct16,
                    dflash.verifyX,
                    weights.rms_att_weightLayered[l].asFloatArray(),
                    dflash.verifyInfo,
                    dim,
                    eps,
                    0);
            scheduler.addWorkerGrid(gp + "attn_norm", normRowsGrid);

            DFlash2DraftGraphs.addFragQ4K(
                    tg,
                    scheduler,
                    gDot,
                    p + "q",
                    ctx,
                    dflash.verifyAct16,
                    dflash.verifyQ,
                    weights.wqLayered[l].asByteArray(),
                    dim,
                    qDim);
            DFlash2DraftGraphs.addFragQ4K(
                    tg,
                    scheduler,
                    gDot,
                    p + "k",
                    ctx,
                    dflash.verifyAct16,
                    dflash.verifyK,
                    weights.wkLayered[l].asByteArray(),
                    dim,
                    kvDim);
            DFlash2DraftGraphs.addFragQ4K(
                    tg,
                    scheduler,
                    gDot,
                    p + "v",
                    ctx,
                    dflash.verifyAct16,
                    dflash.verifyV,
                    weights.wvLayered[l].asByteArray(),
                    dim,
                    kvDim);
            DFlash2DraftGraphs.addFragQ4K(
                    tg,
                    scheduler,
                    gDot,
                    p + "gate",
                    ctx,
                    dflash.verifyAct16,
                    dflash.verifyGate,
                    extra.outputGate()[l].asByteArray(),
                    dim,
                    qDim);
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
                    SmallBatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                    ctx,
                    dflash.verifyXb,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyInfo,
                    dim,
                    0);
            scheduler.addWorkerGrid(
                    gp + "attn_q8", DFlash2DraftGraphs.quantizeGrid(dflash.maxBlock, dim));

            DFlash2DraftGraphs.addBatchQ4K(
                    tg,
                    scheduler,
                    gDot,
                    p + "q",
                    ctx,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyQ,
                    weights.wqLayered[l].asByteArray(),
                    dflash.verifyInfo,
                    dim,
                    qDim);
            DFlash2DraftGraphs.addBatchQ4K(
                    tg,
                    scheduler,
                    gDot,
                    p + "k",
                    ctx,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyK,
                    weights.wkLayered[l].asByteArray(),
                    dflash.verifyInfo,
                    dim,
                    kvDim);
            DFlash2DraftGraphs.addBatchQ4K(
                    tg,
                    scheduler,
                    gDot,
                    p + "v",
                    ctx,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyV,
                    weights.wvLayered[l].asByteArray(),
                    dflash.verifyInfo,
                    dim,
                    kvDim);
            DFlash2DraftGraphs.addBatchQ4K(
                    tg,
                    scheduler,
                    gDot,
                    p + "gate",
                    ctx,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyGate,
                    extra.outputGate()[l].asByteArray(),
                    dflash.verifyInfo,
                    dim,
                    qDim);
        }

        // QK-norm + interleaved RoPE (sliding layers) + write FP16 KV cache.
        HybridPagedKvCache.LayerSlice kv =
                ws.hybridKv.slice(
                        sliding,
                        sliding ? cfg.slidingWindowLayerIndex(l) : cfg.globalLayerIndex(l));
        HalfFloatArray keyCache = kv.keyCache();
        HalfFloatArray valueCache = kv.valueCache();
        IntArray blockTable = kv.blockTable();
        int cacheLayer = kv.cacheLayer();
        int blockCfg = kv.blockCfg();
        int blockStride = kv.blockStride();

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
                    SmallBatchFragmentQ4KKernels::floatRowsToFP16Pad16,
                    ctx,
                    dflash.verifyAttnOut,
                    dflash.verifyAct16,
                    dflash.verifyInfo,
                    qDim,
                    0);
            scheduler.addWorkerGrid(gp + "o_fp16", DFlash2DraftGraphs.fp16PairGrid(qDim));

            DFlash2DraftGraphs.addFragQ4K(
                    tg,
                    scheduler,
                    gDot,
                    p + "o",
                    ctx,
                    dflash.verifyAct16,
                    dflash.verifyWoOut,
                    weights.woLayered[l].asByteArray(),
                    qDim,
                    dim);
        } else {
            tg.task(
                    p + "o_q8",
                    SmallBatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                    ctx,
                    dflash.verifyAttnOut,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyInfo,
                    qDim,
                    0);
            scheduler.addWorkerGrid(
                    gp + "o_q8", DFlash2DraftGraphs.quantizeGrid(dflash.maxBlock, qDim));

            DFlash2DraftGraphs.addBatchQ4K(
                    tg,
                    scheduler,
                    gDot,
                    p + "o",
                    ctx,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyWoOut,
                    weights.woLayered[l].asByteArray(),
                    dflash.verifyInfo,
                    qDim,
                    dim);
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
                    SmallBatchFragmentQ4KKernels::rmsNormRowsToFP16Pad16,
                    ctx,
                    dflash.verifyAct16,
                    dflash.verifyX,
                    weights.rms_ffn_weightLayered[l].asFloatArray(),
                    dflash.verifyInfo,
                    dim,
                    eps,
                    0);
            scheduler.addWorkerGrid(gp + "ffn_norm", normRowsGrid);

            DFlash2DraftGraphs.addFragQ4K(
                    tg,
                    scheduler,
                    gDot,
                    p + "w1",
                    ctx,
                    dflash.verifyAct16,
                    dflash.verifyHb,
                    weights.w1Layered[l].asByteArray(),
                    dim,
                    hidden);

            tg.task(
                    p + "w3_swiglu",
                    SmallBatchFragmentQ4KKernels::gemm16Q4KSwiGLUToFP16,
                    ctx,
                    dflash.verifyAct16,
                    dflash.verifyHb,
                    dflash.verifyHb16,
                    weights.w3Layered[l].asByteArray(),
                    dflash.verifyInfo,
                    dim,
                    hidden);
            scheduler.addWorkerGrid(gp + "w3_swiglu", DFlash2DraftGraphs.fragGrid(hidden));

            DFlash2DraftGraphs.addFragQ4K(
                    tg,
                    scheduler,
                    gDot,
                    p + "w2",
                    ctx,
                    dflash.verifyHb16,
                    dflash.verifyW2Out,
                    weights.w2Layered[l].asByteArray(),
                    hidden,
                    dim);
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
                    SmallBatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                    ctx,
                    dflash.verifyXb,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyInfo,
                    dim,
                    0);
            scheduler.addWorkerGrid(
                    gp + "ffn_q8", DFlash2DraftGraphs.quantizeGrid(dflash.maxBlock, dim));

            DFlash2DraftGraphs.addBatchQ4K(
                    tg,
                    scheduler,
                    gDot,
                    p + "w1",
                    ctx,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyHb,
                    weights.w1Layered[l].asByteArray(),
                    dflash.verifyInfo,
                    dim,
                    hidden);

            tg.task(
                    p + "w3_swiglu",
                    SmallBatchQ4KKernels::matrixVectorBatchSwiGLUQ4_KDP4A,
                    ctx,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyHb,
                    weights.w3Layered[l].asByteArray(),
                    dflash.verifyInfo,
                    dim,
                    hidden);
            scheduler.addWorkerGrid(gp + "w3_swiglu", DFlash2DraftGraphs.waveGrid(hidden));

            tg.task(
                    p + "w2_q8",
                    SmallBatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                    ctx,
                    dflash.verifyHb,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyInfo,
                    hidden,
                    0);
            scheduler.addWorkerGrid(
                    gp + "w2_q8", DFlash2DraftGraphs.quantizeGrid(dflash.maxBlock, hidden));

            DFlash2DraftGraphs.addBatchQ4K(
                    tg,
                    scheduler,
                    gDot,
                    p + "w2",
                    ctx,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyW2Out,
                    weights.w2Layered[l].asByteArray(),
                    dflash.verifyInfo,
                    hidden,
                    dim);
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
                    SmallBatchFragmentQ4KKernels::rmsNormRowsToFP16Pad16,
                    ctx,
                    dflash.verifyAct16,
                    dflash.verifyX,
                    targetWeights.rms_final_weight_as_floatArray.asFloatArray(),
                    dflash.verifyInfo,
                    dim,
                    targetConfig.rmsNormEps(),
                    0);
            DFlash2DraftGraphs.addFragQ4K(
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
                    SmallBatchQ4KKernels::quantizeActivationQ8BlocksBatch,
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
                    SmallBatchQ4KKernels::matrixVectorBatchQ4_KDP4A,
                    ctx,
                    dflash.verifyXbQuants,
                    dflash.verifyXbScales,
                    dflash.verifyXbSums,
                    dflash.verifyLogits,
                    targetWeights.wclsByteArray.asByteArray(),
                    dflash.verifyInfo,
                    dim,
                    vocab);
            scheduler.addWorkerGrid(
                    gp + "lm_q8", DFlash2DraftGraphs.quantizeGrid(dflash.maxBlock, dim));
            scheduler.addWorkerGrid(gp + "lm_head", DFlash2DraftGraphs.waveGrid(vocab));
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
        scheduler.addWorkerGrid(
                gp + "scale_cap", DFlash2DraftGraphs.elemGrid(dflash.maxBlock * vocab));
        scheduler.addWorkerGrid(
                gp + "argmax",
                WorkerGridFactory.genericWorker(
                        dflash.maxBlock * DFlash2Kernels.NORM_LOCAL, DFlash2Kernels.NORM_LOCAL));
        return tg.snapshot();
    }
}

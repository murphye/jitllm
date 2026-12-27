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
package org.beehive.jitllm.backend.tornado.mtp;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.beehive.jitllm.backend.tornado.kernels.KvBlockAddress;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35BatchKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35Q8KvKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen4ExpIndexerKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen4ExpKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen4ExpMtpKernels;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.layers.PackedActivationTasks;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerDetectionService;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.inference.state.Qwen4ExpState;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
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
 * Builds and indexes the TornadoVM task graphs appended for {@code qwen4exp} native GPU Multi-Token
 * Prediction speculative decoding:
 *
 * <ol>
 *   <li>{@code mtp_verify_group_0 .. G-1}: grouped parallel small-batch trunk forward ({@code V = 1
 *       .. K+1}, up to {@value #DEFAULT_VERIFY_LAYERS_PER_GRAPH} layers per graph — one single
 *       graph for 40-layer {@code Qwen4-35B-A3B}) with folded {@code hc_init}, warp-shared weight
 *       reads, and inline recurrent-state checkpointing ({@code convState}, {@code deltaState},
 *       {@code pleHistory}, {@code indexRing}).
 *   <li>{@code mtp_verify_logits}: output hyper-connection collapse, weight-sharing vocabulary
 *       projection over {@code V} rows, and on-device batched argmax.
 *   <li>{@code mtp_rollback}: single-graph GPU restore of checkpoint slot {@code matched} into live
 *       recurrent buffers.
 *   <li>{@code mtp_copy_prefill_hc}, {@code mtp_copy_verify_hc}, {@code mtp_chain_hc}: device-side
 *       copies seeding {@code mtpHIn} from prefill, verify, or prior MTP draft output with zero
 *       host transfers.
 *   <li>{@code mtp_kv_update}: lightweight {@code blk.40} KV-only pass ({@code eh_proj -> hc_attn
 *       -> wk/wv -> kNorm -> rope -> mtpKeyCache/ValueCache}, no MoE and no {@code lm_head}).
 *   <li>{@code mtp_draft}: full {@code blk.40} single-token draft pass producing {@code
 *       mtpHcResidual}, {@code mtpLogits}, and {@code mtpArgmax}.
 * </ol>
 */
public final class Qwen4ExpMtpGraphs {

    /** Matches {@code Qwen35FFNLayersGrouped.LAYERS_PER_GRAPH}: all 40 trunk layers in 1 graph. */
    static final int DEFAULT_VERIFY_LAYERS_PER_GRAPH = 64;

    static final String VERIFY_GROUP_PREFIX = "mtp_verify_group_";
    static final String VERIFY_LOGITS = "mtp_verify_logits";
    static final String ROLLBACK = "mtp_rollback";
    static final String COPY_PREFILL_HC = "mtp_copy_prefill_hc";
    static final String COPY_VERIFY_HC = "mtp_copy_verify_hc";
    static final String CHAIN_HC = "mtp_chain_hc";
    static final String KV_UPDATE = "mtp_kv_update";
    static final String DRAFT = "mtp_draft";

    private final List<ImmutableTaskGraph> graphs;
    private final int baseIndex;
    private final int verifyGroupStartIdx;
    private final int verifyGroupCount;
    private final int verifyLogitsIdx;
    private final int rollbackIdx;
    private final int copyPrefillHcIdx;
    private final int copyVerifyHcIdx;
    private final int chainHcIdx;
    private final int kvUpdateIdx;
    private final int draftIdx;

    private Qwen4ExpMtpGraphs(
            List<ImmutableTaskGraph> graphs, int baseIndex, int verifyGroupCount) {
        this.graphs = List.copyOf(graphs);
        this.baseIndex = baseIndex;
        this.verifyGroupStartIdx = baseIndex;
        this.verifyGroupCount = verifyGroupCount;
        this.verifyLogitsIdx = verifyGroupStartIdx + verifyGroupCount;
        this.rollbackIdx = verifyLogitsIdx + 1;
        this.copyPrefillHcIdx = rollbackIdx + 1;
        this.copyVerifyHcIdx = copyPrefillHcIdx + 1;
        this.chainHcIdx = copyVerifyHcIdx + 1;
        this.kvUpdateIdx = chainHcIdx + 1;
        this.draftIdx = kvUpdateIdx + 1;
    }

    public Qwen4ExpMtpGraphs withBaseIndex(int newBaseIndex) {
        return new Qwen4ExpMtpGraphs(graphs, newBaseIndex, verifyGroupCount);
    }

    public List<ImmutableTaskGraph> graphs() {
        return graphs;
    }

    public int firstIdx() {
        return baseIndex;
    }

    public int lastIdx() {
        return draftIdx;
    }

    public int verifyGroupStartIdx() {
        return verifyGroupStartIdx;
    }

    public int verifyGroupCount() {
        return verifyGroupCount;
    }

    public int verifyLogitsIdx() {
        return verifyLogitsIdx;
    }

    public int rollbackIdx() {
        return rollbackIdx;
    }

    public int copyPrefillHcIdx() {
        return copyPrefillHcIdx;
    }

    public int copyVerifyHcIdx() {
        return copyVerifyHcIdx;
    }

    public int chainHcIdx() {
        return chainHcIdx;
    }

    public int kvUpdateIdx() {
        return kvUpdateIdx;
    }

    public int draftIdx() {
        return draftIdx;
    }

    private static int verifyLayersPerGraph() {
        return Math.max(
                1,
                Integer.getInteger(
                        "jitllm.mtp.verifyLayersPerGraph", DEFAULT_VERIFY_LAYERS_PER_GRAPH));
    }

    public static Qwen4ExpMtpGraphs build(
            Qwen4ExpState state,
            Qwen4ExpTornadoWeights weights,
            Qwen35Configuration config,
            Qwen35Experts experts,
            Qwen4ExpHyperparameters hp,
            Qwen4ExpMtpWorkspace mtp,
            GridScheduler scheduler,
            int relativeStartIndex) {
        KernelContext ctx = new KernelContext();
        int layers = config.numberOfLayers();
        String lastBatchLayer = GraphNames.batchLayer(layers - 1);
        int perGroup = verifyLayersPerGraph();
        int nGroups = (layers + perGroup - 1) / perGroup;
        int[] sparseIndex = buildSparseIndex(hp, layers);

        int firstAttnLayer = -1;
        for (int l = 0; l < layers; l++) {
            if (!config.isRecurrentLayer(l)) {
                firstAttnLayer = l;
                break;
            }
        }
        String freqOwner = firstAttnLayer >= 0 ? GraphNames.batchLayer(firstAttnLayer) : null;

        // Tracks the first graph that allocated & persisted each scratch / checkpoint / control
        // buffer so downstream graphs always consumeFromDevice from a producer whose tasks actually
        // touched and persisted that buffer.
        Map<Object, String> owners = new IdentityHashMap<>();
        Map<String, String> checkpointProducers = new HashMap<>();
        List<ImmutableTaskGraph> built = new ArrayList<>(nGroups + 7);

        // 1. Grouped parallel verify layers (group 0 folds hc_init).
        for (int g = 0; g < nGroups; g++) {
            int startL = g * perGroup;
            int endL = Math.min(startL + perGroup, layers);
            built.add(
                    buildVerifyGroup(
                            ctx,
                            state,
                            weights,
                            config,
                            experts,
                            hp,
                            mtp,
                            g,
                            startL,
                            endL,
                            sparseIndex,
                            lastBatchLayer,
                            freqOwner,
                            owners,
                            checkpointProducers,
                            scheduler));
        }

        String lastVerifyGroup = VERIFY_GROUP_PREFIX + (nGroups - 1);

        int tieBreakSmallestIdx =
                state.executionPolicy().samplingResidency()
                                == ExecutionPolicy.SamplingResidency.DEVICE
                        ? 0
                        : 1;

        // 2. Verify logits
        built.add(
                buildVerifyLogits(
                        ctx,
                        state.workspace,
                        weights,
                        config,
                        hp,
                        mtp,
                        lastVerifyGroup,
                        tieBreakSmallestIdx,
                        owners,
                        scheduler));

        // 3. Recurrent rollback graph (restores checkpoints[slot] -> live recurrent buffers)
        built.add(
                mtp.checkpoints.buildRollbackGraph(
                        ROLLBACK, lastBatchLayer, checkpointProducers, scheduler, ctx));

        // 4. Device-side HC row copy graphs (prefill -> mtpHIn, verify -> mtpHIn, draft -> mtpHIn)
        built.add(buildCopyPrefillHc(ctx, state, mtp, lastBatchLayer, owners, scheduler));
        built.add(buildCopyVerifyHc(ctx, mtp, lastVerifyGroup, owners, scheduler));
        built.add(buildChainHc(ctx, mtp, owners, scheduler));

        // 5. Lightweight blk.40 KV-only update graph (eh_proj -> hc_attn -> K/V -> mtpKeyCache)
        built.add(
                buildKvUpdate(
                        ctx,
                        state.workspace,
                        weights,
                        config,
                        hp,
                        mtp,
                        freqOwner,
                        owners,
                        scheduler));

        // 6. Full blk.40 single-token draft graph (eh_proj -> attn -> MoE -> hc_head -> output)
        built.add(
                buildDraft(
                        ctx,
                        state.workspace,
                        weights,
                        config,
                        experts,
                        hp,
                        mtp,
                        freqOwner,
                        tieBreakSmallestIdx,
                        owners,
                        scheduler));

        return new Qwen4ExpMtpGraphs(built, relativeStartIndex, nGroups);
    }

    private static int[] buildSparseIndex(Qwen4ExpHyperparameters hp, int layers) {
        int[] dense = new int[layers];
        java.util.Arrays.fill(dense, -1);
        int next = 0;
        for (int l = 0; l < layers; l++) {
            if (hp.isSparseAttention(l)) {
                dense[l] = next++;
            }
        }
        return dense;
    }

    private static void bindOwned(
            TaskGraph tg,
            String gName,
            Map<Object, String> owners,
            Set<Object> boundInGraph,
            Set<Object> persistInGraph,
            Object... bufs) {
        for (Object buf : bufs) {
            if (buf == null || !boundInGraph.add(buf)) {
                continue;
            }
            String owner = owners.get(buf);
            if (owner != null) {
                tg.consumeFromDevice(owner, buf);
            } else {
                tg.transferToDevice(DataTransferMode.FIRST_EXECUTION, buf);
                owners.put(buf, gName);
            }
            persistInGraph.add(buf);
        }
    }

    private static void consumeOnce(
            TaskGraph tg,
            String producer,
            Set<Object> boundInGraph,
            Set<Object> persistInGraph,
            boolean persist,
            Object... bufs) {
        for (Object buf : bufs) {
            if (buf == null || !boundInGraph.add(buf)) {
                continue;
            }
            tg.consumeFromDevice(producer, buf);
            if (persist) {
                persistInGraph.add(buf);
            }
        }
    }

    private static ImmutableTaskGraph buildVerifyGroup(
            KernelContext ctx,
            Qwen4ExpState state,
            Qwen4ExpTornadoWeights weights,
            Qwen35Configuration config,
            Qwen35Experts experts,
            Qwen4ExpHyperparameters hp,
            Qwen4ExpMtpWorkspace mtp,
            int groupIdx,
            int startL,
            int endL,
            int[] sparseIndex,
            String lastBatchLayer,
            String freqOwner,
            Map<Object, String> owners,
            Map<String, String> checkpointProducers,
            GridScheduler scheduler) {
        TornadoWorkspace ws = state.workspace;
        String gName = VERIFY_GROUP_PREFIX + groupIdx;
        String gDot = gName + ".";
        int dim = config.dim();
        int hc = hp.hcCount();
        int hcDim = hp.hcDim(dim);
        int lowRank = hp.hcLowRank();
        int maxV = mtp.maxVerifyRows;
        float eps = config.rmsNormEps();
        Qwen35ExpertWeights<TornadoTensor> expW = weights.experts();

        boolean hasRecurrent = false;
        boolean hasAttention = false;
        boolean hasSparse = false;
        boolean hasPle = false;
        boolean dp4a = PackedActivationTasks.enabled() && mtp.verifyXbQuants != null;
        boolean groupUsesDp4a = false;
        for (int l = startL; l < endL; l++) {
            if (weights.ple != null && l == hp.pleLayer()) {
                hasPle = true;
            }
            if (config.isRecurrentLayer(l)) {
                hasRecurrent = true;
                if (dp4a && recurrentLayerUsesDp4a(weights, config, l)) {
                    groupUsesDp4a = true;
                }
            } else {
                hasAttention = true;
                if (dp4a && attentionLayerUsesDp4a(weights, config, l)) {
                    groupUsesDp4a = true;
                }
                if (sparseIndex[l] >= 0
                        && weights.indexer != null
                        && weights.indexer[l] != null
                        && ws.wrapIndexScores != null) {
                    hasSparse = true;
                }
            }
        }

        TaskGraph tg = new TaskGraph(gName);
        Set<Object> bound = new LinkedHashSet<>();
        Set<Object> persist = new LinkedHashSet<>();

        // Control & input bindings: every EVERY_EXECUTION array is directly read by a task in this
        // graph.
        bindOwned(tg, gName, owners, bound, persist, ctx);
        if (groupIdx == 0) {
            tg.transferToDevice(DataTransferMode.EVERY_EXECUTION, mtp.verifyInfo, mtp.verifyX);
            bound.add(mtp.verifyInfo);
            bound.add(mtp.verifyX);
            owners.put(mtp.verifyInfo, gName);
            owners.put(mtp.verifyX, gName);
            persist.add(mtp.verifyInfo);
            persist.add(mtp.verifyX);
        } else {
            bindOwned(tg, gName, owners, bound, persist, mtp.verifyInfo);
        }

        // Core HC + MoE scratch (used by every layer).
        bindOwned(
                tg,
                gName,
                owners,
                bound,
                persist,
                mtp.verifyHcResidual,
                mtp.verifyHcNormed,
                mtp.verifyHcLow,
                mtp.verifyHcGate,
                mtp.verifyHcInject,
                mtp.verifyXb,
                mtp.verifyBlockOut,
                mtp.verifyRouterLogits,
                mtp.verifySharedGate,
                mtp.verifySelectedExperts,
                mtp.verifyRoutingWeights,
                mtp.verifyMoeHidden,
                mtp.verifySharedHidden);
        // verifySharedUp / verifySharedOut are only needed when a layer uses unfused fallback.
        for (int l = startL; l < endL; l++) {
            if (experts.sharedHiddenDim() > 0) {
                DataType gType = expW.sharedGate()[l].dataType();
                DataType uType = expW.sharedUp()[l].dataType();
                DataType dType = expW.sharedDown()[l].dataType();
                if (!((gType == DataType.Q8_0 && uType == DataType.Q8_0)
                        || (gType == DataType.Q4_0 && uType == DataType.Q4_0))) {
                    bindOwned(tg, gName, owners, bound, persist, mtp.verifySharedUp);
                }
                if (dType != DataType.Q8_0 && dType != DataType.Q4_0) {
                    bindOwned(tg, gName, owners, bound, persist, mtp.verifySharedOut);
                }
            }
        }

        if (hasPle) {
            tg.transferToDevice(DataTransferMode.EVERY_EXECUTION, mtp.verifyPleEmbedding);
            bound.add(mtp.verifyPleEmbedding);
            bindOwned(
                    tg,
                    gName,
                    owners,
                    bound,
                    persist,
                    mtp.verifyPleKey,
                    mtp.verifyPleValue,
                    mtp.verifyPleQuery,
                    mtp.verifyPleGated,
                    mtp.verifyPleNormalized,
                    mtp.checkpoints.checkpointsFor("ple"));
            consumeOnce(tg, lastBatchLayer, bound, persist, true, ws.wrapPleHistory);
            checkpointProducers.put("ple", gName);
        }

        if (hasRecurrent) {
            bindOwned(
                    tg,
                    gName,
                    owners,
                    bound,
                    persist,
                    mtp.verifySsmQkv,
                    mtp.verifySsmZ,
                    mtp.verifySsmAlpha,
                    mtp.verifySsmBeta,
                    mtp.verifySsmQ,
                    mtp.verifySsmK,
                    mtp.verifySsmV,
                    mtp.verifySsmOut,
                    mtp.checkpoints.checkpointsFor("conv"),
                    mtp.checkpoints.checkpointsFor("delta"));
            consumeOnce(
                    tg, lastBatchLayer, bound, persist, true, ws.wrapConvState, ws.wrapDeltaState);
            checkpointProducers.put("conv", gName);
            checkpointProducers.put("delta", gName);
        }

        if (groupUsesDp4a) {
            bindOwned(
                    tg,
                    gName,
                    owners,
                    bound,
                    persist,
                    mtp.verifyXbQuants,
                    mtp.verifyXbScales,
                    mtp.verifyXbSums);
        }

        if (hasAttention) {
            bindOwned(
                    tg,
                    gName,
                    owners,
                    bound,
                    persist,
                    mtp.verifyQGate,
                    mtp.verifyAttnQ,
                    mtp.verifyAttnGate,
                    mtp.verifyK,
                    mtp.verifyV);
            consumeOnce(tg, lastBatchLayer, bound, persist, false, ws.wrapBlockTable);
            if (!state.usesPerLayerKeyValueCache()) {
                Object kc = state.usesFp16KeyValueCache() ? ws.wrapKeyCacheFP16 : ws.wrapKeyCache;
                Object vc =
                        state.usesFp16KeyValueCache() ? ws.wrapValueCacheFP16 : ws.wrapValueCache;
                consumeOnce(tg, lastBatchLayer, bound, persist, true, kc, vc);
            }
            if (freqOwner != null) {
                consumeOnce(
                        tg,
                        freqOwner,
                        bound,
                        persist,
                        false,
                        weights.freq_cis_realFlat.deviceArray(),
                        weights.freq_cis_imagFlat.deviceArray());
            } else {
                bindOwned(
                        tg,
                        gName,
                        owners,
                        bound,
                        persist,
                        weights.freq_cis_realFlat.deviceArray(),
                        weights.freq_cis_imagFlat.deviceArray());
            }
        }

        if (hasSparse) {
            if (!owners.containsKey(ws.wrapIndexDenseRows)) {
                tg.transferToDevice(DataTransferMode.EVERY_EXECUTION, ws.wrapIndexDenseRows);
                bound.add(ws.wrapIndexDenseRows);
                owners.put(ws.wrapIndexDenseRows, gName);
                persist.add(ws.wrapIndexDenseRows);
            } else {
                bindOwned(tg, gName, owners, bound, persist, ws.wrapIndexDenseRows);
            }
            bindOwned(
                    tg, gName, owners, bound, persist, mtp.checkpoints.checkpointsFor("indexRing"));
            consumeOnce(
                    tg,
                    lastBatchLayer,
                    bound,
                    persist,
                    true,
                    ws.wrapIndexRing,
                    ws.wrapIndexBlockKeys);
            consumeOnce(
                    tg,
                    lastBatchLayer,
                    bound,
                    persist,
                    false,
                    ws.wrapIndexQueryBatch,
                    ws.wrapIndexKeyBatch,
                    ws.wrapIndexScoresBatch,
                    ws.wrapIndexTableBatch,
                    ws.wrapIndexSelectedBatch);
            checkpointProducers.put("indexRing", gName);
        }

        // Consume each layer's trunk weights and per-layer KV caches from its owning batchLayer(l).
        for (int l = startL; l < endL; l++) {
            String trunkLayerGraph = GraphNames.batchLayer(l);
            List<Object> layerWeights = new ArrayList<>();
            addHcWeights(layerWeights, weights.hcAttn[l]);
            addHcWeights(layerWeights, weights.hcFfn[l]);
            layerWeights.add(expW.router()[l].deviceArray());
            layerWeights.add(expW.sharedGateInput()[l].deviceArray());
            layerWeights.add(expW.gateExperts()[l].deviceArray());
            layerWeights.add(expW.upExperts()[l].deviceArray());
            layerWeights.add(expW.downExperts()[l].deviceArray());
            layerWeights.add(expW.sharedGate()[l].deviceArray());
            layerWeights.add(expW.sharedUp()[l].deviceArray());
            layerWeights.add(expW.sharedDown()[l].deviceArray());
            if (weights.ple != null && l == hp.pleLayer()) {
                layerWeights.add(weights.ple.key().deviceArray());
                layerWeights.add(weights.ple.value().deviceArray());
                layerWeights.add(weights.ple.normKey().deviceArray());
                layerWeights.add(weights.ple.normQuery().deviceArray());
                layerWeights.add(weights.ple.normConv().deviceArray());
                layerWeights.add(weights.ple.conv1d().deviceArray());
            }
            boolean recurrent = config.isRecurrentLayer(l);
            if (recurrent) {
                layerWeights.add(weights.ssmQkv[l].deviceArray());
                layerWeights.add(weights.ssmGate[l].deviceArray());
                layerWeights.add(weights.ssmAlpha[l].deviceArray());
                layerWeights.add(weights.ssmBeta[l].deviceArray());
                layerWeights.add(weights.ssmDtBias[l].deviceArray());
                layerWeights.add(weights.ssmA[l].deviceArray());
                layerWeights.add(weights.ssmConv1d[l].deviceArray());
                layerWeights.add(weights.ssmNorm[l].deviceArray());
                layerWeights.add(weights.ssmOut[l].deviceArray());
            } else {
                layerWeights.add(weights.wqLayered[l].deviceArray());
                layerWeights.add(weights.wkLayered[l].deviceArray());
                layerWeights.add(weights.wvLayered[l].deviceArray());
                layerWeights.add(weights.woLayered[l].deviceArray());
                layerWeights.add(weights.attnQNorm[l].deviceArray());
                layerWeights.add(weights.attnKNorm[l].deviceArray());
                if (state.usesPerLayerKeyValueCache()) {
                    int kvLayer = config.keyValueLayerIndex(l);
                    Object kc =
                            state.usesQ8_0KeyValueCache()
                                    ? ws.wrapKeyCacheQ8PerLayer[kvLayer]
                                    : ws.wrapKeyCacheFP16PerLayer[kvLayer];
                    Object vc =
                            state.usesQ8_0KeyValueCache()
                                    ? ws.wrapValueCacheQ8PerLayer[kvLayer]
                                    : ws.wrapValueCacheFP16PerLayer[kvLayer];
                    consumeOnce(tg, trunkLayerGraph, bound, persist, true, kc, vc);
                }
                if (sparseIndex[l] >= 0
                        && weights.indexer != null
                        && weights.indexer[l] != null
                        && ws.wrapIndexScores != null) {
                    layerWeights.add(weights.indexer[l].query().deviceArray());
                    layerWeights.add(weights.indexer[l].key().deviceArray());
                    layerWeights.add(weights.indexer[l].queryNorm().deviceArray());
                    layerWeights.add(weights.indexer[l].keyNorm().deviceArray());
                }
            }
            Object[] deviceLayerWeights =
                    UnifiedMemoryWeights.consume(tg, ws, layerWeights.toArray());
            if (deviceLayerWeights.length > 0) {
                tg.consumeFromDevice(trunkLayerGraph, deviceLayerWeights);
            }
        }

        // Fold hc_init into group 0 so there is no separate activation graph launch.
        if (groupIdx == 0) {
            tg.task(
                    "hc_init",
                    Qwen4ExpKernels::hcInitBatch,
                    ctx,
                    mtp.verifyX,
                    mtp.verifyHcResidual,
                    dim,
                    hc,
                    mtp.verifyInfo);
            scheduler.addWorkerGrid(gDot + "hc_init", elemGrid(maxV * hcDim));
        }

        // Append tasks for layers [startL .. endL).
        for (int l = startL; l < endL; l++) {
            String lp = "l" + l + "_";
            boolean hasPleHere = weights.ple != null && l == hp.pleLayer();
            boolean recurrent = config.isRecurrentLayer(l);
            boolean sparse =
                    !recurrent
                            && sparseIndex[l] >= 0
                            && weights.indexer != null
                            && weights.indexer[l] != null
                            && ws.wrapIndexScores != null;

            if (hasPleHere) {
                int embDim = hp.pleEmbeddingDim();
                addSmallBatchProj(
                        tg,
                        scheduler,
                        gDot,
                        lp + "ple_key",
                        ctx,
                        weights.ple.key(),
                        mtp.verifyPleEmbedding,
                        mtp.verifyPleKey,
                        embDim,
                        hcDim,
                        0,
                        mtp.verifyInfo);
                addSmallBatchProj(
                        tg,
                        scheduler,
                        gDot,
                        lp + "ple_val",
                        ctx,
                        weights.ple.value(),
                        mtp.verifyPleEmbedding,
                        mtp.verifyPleValue,
                        embDim,
                        dim,
                        0,
                        mtp.verifyInfo);
                tg.task(
                        lp + "ple_nkey",
                        Qwen4ExpKernels::groupedRmsNorm,
                        ctx,
                        mtp.verifyPleKey,
                        weights.ple.normKey().asFloatArray(),
                        mtp.verifyPleKey,
                        dim,
                        hc,
                        eps,
                        mtp.verifyInfo,
                        Qwen4ExpMtpKernels.LOCAL);
                tg.task(
                        lp + "ple_nquery",
                        Qwen4ExpKernels::groupedRmsNorm,
                        ctx,
                        mtp.verifyHcResidual,
                        weights.ple.normQuery().asFloatArray(),
                        mtp.verifyPleQuery,
                        dim,
                        hc,
                        eps,
                        mtp.verifyInfo,
                        Qwen4ExpMtpKernels.LOCAL);
                tg.task(
                        lp + "ple_gate",
                        Qwen4ExpKernels::pleGate,
                        ctx,
                        mtp.verifyPleKey,
                        mtp.verifyPleQuery,
                        mtp.verifyPleValue,
                        mtp.verifyPleGated,
                        dim,
                        hc,
                        (float) (1.0 / Math.sqrt(dim)),
                        mtp.verifyInfo,
                        Qwen4ExpMtpKernels.LOCAL);
                tg.task(
                        lp + "ple_nconv",
                        Qwen4ExpKernels::groupedRmsNorm,
                        ctx,
                        mtp.verifyPleGated,
                        weights.ple.normConv().asFloatArray(),
                        mtp.verifyPleNormalized,
                        dim,
                        hc,
                        eps,
                        mtp.verifyInfo,
                        Qwen4ExpMtpKernels.LOCAL);
                tg.task(
                        lp + "ple_conv",
                        Qwen4ExpMtpKernels::pleConvResidualVerify,
                        ctx,
                        mtp.verifyHcResidual,
                        mtp.verifyPleGated,
                        mtp.verifyPleNormalized,
                        ws.wrapPleHistory,
                        mtp.checkpoints.checkpointsFor("ple"),
                        weights.ple.conv1d().asFloatArray(),
                        hcDim,
                        hp.pleConvKernel(),
                        hp.pleNgramSize(),
                        hp.pleConvHistory(),
                        mtp.verifyInfo);
                WorkerGrid hcGroups = groupsGrid(maxV * hc, Qwen4ExpMtpKernels.LOCAL);
                scheduler.addWorkerGrid(gDot + lp + "ple_nkey", hcGroups);
                scheduler.addWorkerGrid(gDot + lp + "ple_nquery", hcGroups);
                scheduler.addWorkerGrid(gDot + lp + "ple_gate", hcGroups);
                scheduler.addWorkerGrid(gDot + lp + "ple_nconv", hcGroups);
                scheduler.addWorkerGrid(gDot + lp + "ple_conv", elemGrid(hcDim));
            }

            // Attention / DeltaNet hyper-connection mix
            addHcMix(
                    tg,
                    scheduler,
                    gDot,
                    lp + "hc_attn_",
                    ctx,
                    weights.hcAttn[l],
                    mtp.verifyHcResidual,
                    mtp.verifyHcNormed,
                    mtp.verifyHcLow,
                    mtp.verifyHcGate,
                    mtp.verifyHcInject,
                    mtp.verifyXb,
                    mtp.verifyBlockOut,
                    dim,
                    hc,
                    lowRank,
                    eps,
                    maxV,
                    mtp.verifyInfo,
                    true);

            if (recurrent) {
                appendRecurrentVerify(
                        tg, scheduler, gDot, lp, ctx, ws, weights, config, mtp, l, maxV, eps, dp4a);
            } else {
                appendAttentionVerify(
                        tg,
                        scheduler,
                        gDot,
                        lp,
                        ctx,
                        state,
                        weights,
                        config,
                        hp,
                        mtp,
                        l,
                        sparseIndex[l],
                        sparse,
                        maxV,
                        eps,
                        dp4a);
            }

            tg.task(
                    lp + "hc_attn_comb",
                    Qwen4ExpKernels::combine,
                    ctx,
                    mtp.verifyHcResidual,
                    mtp.verifyBlockOut,
                    mtp.verifyHcInject,
                    dim,
                    hc,
                    mtp.verifyInfo);
            scheduler.addWorkerGrid(gDot + lp + "hc_attn_comb", elemGrid(maxV * hcDim));

            // FFN / MoE hyper-connection mix
            addHcMix(
                    tg,
                    scheduler,
                    gDot,
                    lp + "hc_ffn_",
                    ctx,
                    weights.hcFfn[l],
                    mtp.verifyHcResidual,
                    mtp.verifyHcNormed,
                    mtp.verifyHcLow,
                    mtp.verifyHcGate,
                    mtp.verifyHcInject,
                    mtp.verifyXb,
                    mtp.verifyBlockOut,
                    dim,
                    hc,
                    lowRank,
                    eps,
                    maxV,
                    mtp.verifyInfo,
                    true);

            appendMoeSmallBatch(
                    tg,
                    scheduler,
                    gDot,
                    lp,
                    ctx,
                    experts,
                    expW,
                    l,
                    dim,
                    maxV,
                    mtp.verifyXb,
                    mtp.verifyBlockOut,
                    mtp.verifyRouterLogits,
                    mtp.verifySharedGate,
                    mtp.verifySelectedExperts,
                    mtp.verifyRoutingWeights,
                    mtp.verifyMoeHidden,
                    mtp.verifySharedHidden,
                    mtp.verifySharedUp,
                    mtp.verifySharedOut,
                    mtp.verifyInfo);

            tg.task(
                    lp + "hc_ffn_comb",
                    Qwen4ExpKernels::combine,
                    ctx,
                    mtp.verifyHcResidual,
                    mtp.verifyBlockOut,
                    mtp.verifyHcInject,
                    dim,
                    hc,
                    mtp.verifyInfo);
            scheduler.addWorkerGrid(gDot + lp + "hc_ffn_comb", elemGrid(maxV * hcDim));
        }

        tg.persistOnDevice(persist.toArray());
        return tg.snapshot();
    }

    private static void appendRecurrentVerify(
            TaskGraph tg,
            GridScheduler scheduler,
            String gDot,
            String lp,
            KernelContext ctx,
            TornadoWorkspace ws,
            Qwen4ExpTornadoWeights weights,
            Qwen35Configuration config,
            Qwen4ExpMtpWorkspace mtp,
            int l,
            int maxV,
            float eps,
            boolean dp4a) {
        int dim = config.dim();
        int convDim = config.deltaNetConvDim();
        int keyDim = config.deltaNetKeyDim();
        int valDim = config.deltaNetValueDim();
        int keyHeads = config.numberOfKeyHeads();
        int valHeads = config.numberOfValueHeads();
        int headK = config.headKeyDim();
        int headV = config.headValueDim();
        int recIdx = config.recurrentLayerIndex(l);
        int convOffset = recIdx * config.convStateSize();
        int deltaOffset = recIdx * config.deltaNetStateSize();
        int convTotal = ws.wrapConvState.getSize();
        int deltaTotal = ws.wrapDeltaState.getSize();

        boolean quantXb =
                dp4a
                        && packedScratchHolds(dim, config)
                        && (usesDp4aNormed(weights.ssmQkv[l], dim, convDim)
                                || usesDp4aNormed(weights.ssmGate[l], dim, valDim)
                                || usesDp4aNormed(weights.ssmAlpha[l], dim, valHeads)
                                || usesDp4aNormed(weights.ssmBeta[l], dim, valHeads));
        if (quantXb) {
            appendQuantizeBatch(
                    tg, scheduler, gDot, lp + "attn_frame_q8", ctx, mtp.verifyXb, mtp, dim, maxV);
        }

        addSmallBatchTrunkProj(
                tg,
                scheduler,
                gDot,
                lp + "ssm_qkv",
                ctx,
                weights.ssmQkv[l],
                mtp.verifyXb,
                mtp.verifySsmQkv,
                dim,
                convDim,
                0,
                mtp,
                quantXb,
                true,
                false);
        addSmallBatchTrunkProj(
                tg,
                scheduler,
                gDot,
                lp + "ssm_gate",
                ctx,
                weights.ssmGate[l],
                mtp.verifyXb,
                mtp.verifySsmZ,
                dim,
                valDim,
                0,
                mtp,
                quantXb,
                true,
                false);
        if (weights.ssmAlpha[l].dataType() == DataType.F32
                && weights.ssmBeta[l].dataType() == DataType.F32) {
            tg.task(
                    lp + "ssm_ab_decay",
                    Qwen4ExpMtpKernels::ssmAlphaBetaDecaySmallBatchF32,
                    ctx,
                    mtp.verifyXb,
                    weights.ssmAlpha[l].asFloatArray(),
                    weights.ssmBeta[l].asFloatArray(),
                    weights.ssmDtBias[l].asFloatArray(),
                    weights.ssmA[l].asFloatArray(),
                    mtp.verifySsmAlpha,
                    mtp.verifySsmBeta,
                    dim,
                    valHeads,
                    mtp.verifyInfo);
            scheduler.addWorkerGrid(
                    gDot + lp + "ssm_ab_decay", groupsGrid(valHeads, Qwen4ExpMtpKernels.LOCAL));
        } else {
            addSmallBatchTrunkProj(
                    tg,
                    scheduler,
                    gDot,
                    lp + "ssm_alpha",
                    ctx,
                    weights.ssmAlpha[l],
                    mtp.verifyXb,
                    mtp.verifySsmAlpha,
                    dim,
                    valHeads,
                    0,
                    mtp,
                    quantXb,
                    true,
                    false);
            addSmallBatchTrunkProj(
                    tg,
                    scheduler,
                    gDot,
                    lp + "ssm_beta",
                    ctx,
                    weights.ssmBeta[l],
                    mtp.verifyXb,
                    mtp.verifySsmBeta,
                    dim,
                    valHeads,
                    0,
                    mtp,
                    quantXb,
                    true,
                    false);

            tg.task(
                    lp + "ssm_decay",
                    Qwen35BatchKernels::decayAndBetaBatch,
                    ctx,
                    mtp.verifySsmAlpha,
                    mtp.verifySsmBeta,
                    weights.ssmDtBias[l].asFloatArray(),
                    weights.ssmA[l].asFloatArray(),
                    valHeads,
                    mtp.verifyInfo);
            scheduler.addWorkerGrid(gDot + lp + "ssm_decay", elemGrid(maxV * valHeads));
        }

        tg.task(
                lp + "ssm_conv",
                Qwen4ExpMtpKernels::causalConv1dSiluSplitVerify,
                ctx,
                mtp.verifySsmQkv,
                weights.ssmConv1d[l].asFloatArray(),
                ws.wrapConvState,
                mtp.checkpoints.checkpointsFor("conv"),
                mtp.verifySsmQ,
                mtp.verifySsmK,
                mtp.verifySsmV,
                keyDim,
                keyDim,
                valDim,
                config.ssmConvKernel(),
                convOffset,
                convTotal,
                mtp.verifyInfo);
        scheduler.addWorkerGrid(gDot + lp + "ssm_conv", elemGrid(convDim));

        tg.task(
                lp + "ssm_l2q",
                Qwen35BatchKernels::l2NormPerHeadBatchGroup,
                ctx,
                mtp.verifySsmQ,
                keyHeads,
                headK,
                eps,
                mtp.verifyInfo);
        tg.task(
                lp + "ssm_l2k",
                Qwen35BatchKernels::l2NormPerHeadBatchGroup,
                ctx,
                mtp.verifySsmK,
                keyHeads,
                headK,
                eps,
                mtp.verifyInfo);
        tg.task(
                lp + "ssm_qscale",
                Qwen35BatchKernels::scaleInPlaceBatch,
                ctx,
                mtp.verifySsmQ,
                (float) (1.0 / Math.sqrt(headK)),
                keyDim,
                mtp.verifyInfo);
        WorkerGrid kHeadGroups = groupsGrid(maxV * keyHeads, headK);
        scheduler.addWorkerGrid(gDot + lp + "ssm_l2q", kHeadGroups);
        scheduler.addWorkerGrid(gDot + lp + "ssm_l2k", kHeadGroups);
        scheduler.addWorkerGrid(gDot + lp + "ssm_qscale", elemGrid(maxV * keyDim));

        if (headV == 128 && headK == 128) {
            tg.task(
                    lp + "ssm_delta",
                    Qwen4ExpMtpKernels::deltaRuleVerifyShared128,
                    ctx,
                    mtp.verifySsmQ,
                    mtp.verifySsmK,
                    mtp.verifySsmV,
                    mtp.verifySsmAlpha,
                    mtp.verifySsmBeta,
                    ws.wrapDeltaState,
                    mtp.checkpoints.checkpointsFor("delta"),
                    mtp.verifySsmOut,
                    valHeads,
                    keyHeads,
                    deltaOffset,
                    deltaTotal,
                    mtp.verifyInfo);
            scheduler.addWorkerGrid(gDot + lp + "ssm_delta", groupsGrid(valHeads * 4, 32));
        } else {
            tg.task(
                    lp + "ssm_delta",
                    Qwen4ExpMtpKernels::deltaRuleVerify,
                    ctx,
                    mtp.verifySsmQ,
                    mtp.verifySsmK,
                    mtp.verifySsmV,
                    mtp.verifySsmAlpha,
                    mtp.verifySsmBeta,
                    ws.wrapDeltaState,
                    mtp.checkpoints.checkpointsFor("delta"),
                    mtp.verifySsmOut,
                    valHeads,
                    keyHeads,
                    headV,
                    deltaOffset,
                    deltaTotal,
                    mtp.verifyInfo);
            scheduler.addWorkerGrid(gDot + lp + "ssm_delta", elemGrid(valHeads * headV));
        }

        tg.task(
                lp + "ssm_gnorm",
                Qwen4ExpKernels::gatedNormLogisticBatch,
                ctx,
                mtp.verifySsmOut,
                mtp.verifySsmZ,
                weights.ssmNorm[l].asFloatArray(),
                valHeads,
                headV,
                eps,
                mtp.verifyInfo);
        scheduler.addWorkerGrid(gDot + lp + "ssm_gnorm", groupsGrid(maxV * valHeads, headV));

        boolean quantSsmOut =
                dp4a
                        && packedScratchHolds(valDim, config)
                        && usesDp4aSsmOut(weights.ssmOut[l], valDim, dim);
        if (quantSsmOut) {
            appendQuantizeBatch(
                    tg,
                    scheduler,
                    gDot,
                    lp + "ssm_out_q8",
                    ctx,
                    mtp.verifySsmOut,
                    mtp,
                    valDim,
                    maxV);
        }

        addSmallBatchTrunkProj(
                tg,
                scheduler,
                gDot,
                lp + "ssm_out",
                ctx,
                weights.ssmOut[l],
                mtp.verifySsmOut,
                mtp.verifyBlockOut,
                valDim,
                dim,
                0,
                mtp,
                quantSsmOut,
                false,
                true);
    }

    private static void appendAttentionVerify(
            TaskGraph tg,
            GridScheduler scheduler,
            String gDot,
            String lp,
            KernelContext ctx,
            Qwen4ExpState state,
            Qwen4ExpTornadoWeights weights,
            Qwen35Configuration config,
            Qwen4ExpHyperparameters hp,
            Qwen4ExpMtpWorkspace mtp,
            int l,
            int sparseIdx,
            boolean sparse,
            int maxV,
            float eps,
            boolean dp4a) {
        TornadoWorkspace ws = state.workspace;
        int dim = config.dim();
        int heads = config.numberOfHeads();
        int kvHeads = config.numberOfKeyValueHeads();
        int headDim = config.numberOfHeadsKey();
        int kvDim = config.kvDim();
        int attnDim = config.attentionOutputInputDim();
        int kvLayer = config.keyValueLayerIndex(l);
        int kvLayerArg = state.usesPerLayerKeyValueCache() ? 0 : kvLayer;
        int layerOff = KvBlockAddress.layerOffset(kvLayerArg, kvDim, state.kvBlockCfg);

        if (sparse) {
            int idxHeads = hp.indexerHeads();
            int idxDim = hp.indexerHeadDim();
            int ratio = hp.compressRatio(l);
            int budget = hp.indexerTopK() / ratio;
            int blocks = ws.wrapIndexScores.getSize();
            int ringOffset = sparseIdx * hp.largestCompressRatio(config.numberOfLayers()) * idxDim;
            int keyOffset = sparseIdx * blocks * idxDim;
            addSmallBatchProj(
                    tg,
                    scheduler,
                    gDot,
                    lp + "idx_q",
                    ctx,
                    weights.indexer[l].query(),
                    mtp.verifyXb,
                    ws.wrapIndexQueryBatch,
                    dim,
                    idxHeads * idxDim,
                    0,
                    mtp.verifyInfo);
            addSmallBatchProj(
                    tg,
                    scheduler,
                    gDot,
                    lp + "idx_k",
                    ctx,
                    weights.indexer[l].key(),
                    mtp.verifyXb,
                    ws.wrapIndexKeyBatch,
                    dim,
                    idxDim,
                    0,
                    mtp.verifyInfo);
            tg.task(
                    lp + "idx_bkey",
                    Qwen4ExpMtpKernels::indexBlockKeyVerify,
                    ctx,
                    ws.wrapIndexKeyBatch,
                    ws.wrapIndexRing,
                    mtp.checkpoints.checkpointsFor("indexRing"),
                    weights.indexer[l].keyNorm().asFloatArray(),
                    weights.freq_cis_realFlat.asFloatArray(),
                    weights.freq_cis_imagFlat.asFloatArray(),
                    ws.wrapIndexBlockKeys,
                    mtp.verifyInfo,
                    idxDim,
                    ratio,
                    config.ropeDimensionCount(),
                    ringOffset,
                    ws.wrapIndexRing.getSize(),
                    keyOffset,
                    eps);
            scheduler.addWorkerGrid(
                    gDot + lp + "idx_bkey", groupsGrid(1, Qwen4ExpMtpKernels.ATTN_LOCAL));

            tg.task(
                    lp + "idx_query",
                    Qwen4ExpIndexerKernels::queryBatch,
                    ctx,
                    ws.wrapIndexQueryBatch,
                    weights.indexer[l].queryNorm().asFloatArray(),
                    weights.freq_cis_realFlat.asFloatArray(),
                    weights.freq_cis_imagFlat.asFloatArray(),
                    mtp.verifyInfo,
                    ws.wrapIndexDenseRows,
                    idxHeads,
                    idxDim,
                    config.ropeDimensionCount(),
                    eps);
            scheduler.addWorkerGrid(
                    gDot + lp + "idx_query",
                    groupsGrid(maxV * idxHeads, Qwen4ExpIndexerKernels.LOCAL));

            tg.task(
                    lp + "idx_scores",
                    Qwen4ExpIndexerKernels::scoresBatch,
                    ctx,
                    ws.wrapIndexQueryBatch,
                    ws.wrapIndexBlockKeys,
                    ws.wrapIndexScoresBatch,
                    mtp.verifyInfo,
                    ws.wrapIndexDenseRows,
                    idxHeads,
                    idxDim,
                    ratio,
                    budget,
                    blocks,
                    keyOffset);
            scheduler.addWorkerGrid(gDot + lp + "idx_scores", elemGrid(maxV * blocks));

            tg.task(
                    lp + "idx_select",
                    Qwen4ExpIndexerKernels::selectBatch,
                    ctx,
                    ws.wrapIndexScoresBatch,
                    mtp.verifyInfo,
                    ws.wrapIndexDenseRows,
                    ws.wrapBlockTable,
                    ws.wrapIndexTableBatch,
                    ws.wrapIndexSelectedBatch,
                    ratio,
                    budget,
                    blocks,
                    kvLayerArg,
                    kvDim,
                    state.kvBlockCfg,
                    state.kvBlockStride);
            scheduler.addWorkerGrid(
                    gDot + lp + "idx_select", groupsGrid(maxV, Qwen4ExpIndexerKernels.LOCAL));
        }

        boolean quantXb =
                dp4a
                        && packedScratchHolds(dim, config)
                        && (usesDp4aNormed(weights.wqLayered[l], dim, config.queryGateDim())
                                || usesDp4aNormed(weights.wkLayered[l], dim, kvDim)
                                || usesDp4aNormed(weights.wvLayered[l], dim, kvDim));
        if (quantXb) {
            appendQuantizeBatch(
                    tg, scheduler, gDot, lp + "attn_frame_q8", ctx, mtp.verifyXb, mtp, dim, maxV);
        }

        addSmallBatchTrunkProj(
                tg,
                scheduler,
                gDot,
                lp + "attn_q",
                ctx,
                weights.wqLayered[l],
                mtp.verifyXb,
                mtp.verifyQGate,
                dim,
                config.queryGateDim(),
                0,
                mtp,
                quantXb,
                true,
                false);
        addSmallBatchTrunkProj(
                tg,
                scheduler,
                gDot,
                lp + "attn_k",
                ctx,
                weights.wkLayered[l],
                mtp.verifyXb,
                mtp.verifyK,
                dim,
                kvDim,
                0,
                mtp,
                quantXb,
                true,
                false);
        addSmallBatchTrunkProj(
                tg,
                scheduler,
                gDot,
                lp + "attn_v",
                ctx,
                weights.wvLayered[l],
                mtp.verifyXb,
                mtp.verifyV,
                dim,
                kvDim,
                0,
                mtp,
                quantXb,
                true,
                false);

        tg.task(
                lp + "split_qg",
                Qwen35BatchKernels::splitQueryGateBatch,
                ctx,
                mtp.verifyQGate,
                mtp.verifyAttnQ,
                mtp.verifyAttnGate,
                heads,
                headDim,
                mtp.verifyInfo);
        scheduler.addWorkerGrid(gDot + lp + "split_qg", elemGrid(maxV * attnDim));

        tg.task(
                lp + "q_norm",
                Qwen4ExpMtpKernels::rmsNormHeadsSharedGamma,
                ctx,
                mtp.verifyAttnQ,
                weights.attnQNorm[l].asFloatArray(),
                heads,
                headDim,
                eps,
                mtp.verifyInfo);
        tg.task(
                lp + "k_norm",
                Qwen4ExpMtpKernels::rmsNormHeadsSharedGamma,
                ctx,
                mtp.verifyK,
                weights.attnKNorm[l].asFloatArray(),
                kvHeads,
                headDim,
                eps,
                mtp.verifyInfo);
        scheduler.addWorkerGrid(
                gDot + lp + "q_norm", groupsGrid(maxV * heads, Qwen4ExpMtpKernels.ATTN_LOCAL));
        scheduler.addWorkerGrid(
                gDot + lp + "k_norm", groupsGrid(maxV * kvHeads, Qwen4ExpMtpKernels.ATTN_LOCAL));

        tg.task(
                lp + "rope",
                Qwen35BatchKernels::ropeNeoxPartialBatch,
                ctx,
                mtp.verifyInfo,
                mtp.verifyAttnQ,
                mtp.verifyK,
                weights.freq_cis_realFlat.asFloatArray(),
                weights.freq_cis_imagFlat.asFloatArray(),
                heads,
                kvHeads,
                headDim,
                config.ropeDimensionCount());
        scheduler.addWorkerGrid(
                gDot + lp + "rope", elemGrid(maxV * heads * (config.ropeDimensionCount() / 2)));

        IntArray denseControl = sparse ? ws.wrapIndexDenseRows : mtp.verifyInfo;
        if (state.usesQ8_0KeyValueCache()) {
            ByteArray kc = ws.wrapKeyCacheQ8PerLayer[kvLayer];
            ByteArray vc = ws.wrapValueCacheQ8PerLayer[kvLayer];
            tg.task(
                    lp + "kv_append",
                    Qwen35Q8KvKernels::appendKeyValueBatchQ8_0Paged,
                    ctx,
                    mtp.verifyInfo,
                    mtp.verifyK,
                    mtp.verifyV,
                    kc,
                    vc,
                    ws.wrapBlockTable,
                    kvDim,
                    kvLayerArg,
                    state.kvBlockCfg,
                    state.kvBlockStride);
            scheduler.addWorkerGrid(
                    gDot + lp + "kv_append",
                    groupsGrid(maxV * (kvDim >>> 5), Qwen35Q8KvKernels.WARP));

            tg.task(
                    lp + "attn_dense",
                    Qwen35Q8KvKernels::attentionBatchDenseQ8_0Paged,
                    ctx,
                    denseControl,
                    mtp.verifyAttnQ,
                    kc,
                    vc,
                    mtp.verifyXb,
                    heads,
                    headDim,
                    kvDim,
                    config.kvMul(),
                    kvLayerArg,
                    ws.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride);
            scheduler.addWorkerGrid(
                    gDot + lp + "attn_dense", groupsGrid(maxV * heads, Qwen35Q8KvKernels.WARP));

            if (sparse) {
                int ratio = hp.compressRatio(l);
                int budget = hp.indexerTopK() / ratio;
                tg.task(
                        lp + "attn_sparse",
                        Qwen35Q8KvKernels::attentionBatchSparseQ8_0,
                        ctx,
                        mtp.verifyInfo,
                        ws.wrapIndexDenseRows,
                        mtp.verifyAttnQ,
                        kc,
                        vc,
                        ws.wrapIndexTableBatch,
                        ws.wrapIndexSelectedBatch,
                        mtp.verifyXb,
                        heads,
                        headDim,
                        kvDim,
                        config.kvMul(),
                        ratio,
                        budget);
                scheduler.addWorkerGrid(
                        gDot + lp + "attn_sparse",
                        groupsGrid(maxV * heads, Qwen35Q8KvKernels.WARP));
            }
        } else if (state.usesFp16KeyValueCache()) {
            HalfFloatArray kc =
                    state.usesPerLayerKeyValueCache()
                            ? ws.wrapKeyCacheFP16PerLayer[kvLayer]
                            : ws.wrapKeyCacheFP16;
            HalfFloatArray vc =
                    state.usesPerLayerKeyValueCache()
                            ? ws.wrapValueCacheFP16PerLayer[kvLayer]
                            : ws.wrapValueCacheFP16;
            tg.task(
                    lp + "kv_append",
                    Qwen35BatchKernels::appendKeyValueBatchFP16Paged,
                    ctx,
                    mtp.verifyInfo,
                    mtp.verifyK,
                    mtp.verifyV,
                    kc,
                    vc,
                    ws.wrapBlockTable,
                    kvDim,
                    kvLayerArg,
                    state.kvBlockCfg,
                    state.kvBlockStride);
            scheduler.addWorkerGrid(gDot + lp + "kv_append", elemGrid(maxV * kvDim));

            if (headDim == 256) {
                tg.task(
                        lp + "attn_dense",
                        Qwen4ExpMtpKernels::verifyAttentionFP16PagedWarp256,
                        ctx,
                        mtp.verifyAttnQ,
                        kc,
                        vc,
                        mtp.verifyXb,
                        ws.wrapBlockTable,
                        heads,
                        config.kvMul(),
                        kvDim,
                        layerOff,
                        state.kvBlockCfg,
                        state.kvBlockStride,
                        denseControl);
                scheduler.addWorkerGrid(gDot + lp + "attn_dense", groupsGrid(maxV * heads, 32));
            } else {
                tg.task(
                        lp + "attn_dense",
                        Qwen4ExpMtpKernels::verifyAttentionFP16Paged,
                        ctx,
                        mtp.verifyAttnQ,
                        kc,
                        vc,
                        mtp.verifyXb,
                        ws.wrapBlockTable,
                        heads,
                        config.kvMul(),
                        headDim,
                        kvDim,
                        layerOff,
                        state.kvBlockCfg,
                        state.kvBlockStride,
                        denseControl);
                scheduler.addWorkerGrid(
                        gDot + lp + "attn_dense",
                        groupsGrid(maxV * heads, Qwen4ExpMtpKernels.ATTN_LOCAL));
            }

            if (sparse) {
                int ratio = hp.compressRatio(l);
                int budget = hp.indexerTopK() / ratio;
                tg.task(
                        lp + "attn_sparse",
                        Qwen4ExpIndexerKernels::attentionBatch,
                        ctx,
                        mtp.verifyInfo,
                        ws.wrapIndexDenseRows,
                        mtp.verifyAttnQ,
                        kc,
                        vc,
                        ws.wrapIndexTableBatch,
                        ws.wrapIndexSelectedBatch,
                        mtp.verifyXb,
                        heads,
                        headDim,
                        kvDim,
                        config.kvMul(),
                        ratio,
                        budget);
                scheduler.addWorkerGrid(gDot + lp + "attn_sparse", groupsGrid(maxV * heads, 32));
            }
        } else {
            tg.task(
                    lp + "kv_append",
                    Qwen35BatchKernels::appendKeyValueBatchPaged,
                    ctx,
                    mtp.verifyInfo,
                    mtp.verifyK,
                    mtp.verifyV,
                    ws.wrapKeyCache,
                    ws.wrapValueCache,
                    ws.wrapBlockTable,
                    kvDim,
                    kvLayerArg,
                    state.kvBlockCfg,
                    state.kvBlockStride);
            scheduler.addWorkerGrid(gDot + lp + "kv_append", elemGrid(maxV * kvDim));

            tg.task(
                    lp + "attn_dense",
                    Qwen4ExpMtpKernels::verifyAttentionFP32Paged,
                    ctx,
                    mtp.verifyAttnQ,
                    ws.wrapKeyCache,
                    ws.wrapValueCache,
                    mtp.verifyXb,
                    ws.wrapBlockTable,
                    heads,
                    config.kvMul(),
                    headDim,
                    kvDim,
                    layerOff,
                    state.kvBlockCfg,
                    state.kvBlockStride,
                    mtp.verifyInfo);
            scheduler.addWorkerGrid(
                    gDot + lp + "attn_dense",
                    groupsGrid(maxV * heads, Qwen4ExpMtpKernels.ATTN_LOCAL));
        }

        tg.task(
                lp + "attn_gate",
                Qwen35BatchKernels::applyOutputGateBatch,
                ctx,
                mtp.verifyXb,
                mtp.verifyAttnGate,
                attnDim,
                mtp.verifyInfo);
        scheduler.addWorkerGrid(gDot + lp + "attn_gate", elemGrid(maxV * attnDim));

        boolean quantAttnOut =
                dp4a
                        && packedScratchHolds(attnDim, config)
                        && usesDp4aAttnOut(weights.woLayered[l], attnDim, dim);
        if (quantAttnOut) {
            appendQuantizeBatch(
                    tg, scheduler, gDot, lp + "attn_out_q8", ctx, mtp.verifyXb, mtp, attnDim, maxV);
        }

        addSmallBatchTrunkProj(
                tg,
                scheduler,
                gDot,
                lp + "attn_out",
                ctx,
                weights.woLayered[l],
                mtp.verifyXb,
                mtp.verifyBlockOut,
                attnDim,
                dim,
                0,
                mtp,
                quantAttnOut,
                false,
                false);
    }

    private static ImmutableTaskGraph buildVerifyLogits(
            KernelContext ctx,
            TornadoWorkspace ws,
            Qwen4ExpTornadoWeights weights,
            Qwen35Configuration config,
            Qwen4ExpHyperparameters hp,
            Qwen4ExpMtpWorkspace mtp,
            String lastVerifyGroup,
            int tieBreakSmallestIdx,
            Map<Object, String> owners,
            GridScheduler scheduler) {
        String gDot = VERIFY_LOGITS + ".";
        int dim = config.dim();
        int hc = hp.hcCount();
        int lowRank = hp.hcLowRank();
        int maxV = mtp.maxVerifyRows;

        TaskGraph tg = new TaskGraph(VERIFY_LOGITS);
        tg.consumeFromDevice(
                owners.get(ctx),
                ctx,
                mtp.verifyInfo,
                mtp.verifyHcNormed,
                mtp.verifyHcLow,
                mtp.verifyHcGate,
                mtp.verifyX);
        tg.consumeFromDevice(lastVerifyGroup, mtp.verifyHcResidual);
        Object[] headWeights =
                UnifiedMemoryWeights.consume(
                        tg,
                        ws,
                        weights.hcHead.norm().deviceArray(),
                        weights.hcHead.down().deviceArray(),
                        weights.hcHead.up().deviceArray(),
                        weights.wclsByteArray.deviceArray());
        if (headWeights.length > 0) {
            tg.consumeFromDevice(GraphNames.LOGITS, headWeights);
        }
        tg.transferToDevice(DataTransferMode.FIRST_EXECUTION, mtp.verifyLogits, mtp.verifyArgmax);

        addHcMix(
                tg,
                scheduler,
                gDot,
                "head_",
                ctx,
                weights.hcHead,
                mtp.verifyHcResidual,
                mtp.verifyHcNormed,
                mtp.verifyHcLow,
                mtp.verifyHcGate,
                null,
                mtp.verifyX,
                null,
                dim,
                hc,
                lowRank,
                config.rmsNormEps(),
                maxV,
                mtp.verifyInfo,
                false);

        addSmallBatchProj(
                tg,
                scheduler,
                gDot,
                "lm_head",
                ctx,
                weights.wclsByteArray,
                mtp.verifyX,
                mtp.verifyLogits,
                dim,
                config.vocabularySize(),
                0,
                mtp.verifyInfo);

        tg.task(
                "argmax",
                Qwen4ExpMtpKernels::argmaxRows,
                ctx,
                mtp.verifyLogits,
                mtp.verifyArgmax,
                config.vocabularySize(),
                mtp.verifyInfo,
                tieBreakSmallestIdx);
        scheduler.addWorkerGrid(gDot + "argmax", groupsGrid(maxV, Qwen4ExpMtpKernels.LOCAL));

        tg.persistOnDevice(mtp.verifyLogits);
        tg.transferToHost(DataTransferMode.EVERY_EXECUTION, mtp.verifyArgmax);
        return tg.snapshot();
    }

    private static ImmutableTaskGraph buildCopyPrefillHc(
            KernelContext ctx,
            Qwen4ExpState state,
            Qwen4ExpMtpWorkspace mtp,
            String lastBatchLayer,
            Map<Object, String> owners,
            GridScheduler scheduler) {
        TaskGraph tg = new TaskGraph(COPY_PREFILL_HC);
        tg.consumeFromDevice(owners.get(ctx), ctx);
        tg.consumeFromDevice(lastBatchLayer, state.workspace.wrapHcResidualBatch);
        tg.transferToDevice(DataTransferMode.FIRST_EXECUTION, mtp.mtpHIn);
        tg.transferToDevice(DataTransferMode.EVERY_EXECUTION, mtp.copyHcInfo);
        tg.task(
                "copy",
                Qwen4ExpMtpKernels::copyHcRows,
                ctx,
                state.workspace.wrapHcResidualBatch,
                mtp.mtpHIn,
                mtp.hcDim,
                mtp.copyHcInfo);
        scheduler.addWorkerGrid(COPY_PREFILL_HC + ".copy", elemGrid(mtp.maxVerifyRows * mtp.hcDim));
        tg.persistOnDevice(mtp.mtpHIn);
        return tg.snapshot();
    }

    private static ImmutableTaskGraph buildCopyVerifyHc(
            KernelContext ctx,
            Qwen4ExpMtpWorkspace mtp,
            String lastVerifyGroup,
            Map<Object, String> owners,
            GridScheduler scheduler) {
        TaskGraph tg = new TaskGraph(COPY_VERIFY_HC);
        tg.consumeFromDevice(owners.get(ctx), ctx);
        tg.consumeFromDevice(lastVerifyGroup, mtp.verifyHcResidual);
        tg.consumeFromDevice(COPY_PREFILL_HC, mtp.mtpHIn);
        tg.transferToDevice(DataTransferMode.EVERY_EXECUTION, mtp.copyHcInfo);
        tg.task(
                "copy",
                Qwen4ExpMtpKernels::copyHcRows,
                ctx,
                mtp.verifyHcResidual,
                mtp.mtpHIn,
                mtp.hcDim,
                mtp.copyHcInfo);
        scheduler.addWorkerGrid(COPY_VERIFY_HC + ".copy", elemGrid(mtp.maxVerifyRows * mtp.hcDim));
        tg.persistOnDevice(mtp.mtpHIn);
        return tg.snapshot();
    }

    private static ImmutableTaskGraph buildChainHc(
            KernelContext ctx,
            Qwen4ExpMtpWorkspace mtp,
            Map<Object, String> owners,
            GridScheduler scheduler) {
        TaskGraph tg = new TaskGraph(CHAIN_HC);
        tg.consumeFromDevice(owners.get(ctx), ctx);
        tg.transferToDevice(DataTransferMode.FIRST_EXECUTION, mtp.mtpHcResidual);
        tg.consumeFromDevice(COPY_PREFILL_HC, mtp.mtpHIn);
        tg.task(
                "copy",
                Qwen4ExpMtpKernels::copyVector,
                ctx,
                mtp.mtpHcResidual,
                mtp.mtpHIn,
                mtp.hcDim);
        scheduler.addWorkerGrid(CHAIN_HC + ".copy", elemGrid(mtp.hcDim));
        tg.persistOnDevice(mtp.mtpHIn, mtp.mtpHcResidual);
        return tg.snapshot();
    }

    private static ImmutableTaskGraph buildKvUpdate(
            KernelContext ctx,
            TornadoWorkspace ws,
            Qwen4ExpTornadoWeights weights,
            Qwen35Configuration config,
            Qwen4ExpHyperparameters hp,
            Qwen4ExpMtpWorkspace mtp,
            String freqOwner,
            Map<Object, String> owners,
            GridScheduler scheduler) {
        Qwen4ExpTornadoWeights.Nextn nextn = weights.nextn;
        int b = nextn.blockIndex();
        String gDot = KV_UPDATE + ".";
        int dim = config.dim();
        int hc = hp.hcCount();
        int lowRank = hp.hcLowRank();
        int kvHeads = config.numberOfKeyValueHeads();
        int headDim = config.numberOfHeadsKey();
        int kvDim = config.kvDim();
        int maxV = mtp.maxVerifyRows;
        float eps = config.rmsNormEps();

        TaskGraph tg = new TaskGraph(KV_UPDATE);
        Set<Object> bound = new LinkedHashSet<>();
        Set<Object> persist = new LinkedHashSet<>();
        bindOwned(
                tg,
                KV_UPDATE,
                owners,
                bound,
                persist,
                ctx,
                mtp.verifyHcNormed,
                mtp.verifyHcLow,
                mtp.verifyHcGate,
                mtp.verifyXb,
                mtp.verifyK,
                mtp.verifyV);
        tg.consumeFromDevice(COPY_PREFILL_HC, mtp.mtpHIn);
        tg.consumeFromDevice(CHAIN_HC, mtp.mtpHcResidual);
        if (freqOwner != null) {
            tg.consumeFromDevice(
                    freqOwner,
                    weights.freq_cis_realFlat.deviceArray(),
                    weights.freq_cis_imagFlat.deviceArray());
        } else {
            tg.transferToDevice(
                    DataTransferMode.FIRST_EXECUTION,
                    weights.freq_cis_realFlat.deviceArray(),
                    weights.freq_cis_imagFlat.deviceArray());
        }
        boolean nextnSparse =
                mtp.mtpIndexBlocks > 0 && nextn.indexer() != null && nextn.compressRatio() > 0;
        List<Object> kvOwnedWorkspace = new ArrayList<>();
        kvOwnedWorkspace.add(mtp.mtpKeyCache);
        kvOwnedWorkspace.add(mtp.mtpValueCache);
        kvOwnedWorkspace.add(mtp.mtpENorm);
        kvOwnedWorkspace.add(mtp.mtpHNorm);
        kvOwnedWorkspace.add(mtp.mtpEhConcat);
        if (nextnSparse) {
            kvOwnedWorkspace.add(mtp.mtpIndexRing);
            kvOwnedWorkspace.add(mtp.mtpIndexBlockKeys);
            kvOwnedWorkspace.add(mtp.mtpIndexKey);
        }
        List<Object> kvOwnedWeights = new ArrayList<>();
        kvOwnedWeights.add(nextn.enorm().deviceArray());
        kvOwnedWeights.add(nextn.hnorm().deviceArray());
        kvOwnedWeights.add(nextn.ehProj().deviceArray());
        kvOwnedWeights.add(nextn.hcAttn().norm().deviceArray());
        kvOwnedWeights.add(nextn.hcAttn().down().deviceArray());
        kvOwnedWeights.add(nextn.hcAttn().up().deviceArray());
        kvOwnedWeights.add(weights.wkLayered[b].deviceArray());
        kvOwnedWeights.add(weights.wvLayered[b].deviceArray());
        kvOwnedWeights.add(weights.attnKNorm[b].deviceArray());
        if (nextnSparse) {
            kvOwnedWeights.add(nextn.indexer().key().deviceArray());
            kvOwnedWeights.add(nextn.indexer().keyNorm().deviceArray());
        }
        tg.transferToDevice(DataTransferMode.FIRST_EXECUTION, kvOwnedWorkspace.toArray());
        Object[] kvUploadedWeights = UnifiedMemoryWeights.upload(tg, ws, kvOwnedWeights.toArray());
        tg.transferToDevice(DataTransferMode.EVERY_EXECUTION, mtp.kvUpdateInfo, mtp.mtpEmbed);

        appendEhFusion(tg, scheduler, gDot, ctx, nextn, mtp, dim, hc, eps, maxV, mtp.kvUpdateInfo);

        addHcMix(
                tg,
                scheduler,
                gDot,
                "hc_attn_",
                ctx,
                nextn.hcAttn(),
                mtp.mtpHcResidual,
                mtp.verifyHcNormed,
                mtp.verifyHcLow,
                mtp.verifyHcGate,
                null,
                mtp.verifyXb,
                null,
                dim,
                hc,
                lowRank,
                eps,
                maxV,
                mtp.kvUpdateInfo,
                false);

        if (nextnSparse) {
            int idxDim = hp.indexerHeadDim();
            addSmallBatchProj(
                    tg,
                    scheduler,
                    gDot,
                    "idx_k",
                    ctx,
                    nextn.indexer().key(),
                    mtp.verifyXb,
                    mtp.mtpIndexKey,
                    dim,
                    idxDim,
                    0,
                    mtp.kvUpdateInfo);
            tg.task(
                    "idx_bkey",
                    Qwen4ExpMtpKernels::mtpIndexBlockKeyUpdate,
                    ctx,
                    mtp.mtpIndexKey,
                    mtp.mtpIndexRing,
                    nextn.indexer().keyNorm().asFloatArray(),
                    weights.freq_cis_realFlat.asFloatArray(),
                    weights.freq_cis_imagFlat.asFloatArray(),
                    mtp.mtpIndexBlockKeys,
                    mtp.kvUpdateInfo,
                    idxDim,
                    nextn.compressRatio(),
                    config.ropeDimensionCount(),
                    eps);
            scheduler.addWorkerGrid(
                    gDot + "idx_bkey", groupsGrid(1, Qwen4ExpMtpKernels.ATTN_LOCAL));
        }

        addSmallBatchProj(
                tg,
                scheduler,
                gDot,
                "attn_k",
                ctx,
                weights.wkLayered[b],
                mtp.verifyXb,
                mtp.verifyK,
                dim,
                kvDim,
                0,
                mtp.kvUpdateInfo);
        addSmallBatchProj(
                tg,
                scheduler,
                gDot,
                "attn_v",
                ctx,
                weights.wvLayered[b],
                mtp.verifyXb,
                mtp.verifyV,
                dim,
                kvDim,
                0,
                mtp.kvUpdateInfo);

        tg.task(
                "k_norm",
                Qwen4ExpMtpKernels::rmsNormHeadsSharedGamma,
                ctx,
                mtp.verifyK,
                weights.attnKNorm[b].asFloatArray(),
                kvHeads,
                headDim,
                eps,
                mtp.kvUpdateInfo);
        scheduler.addWorkerGrid(
                gDot + "k_norm", groupsGrid(maxV * kvHeads, Qwen4ExpMtpKernels.ATTN_LOCAL));

        // Rotate verifyK in-place using heads = kvHeads and keyValueHeads = 0 (no Q tensor needed).
        tg.task(
                "k_rope",
                Qwen35BatchKernels::ropeNeoxPartialBatch,
                ctx,
                mtp.kvUpdateInfo,
                mtp.verifyK,
                mtp.verifyK,
                weights.freq_cis_realFlat.asFloatArray(),
                weights.freq_cis_imagFlat.asFloatArray(),
                kvHeads,
                0,
                headDim,
                config.ropeDimensionCount());
        scheduler.addWorkerGrid(
                gDot + "k_rope", elemGrid(maxV * kvHeads * (config.ropeDimensionCount() / 2)));

        tg.task(
                "kv_append",
                Qwen4ExpMtpKernels::mtpAppendKeyValueFP16,
                ctx,
                mtp.verifyK,
                mtp.verifyV,
                mtp.mtpKeyCache,
                mtp.mtpValueCache,
                kvDim,
                mtp.kvUpdateInfo);
        scheduler.addWorkerGrid(gDot + "kv_append", elemGrid(maxV * kvDim));

        tg.persistOnDevice(kvOwnedWorkspace.toArray());
        if (kvUploadedWeights.length > 0) {
            tg.persistOnDevice(kvUploadedWeights);
        }
        tg.persistOnDevice(mtp.mtpHcResidual);
        return tg.snapshot();
    }

    private static ImmutableTaskGraph buildDraft(
            KernelContext ctx,
            TornadoWorkspace ws,
            Qwen4ExpTornadoWeights weights,
            Qwen35Configuration config,
            Qwen35Experts experts,
            Qwen4ExpHyperparameters hp,
            Qwen4ExpMtpWorkspace mtp,
            String freqOwner,
            int tieBreakSmallestIdx,
            Map<Object, String> owners,
            GridScheduler scheduler) {
        Qwen4ExpTornadoWeights.Nextn nextn = weights.nextn;
        int b = nextn.blockIndex();
        Qwen35ExpertWeights<TornadoTensor> expW = weights.experts();
        String gDot = DRAFT + ".";
        int dim = config.dim();
        int hc = hp.hcCount();
        int hcDim = hp.hcDim(dim);
        int lowRank = hp.hcLowRank();
        int heads = config.numberOfHeads();
        int kvHeads = config.numberOfKeyValueHeads();
        int headDim = config.numberOfHeadsKey();
        int kvDim = config.kvDim();
        int attnDim = config.attentionOutputInputDim();
        float eps = config.rmsNormEps();

        TaskGraph tg = new TaskGraph(DRAFT);
        Set<Object> bound = new LinkedHashSet<>();
        Set<Object> persist = new LinkedHashSet<>();
        bindOwned(
                tg,
                DRAFT,
                owners,
                bound,
                persist,
                ctx,
                mtp.verifyHcNormed,
                mtp.verifyHcLow,
                mtp.verifyHcGate,
                mtp.verifyHcInject,
                mtp.verifyXb,
                mtp.verifyBlockOut,
                mtp.verifyQGate,
                mtp.verifyAttnQ,
                mtp.verifyAttnGate,
                mtp.verifyK,
                mtp.verifyV,
                mtp.verifyRouterLogits,
                mtp.verifySharedGate,
                mtp.verifySelectedExperts,
                mtp.verifyRoutingWeights,
                mtp.verifyMoeHidden,
                mtp.verifySharedHidden);
        if (experts.sharedHiddenDim() > 0) {
            DataType gType = expW.sharedGate()[b].dataType();
            DataType uType = expW.sharedUp()[b].dataType();
            DataType dType = expW.sharedDown()[b].dataType();
            if (!((gType == DataType.Q8_0 && uType == DataType.Q8_0)
                    || (gType == DataType.Q4_0 && uType == DataType.Q4_0))) {
                bindOwned(tg, DRAFT, owners, bound, persist, mtp.verifySharedUp);
            }
            if (dType != DataType.Q8_0 && dType != DataType.Q4_0) {
                bindOwned(tg, DRAFT, owners, bound, persist, mtp.verifySharedOut);
            }
        }
        boolean nextnSparse =
                mtp.mtpIndexBlocks > 0 && nextn.indexer() != null && nextn.compressRatio() > 0;
        tg.consumeFromDevice(COPY_PREFILL_HC, mtp.mtpHIn);
        tg.consumeFromDevice(CHAIN_HC, mtp.mtpHcResidual);
        List<Object> fromKvWorkspace = new ArrayList<>();
        fromKvWorkspace.add(mtp.mtpKeyCache);
        fromKvWorkspace.add(mtp.mtpValueCache);
        fromKvWorkspace.add(mtp.mtpENorm);
        fromKvWorkspace.add(mtp.mtpHNorm);
        fromKvWorkspace.add(mtp.mtpEhConcat);
        if (nextnSparse) {
            fromKvWorkspace.add(mtp.mtpIndexRing);
            fromKvWorkspace.add(mtp.mtpIndexBlockKeys);
            fromKvWorkspace.add(mtp.mtpIndexKey);
        }
        tg.consumeFromDevice(KV_UPDATE, fromKvWorkspace.toArray());
        List<Object> fromKvWeights = new ArrayList<>();
        fromKvWeights.add(nextn.enorm().deviceArray());
        fromKvWeights.add(nextn.hnorm().deviceArray());
        fromKvWeights.add(nextn.ehProj().deviceArray());
        fromKvWeights.add(nextn.hcAttn().norm().deviceArray());
        fromKvWeights.add(nextn.hcAttn().down().deviceArray());
        fromKvWeights.add(nextn.hcAttn().up().deviceArray());
        fromKvWeights.add(weights.wkLayered[b].deviceArray());
        fromKvWeights.add(weights.wvLayered[b].deviceArray());
        fromKvWeights.add(weights.attnKNorm[b].deviceArray());
        if (nextnSparse) {
            fromKvWeights.add(nextn.indexer().key().deviceArray());
            fromKvWeights.add(nextn.indexer().keyNorm().deviceArray());
        }
        Object[] kvDeviceWeights = UnifiedMemoryWeights.consume(tg, ws, fromKvWeights.toArray());
        if (kvDeviceWeights.length > 0) {
            tg.consumeFromDevice(KV_UPDATE, kvDeviceWeights);
        }
        if (freqOwner != null) {
            tg.consumeFromDevice(
                    freqOwner,
                    weights.freq_cis_realFlat.deviceArray(),
                    weights.freq_cis_imagFlat.deviceArray());
        } else {
            tg.consumeFromDevice(
                    KV_UPDATE,
                    weights.freq_cis_realFlat.deviceArray(),
                    weights.freq_cis_imagFlat.deviceArray());
        }
        Object[] wclsDevice =
                UnifiedMemoryWeights.consume(tg, ws, weights.wclsByteArray.deviceArray());
        if (wclsDevice.length > 0) {
            tg.consumeFromDevice(GraphNames.LOGITS, wclsDevice);
        }
        List<Object> draftOwnedWorkspace = new ArrayList<>();
        draftOwnedWorkspace.add(mtp.mtpLogits);
        draftOwnedWorkspace.add(mtp.mtpArgmax);
        if (nextnSparse) {
            draftOwnedWorkspace.add(mtp.mtpIndexRingDraft);
            draftOwnedWorkspace.add(mtp.mtpIndexQuery);
            draftOwnedWorkspace.add(mtp.mtpIndexScores);
            draftOwnedWorkspace.add(mtp.mtpIndexTable);
            draftOwnedWorkspace.add(mtp.mtpIndexSelected);
        }
        List<Object> draftOwnedWeights = new ArrayList<>();
        draftOwnedWeights.add(nextn.hcAttn().inject().deviceArray());
        draftOwnedWeights.add(nextn.hcFfn().norm().deviceArray());
        draftOwnedWeights.add(nextn.hcFfn().down().deviceArray());
        draftOwnedWeights.add(nextn.hcFfn().up().deviceArray());
        draftOwnedWeights.add(nextn.hcFfn().inject().deviceArray());
        draftOwnedWeights.add(nextn.hcHead().norm().deviceArray());
        draftOwnedWeights.add(nextn.hcHead().down().deviceArray());
        draftOwnedWeights.add(nextn.hcHead().up().deviceArray());
        draftOwnedWeights.add(weights.wqLayered[b].deviceArray());
        draftOwnedWeights.add(weights.woLayered[b].deviceArray());
        draftOwnedWeights.add(weights.attnQNorm[b].deviceArray());
        draftOwnedWeights.add(expW.router()[b].deviceArray());
        draftOwnedWeights.add(expW.sharedGateInput()[b].deviceArray());
        draftOwnedWeights.add(expW.gateExperts()[b].deviceArray());
        draftOwnedWeights.add(expW.upExperts()[b].deviceArray());
        draftOwnedWeights.add(expW.downExperts()[b].deviceArray());
        draftOwnedWeights.add(expW.sharedGate()[b].deviceArray());
        draftOwnedWeights.add(expW.sharedUp()[b].deviceArray());
        draftOwnedWeights.add(expW.sharedDown()[b].deviceArray());
        if (nextnSparse) {
            draftOwnedWeights.add(nextn.indexer().query().deviceArray());
            draftOwnedWeights.add(nextn.indexer().queryNorm().deviceArray());
        }
        tg.transferToDevice(DataTransferMode.FIRST_EXECUTION, draftOwnedWorkspace.toArray());
        UnifiedMemoryWeights.upload(tg, ws, draftOwnedWeights.toArray());
        tg.transferToDevice(DataTransferMode.EVERY_EXECUTION, mtp.draftInfo, mtp.mtpEmbed);

        appendEhFusion(tg, scheduler, gDot, ctx, nextn, mtp, dim, hc, eps, 1, mtp.draftInfo);

        // blk.40 attention
        addHcMix(
                tg,
                scheduler,
                gDot,
                "hc_attn_",
                ctx,
                nextn.hcAttn(),
                mtp.mtpHcResidual,
                mtp.verifyHcNormed,
                mtp.verifyHcLow,
                mtp.verifyHcGate,
                mtp.verifyHcInject,
                mtp.verifyXb,
                mtp.verifyBlockOut,
                dim,
                hc,
                lowRank,
                eps,
                1,
                mtp.draftInfo,
                true);

        if (nextnSparse) {
            int idxHeads = hp.indexerHeads();
            int idxDim = hp.indexerHeadDim();
            int ratio = nextn.compressRatio();
            int budget = hp.indexerTopK() / ratio;
            addSmallBatchProj(
                    tg,
                    scheduler,
                    gDot,
                    "idx_q",
                    ctx,
                    nextn.indexer().query(),
                    mtp.verifyXb,
                    mtp.mtpIndexQuery,
                    dim,
                    idxHeads * idxDim,
                    0,
                    mtp.draftInfo);
            addSmallBatchProj(
                    tg,
                    scheduler,
                    gDot,
                    "idx_k",
                    ctx,
                    nextn.indexer().key(),
                    mtp.verifyXb,
                    mtp.mtpIndexKey,
                    dim,
                    idxDim,
                    0,
                    mtp.draftInfo);
            tg.task(
                    "idx_bkey",
                    Qwen4ExpMtpKernels::mtpIndexBlockKeyDraft,
                    ctx,
                    mtp.mtpIndexKey,
                    mtp.mtpIndexRing,
                    mtp.mtpIndexRingDraft,
                    nextn.indexer().keyNorm().asFloatArray(),
                    weights.freq_cis_realFlat.asFloatArray(),
                    weights.freq_cis_imagFlat.asFloatArray(),
                    mtp.mtpIndexBlockKeys,
                    mtp.draftInfo,
                    idxDim,
                    ratio,
                    config.ropeDimensionCount(),
                    eps);
            scheduler.addWorkerGrid(
                    gDot + "idx_bkey", groupsGrid(1, Qwen4ExpMtpKernels.ATTN_LOCAL));
            tg.task(
                    "idx_query",
                    Qwen4ExpIndexerKernels::query,
                    ctx,
                    mtp.mtpIndexQuery,
                    nextn.indexer().queryNorm().asFloatArray(),
                    weights.freq_cis_realFlat.asFloatArray(),
                    weights.freq_cis_imagFlat.asFloatArray(),
                    mtp.draftInfo,
                    idxHeads,
                    idxDim,
                    config.ropeDimensionCount(),
                    eps);
            scheduler.addWorkerGrid(
                    gDot + "idx_query", groupsGrid(idxHeads, Qwen4ExpIndexerKernels.LOCAL));
            tg.task(
                    "idx_scores",
                    Qwen4ExpIndexerKernels::scores,
                    ctx,
                    mtp.mtpIndexQuery,
                    mtp.mtpIndexBlockKeys,
                    mtp.mtpIndexScores,
                    mtp.draftInfo,
                    idxHeads,
                    idxDim,
                    ratio,
                    budget,
                    0);
            scheduler.addWorkerGrid(gDot + "idx_scores", elemGrid(mtp.mtpIndexBlocks));
            tg.task(
                    "idx_select",
                    Qwen4ExpMtpKernels::mtpIndexSelectContiguous,
                    ctx,
                    mtp.mtpIndexScores,
                    mtp.draftInfo,
                    mtp.mtpIndexTable,
                    mtp.mtpIndexSelected,
                    ratio,
                    budget);
            scheduler.addWorkerGrid(
                    gDot + "idx_select", groupsGrid(1, Qwen4ExpMtpKernels.ATTN_LOCAL));
        }

        addSmallBatchProj(
                tg,
                scheduler,
                gDot,
                "attn_q",
                ctx,
                weights.wqLayered[b],
                mtp.verifyXb,
                mtp.verifyQGate,
                dim,
                config.queryGateDim(),
                0,
                mtp.draftInfo);
        addSmallBatchProj(
                tg,
                scheduler,
                gDot,
                "attn_k",
                ctx,
                weights.wkLayered[b],
                mtp.verifyXb,
                mtp.verifyK,
                dim,
                kvDim,
                0,
                mtp.draftInfo);
        addSmallBatchProj(
                tg,
                scheduler,
                gDot,
                "attn_v",
                ctx,
                weights.wvLayered[b],
                mtp.verifyXb,
                mtp.verifyV,
                dim,
                kvDim,
                0,
                mtp.draftInfo);

        tg.task(
                "split_qg",
                Qwen35BatchKernels::splitQueryGateBatch,
                ctx,
                mtp.verifyQGate,
                mtp.verifyAttnQ,
                mtp.verifyAttnGate,
                heads,
                headDim,
                mtp.draftInfo);
        scheduler.addWorkerGrid(gDot + "split_qg", elemGrid(attnDim));

        tg.task(
                "q_norm",
                Qwen4ExpMtpKernels::rmsNormHeadsSharedGamma,
                ctx,
                mtp.verifyAttnQ,
                weights.attnQNorm[b].asFloatArray(),
                heads,
                headDim,
                eps,
                mtp.draftInfo);
        tg.task(
                "k_norm",
                Qwen4ExpMtpKernels::rmsNormHeadsSharedGamma,
                ctx,
                mtp.verifyK,
                weights.attnKNorm[b].asFloatArray(),
                kvHeads,
                headDim,
                eps,
                mtp.draftInfo);
        scheduler.addWorkerGrid(gDot + "q_norm", groupsGrid(heads, Qwen4ExpMtpKernels.ATTN_LOCAL));
        scheduler.addWorkerGrid(
                gDot + "k_norm", groupsGrid(kvHeads, Qwen4ExpMtpKernels.ATTN_LOCAL));

        tg.task(
                "rope",
                Qwen35BatchKernels::ropeNeoxPartialBatch,
                ctx,
                mtp.draftInfo,
                mtp.verifyAttnQ,
                mtp.verifyK,
                weights.freq_cis_realFlat.asFloatArray(),
                weights.freq_cis_imagFlat.asFloatArray(),
                heads,
                kvHeads,
                headDim,
                config.ropeDimensionCount());
        scheduler.addWorkerGrid(gDot + "rope", elemGrid(heads * (config.ropeDimensionCount() / 2)));

        tg.task(
                "kv_append",
                Qwen4ExpMtpKernels::mtpAppendKeyValueFP16,
                ctx,
                mtp.verifyK,
                mtp.verifyV,
                mtp.mtpKeyCache,
                mtp.mtpValueCache,
                kvDim,
                mtp.draftInfo);
        scheduler.addWorkerGrid(gDot + "kv_append", elemGrid(kvDim));

        if (nextnSparse) {
            int ratio = nextn.compressRatio();
            if (headDim == 256) {
                tg.task(
                        "attn",
                        Qwen4ExpMtpKernels::mtpAttentionFP16SparseWarp256,
                        ctx,
                        mtp.verifyAttnQ,
                        mtp.verifyAttnGate,
                        mtp.mtpKeyCache,
                        mtp.mtpValueCache,
                        mtp.mtpIndexTable,
                        mtp.mtpIndexSelected,
                        mtp.verifyXb,
                        heads,
                        config.kvMul(),
                        kvDim,
                        ratio);
                scheduler.addWorkerGrid(gDot + "attn", groupsGrid(heads, 32));
            } else {
                tg.task(
                        "attn",
                        Qwen4ExpMtpKernels::mtpAttentionFP16Sparse,
                        ctx,
                        mtp.verifyAttnQ,
                        mtp.verifyAttnGate,
                        mtp.mtpKeyCache,
                        mtp.mtpValueCache,
                        mtp.mtpIndexTable,
                        mtp.mtpIndexSelected,
                        mtp.verifyXb,
                        heads,
                        config.kvMul(),
                        headDim,
                        kvDim,
                        ratio);
                scheduler.addWorkerGrid(
                        gDot + "attn", groupsGrid(heads, Qwen4ExpMtpKernels.ATTN_LOCAL));
            }
        } else if (headDim == 256) {
            tg.task(
                    "attn",
                    Qwen4ExpMtpKernels::mtpAttentionFP16Warp256,
                    ctx,
                    mtp.verifyAttnQ,
                    mtp.verifyAttnGate,
                    mtp.mtpKeyCache,
                    mtp.mtpValueCache,
                    mtp.verifyXb,
                    heads,
                    config.kvMul(),
                    kvDim,
                    mtp.draftInfo);
            scheduler.addWorkerGrid(gDot + "attn", groupsGrid(heads, 32));
        } else {
            tg.task(
                    "attn",
                    Qwen4ExpMtpKernels::mtpAttentionFP16,
                    ctx,
                    mtp.verifyAttnQ,
                    mtp.verifyAttnGate,
                    mtp.mtpKeyCache,
                    mtp.mtpValueCache,
                    mtp.verifyXb,
                    heads,
                    config.kvMul(),
                    headDim,
                    kvDim,
                    mtp.draftInfo);
            scheduler.addWorkerGrid(
                    gDot + "attn", groupsGrid(heads, Qwen4ExpMtpKernels.ATTN_LOCAL));
        }

        addSmallBatchProj(
                tg,
                scheduler,
                gDot,
                "attn_out",
                ctx,
                weights.woLayered[b],
                mtp.verifyXb,
                mtp.verifyBlockOut,
                attnDim,
                dim,
                0,
                mtp.draftInfo);

        tg.task(
                "hc_attn_comb",
                Qwen4ExpKernels::combine,
                ctx,
                mtp.mtpHcResidual,
                mtp.verifyBlockOut,
                mtp.verifyHcInject,
                dim,
                hc,
                mtp.draftInfo);
        scheduler.addWorkerGrid(gDot + "hc_attn_comb", elemGrid(hcDim));

        // blk.40 MoE
        addHcMix(
                tg,
                scheduler,
                gDot,
                "hc_ffn_",
                ctx,
                nextn.hcFfn(),
                mtp.mtpHcResidual,
                mtp.verifyHcNormed,
                mtp.verifyHcLow,
                mtp.verifyHcGate,
                mtp.verifyHcInject,
                mtp.verifyXb,
                mtp.verifyBlockOut,
                dim,
                hc,
                lowRank,
                eps,
                1,
                mtp.draftInfo,
                true);

        appendMoeSmallBatch(
                tg,
                scheduler,
                gDot,
                "",
                ctx,
                experts,
                expW,
                b,
                dim,
                1,
                mtp.verifyXb,
                mtp.verifyBlockOut,
                mtp.verifyRouterLogits,
                mtp.verifySharedGate,
                mtp.verifySelectedExperts,
                mtp.verifyRoutingWeights,
                mtp.verifyMoeHidden,
                mtp.verifySharedHidden,
                mtp.verifySharedUp,
                mtp.verifySharedOut,
                mtp.draftInfo);

        tg.task(
                "hc_ffn_comb",
                Qwen4ExpKernels::combine,
                ctx,
                mtp.mtpHcResidual,
                mtp.verifyBlockOut,
                mtp.verifyHcInject,
                dim,
                hc,
                mtp.draftInfo);
        scheduler.addWorkerGrid(gDot + "hc_ffn_comb", elemGrid(hcDim));

        // blk.40 hc_head + shared lm_head + argmax
        addHcMix(
                tg,
                scheduler,
                gDot,
                "head_",
                ctx,
                nextn.hcHead(),
                mtp.mtpHcResidual,
                mtp.verifyHcNormed,
                mtp.verifyHcLow,
                mtp.verifyHcGate,
                null,
                mtp.verifyBlockOut,
                null,
                dim,
                hc,
                lowRank,
                eps,
                1,
                mtp.draftInfo,
                false);

        addSmallBatchProj(
                tg,
                scheduler,
                gDot,
                "lm_head",
                ctx,
                weights.wclsByteArray,
                mtp.verifyBlockOut,
                mtp.mtpLogits,
                dim,
                config.vocabularySize(),
                0,
                mtp.draftInfo);

        tg.task(
                "argmax",
                Qwen4ExpMtpKernels::argmaxRows,
                ctx,
                mtp.mtpLogits,
                mtp.mtpArgmax,
                config.vocabularySize(),
                mtp.draftInfo,
                tieBreakSmallestIdx);
        scheduler.addWorkerGrid(gDot + "argmax", groupsGrid(1, Qwen4ExpMtpKernels.LOCAL));

        if (nextnSparse) {
            tg.persistOnDevice(
                    mtp.mtpHcResidual,
                    mtp.mtpLogits,
                    mtp.mtpKeyCache,
                    mtp.mtpValueCache,
                    mtp.mtpIndexRing,
                    mtp.mtpIndexRingDraft,
                    mtp.mtpIndexBlockKeys);
        } else {
            tg.persistOnDevice(
                    mtp.mtpHcResidual, mtp.mtpLogits, mtp.mtpKeyCache, mtp.mtpValueCache);
        }
        tg.transferToHost(DataTransferMode.EVERY_EXECUTION, mtp.mtpArgmax);
        return tg.snapshot();
    }

    // ---- shared task-graph builders ------------------------------------------------------------

    private static void appendEhFusion(
            TaskGraph tg,
            GridScheduler scheduler,
            String gDot,
            KernelContext ctx,
            Qwen4ExpTornadoWeights.Nextn nextn,
            Qwen4ExpMtpWorkspace mtp,
            int dim,
            int hc,
            float eps,
            int maxRows,
            IntArray info) {
        if (hc > Qwen4ExpMtpExtension.MAX_HC_STREAMS) {
            throw new UnsupportedOperationException(
                    "qwen4exp MTP eh_proj supports at most "
                            + Qwen4ExpMtpExtension.MAX_HC_STREAMS
                            + " hyper-connection streams (got "
                            + hc
                            + ")");
        }
        tg.task(
                "enorm",
                Qwen4ExpMtpKernels::rmsNormEmbedBatch,
                ctx,
                mtp.mtpEmbed,
                nextn.enorm().asFloatArray(),
                mtp.mtpENorm,
                dim,
                eps,
                info);
        scheduler.addWorkerGrid(gDot + "enorm", groupsGrid(maxRows, Qwen4ExpMtpKernels.LOCAL));

        tg.task(
                "hnorm",
                Qwen4ExpKernels::groupedRmsNorm,
                ctx,
                mtp.mtpHIn,
                nextn.hnorm().asFloatArray(),
                mtp.mtpHNorm,
                dim,
                hc,
                eps,
                info,
                Qwen4ExpMtpKernels.LOCAL);
        scheduler.addWorkerGrid(gDot + "hnorm", groupsGrid(maxRows * hc, Qwen4ExpMtpKernels.LOCAL));

        tg.task(
                "eh_pack",
                Qwen4ExpMtpKernels::packEhConcat,
                ctx,
                mtp.mtpENorm,
                mtp.mtpHNorm,
                mtp.mtpEhConcat,
                dim,
                hc,
                info);
        scheduler.addWorkerGrid(gDot + "eh_pack", elemGrid(maxRows * hc * 2 * dim));

        TornadoTensor eh = nextn.ehProj();
        switch (eh.dataType()) {
            case Q4_0 ->
                    tg.task(
                            "eh_proj",
                            Qwen4ExpMtpKernels::mtpEhProjQ4_0,
                            ctx,
                            mtp.mtpEhConcat,
                            mtp.mtpHcResidual,
                            eh.asByteArray(),
                            dim,
                            hc,
                            info);
            case Q8_0 ->
                    tg.task(
                            "eh_proj",
                            Qwen4ExpMtpKernels::mtpEhProjQ8_0,
                            ctx,
                            mtp.mtpEhConcat,
                            mtp.mtpHcResidual,
                            eh.asByteArray(),
                            dim,
                            hc,
                            info);
            case F16 ->
                    tg.task(
                            "eh_proj",
                            Qwen4ExpMtpKernels::mtpEhProjF16,
                            ctx,
                            mtp.mtpEhConcat,
                            mtp.mtpHcResidual,
                            eh.asHalfFloatArray(),
                            dim,
                            hc,
                            info);
            default ->
                    throw new UnsupportedOperationException(
                            "qwen4exp MTP eh_proj unsupported weight type: " + eh.dataType());
        }
        scheduler.addWorkerGrid(gDot + "eh_proj", warpRowsGrid(dim));
    }

    private static void addHcMix(
            TaskGraph tg,
            GridScheduler scheduler,
            String gDot,
            String prefix,
            KernelContext ctx,
            Qwen4ExpTornadoWeights.HyperConnection w,
            FloatArray residual,
            FloatArray normed,
            FloatArray low,
            FloatArray gate,
            FloatArray injectOut,
            FloatArray xbOut,
            FloatArray zeroOut,
            int dim,
            int hc,
            int lowRank,
            float eps,
            int maxRows,
            IntArray info,
            boolean withInject) {
        int hcDim = hc * dim;
        tg.task(
                prefix + "norm",
                Qwen4ExpKernels::groupedRmsNorm,
                ctx,
                residual,
                w.norm().asFloatArray(),
                normed,
                dim,
                hc,
                eps,
                info,
                Qwen4ExpMtpKernels.LOCAL);
        scheduler.addWorkerGrid(
                gDot + prefix + "norm", groupsGrid(maxRows * hc, Qwen4ExpMtpKernels.LOCAL));

        boolean fusedPair =
                withInject
                        && w.down().dataType() == DataType.Q8_0
                        && w.inject().dataType() == DataType.Q8_0
                        && hcDim >= 1024;
        if (fusedPair) {
            tg.task(
                    prefix + "down_inj",
                    Qwen4ExpMtpKernels::smallBatchMatVecQ8_0PairGroup,
                    ctx,
                    normed,
                    low,
                    w.down().asByteArray(),
                    lowRank,
                    injectOut,
                    w.inject().asByteArray(),
                    hc,
                    hcDim,
                    info);
            scheduler.addWorkerGrid(
                    gDot + prefix + "down_inj", groupsGrid(lowRank + hc, Qwen4ExpMtpKernels.LOCAL));
        } else {
            addSmallBatchProj(
                    tg,
                    scheduler,
                    gDot,
                    prefix + "down",
                    ctx,
                    w.down(),
                    normed,
                    low,
                    hcDim,
                    lowRank,
                    0,
                    info);
        }

        tg.task(prefix + "act", Qwen4ExpKernels::lowActivate, ctx, low, lowRank, 1.0f / hc, info);
        scheduler.addWorkerGrid(gDot + prefix + "act", elemGrid(maxRows * lowRank));

        addSmallBatchProj(
                tg,
                scheduler,
                gDot,
                prefix + "up",
                ctx,
                w.up(),
                low,
                gate,
                lowRank,
                hcDim,
                0,
                info);

        if (zeroOut != null) {
            tg.task(
                    prefix + "coll",
                    Qwen4ExpKernels::collapse,
                    ctx,
                    normed,
                    gate,
                    xbOut,
                    zeroOut,
                    dim,
                    hc,
                    info);
        } else {
            tg.task(
                    prefix + "coll",
                    Qwen4ExpMtpKernels::collapseHeadBatch,
                    ctx,
                    normed,
                    gate,
                    xbOut,
                    dim,
                    hc,
                    info);
        }
        scheduler.addWorkerGrid(gDot + prefix + "coll", elemGrid(maxRows * dim));

        if (withInject && !fusedPair) {
            addSmallBatchProj(
                    tg,
                    scheduler,
                    gDot,
                    prefix + "inj",
                    ctx,
                    w.inject(),
                    normed,
                    injectOut,
                    hcDim,
                    hc,
                    0,
                    info);
        }
    }

    private static void appendMoeSmallBatch(
            TaskGraph tg,
            GridScheduler scheduler,
            String gDot,
            String lp,
            KernelContext ctx,
            Qwen35Experts experts,
            Qwen35ExpertWeights<TornadoTensor> expW,
            int layer,
            int dim,
            int maxRows,
            FloatArray xb,
            FloatArray out,
            FloatArray routerLogits,
            FloatArray sharedGate,
            IntArray selected,
            FloatArray routingWeights,
            FloatArray moeHidden,
            FloatArray sharedHidden,
            FloatArray sharedUp,
            FloatArray sharedOut,
            IntArray info) {
        int nExperts = experts.count();
        int used = experts.used();
        int hidden = experts.hiddenDim();
        int sharedH = experts.sharedHiddenDim();

        tg.task(
                lp + "moe_router",
                Qwen4ExpMtpKernels::routerAndSharedGateSmallBatch,
                ctx,
                xb,
                expW.router()[layer].asFloatArray(),
                expW.sharedGateInput()[layer].asFloatArray(),
                routerLogits,
                sharedGate,
                dim,
                nExperts,
                info);
        scheduler.addWorkerGrid(gDot + lp + "moe_router", warpRowsGrid(nExperts + 1));

        if (nExperts <= 512) {
            tg.task(
                    lp + "moe_topk",
                    Qwen4ExpMtpKernels::routerTopKSmallBatchFast,
                    ctx,
                    routerLogits,
                    selected,
                    routingWeights,
                    nExperts,
                    used,
                    info);
            scheduler.addWorkerGrid(
                    gDot + lp + "moe_topk", groupsGrid(maxRows, Qwen4ExpMtpKernels.ATTN_LOCAL));
        } else {
            tg.task(
                    lp + "moe_topk",
                    Qwen4ExpMtpKernels::routerTopKSmallBatch,
                    ctx,
                    routerLogits,
                    selected,
                    routingWeights,
                    nExperts,
                    used,
                    info);
            scheduler.addWorkerGrid(gDot + lp + "moe_topk", groupsGrid(maxRows, 1));
        }

        TornadoTensor gateE = expW.gateExperts()[layer];
        TornadoTensor upE = expW.upExperts()[layer];
        if (gateE.dataType() != upE.dataType()) {
            throw new UnsupportedOperationException(
                    "qwen4exp MTP block "
                            + layer
                            + " routed expert gate ("
                            + gateE.dataType()
                            + ") and up ("
                            + upE.dataType()
                            + ") must share one representation");
        }
        switch (gateE.dataType()) {
            case IQ4_XS ->
                    tg.task(
                            lp + "moe_gu",
                            Qwen4ExpMtpKernels::expertGateUpIQ4_XSSmallBatch,
                            ctx,
                            xb,
                            moeHidden,
                            gateE.asByteArray(),
                            upE.asByteArray(),
                            selected,
                            dim,
                            hidden,
                            used,
                            info);
            case Q4_0 ->
                    tg.task(
                            lp + "moe_gu",
                            Qwen4ExpMtpKernels::expertGateUpQ4_0SmallBatch,
                            ctx,
                            xb,
                            moeHidden,
                            gateE.asByteArray(),
                            upE.asByteArray(),
                            selected,
                            dim,
                            hidden,
                            used,
                            info);
            case Q8_0 ->
                    tg.task(
                            lp + "moe_gu",
                            Qwen4ExpMtpKernels::expertGateUpQ8_0SmallBatch,
                            ctx,
                            xb,
                            moeHidden,
                            gateE.asByteArray(),
                            upE.asByteArray(),
                            selected,
                            dim,
                            hidden,
                            used,
                            info);
            case Q4_K, Q5_K, Q6_K ->
                    tg.task(
                            lp + "moe_gu",
                            Qwen4ExpMtpKernels::expertGateUpKQuantSmallBatch,
                            ctx,
                            xb,
                            moeHidden,
                            gateE.asByteArray(),
                            upE.asByteArray(),
                            selected,
                            dim,
                            hidden,
                            used,
                            kQuantKind(gateE.dataType()),
                            info);
            default ->
                    throw new UnsupportedOperationException(
                            "qwen4exp MTP routed expert gate/up unsupported type: "
                                    + gateE.dataType());
        }
        scheduler.addWorkerGrid(gDot + lp + "moe_gu", warpRowsGrid(maxRows * used * hidden));

        TornadoTensor downE = expW.downExperts()[layer];
        switch (downE.dataType()) {
            case IQ4_XS ->
                    tg.task(
                            lp + "moe_dn",
                            Qwen4ExpMtpKernels::expertDownIQ4_XSSmallBatch,
                            ctx,
                            moeHidden,
                            out,
                            downE.asByteArray(),
                            selected,
                            routingWeights,
                            dim,
                            hidden,
                            used,
                            info);
            case Q4_0 ->
                    tg.task(
                            lp + "moe_dn",
                            Qwen4ExpMtpKernels::expertDownQ4_0SmallBatch,
                            ctx,
                            moeHidden,
                            out,
                            downE.asByteArray(),
                            selected,
                            routingWeights,
                            dim,
                            hidden,
                            used,
                            info);
            case Q8_0 ->
                    tg.task(
                            lp + "moe_dn",
                            Qwen4ExpMtpKernels::expertDownQ8_0SmallBatch,
                            ctx,
                            moeHidden,
                            out,
                            downE.asByteArray(),
                            selected,
                            routingWeights,
                            dim,
                            hidden,
                            used,
                            info);
            case Q4_K, Q5_K, Q6_K ->
                    tg.task(
                            lp + "moe_dn",
                            Qwen4ExpMtpKernels::expertDownKQuantSmallBatch,
                            ctx,
                            moeHidden,
                            out,
                            downE.asByteArray(),
                            selected,
                            routingWeights,
                            dim,
                            hidden,
                            used,
                            kQuantKind(downE.dataType()),
                            info);
            default ->
                    throw new UnsupportedOperationException(
                            "qwen4exp MTP routed expert down unsupported type: "
                                    + downE.dataType());
        }
        scheduler.addWorkerGrid(gDot + lp + "moe_dn", warpRowsGrid(maxRows * dim));

        if (sharedH > 0) {
            TornadoTensor shG = expW.sharedGate()[layer];
            TornadoTensor shU = expW.sharedUp()[layer];
            TornadoTensor shD = expW.sharedDown()[layer];
            if (shG.dataType() == DataType.Q8_0 && shU.dataType() == DataType.Q8_0) {
                tg.task(
                        lp + "sh_gu",
                        Qwen4ExpMtpKernels::sharedGateUpQ8_0SmallBatch,
                        ctx,
                        xb,
                        sharedHidden,
                        shG.asByteArray(),
                        shU.asByteArray(),
                        dim,
                        sharedH,
                        info);
                scheduler.addWorkerGrid(gDot + lp + "sh_gu", warpRowsGrid(sharedH));
            } else if (shG.dataType() == DataType.Q4_0 && shU.dataType() == DataType.Q4_0) {
                tg.task(
                        lp + "sh_gu",
                        Qwen4ExpMtpKernels::sharedGateUpQ4_0SmallBatch,
                        ctx,
                        xb,
                        sharedHidden,
                        shG.asByteArray(),
                        shU.asByteArray(),
                        dim,
                        sharedH,
                        info);
                scheduler.addWorkerGrid(gDot + lp + "sh_gu", warpRowsGrid(sharedH));
            } else {
                addSmallBatchProj(
                        tg,
                        scheduler,
                        gDot,
                        lp + "sh_g",
                        ctx,
                        shG,
                        xb,
                        sharedHidden,
                        dim,
                        sharedH,
                        0,
                        info);
                addSmallBatchProj(
                        tg,
                        scheduler,
                        gDot,
                        lp + "sh_u",
                        ctx,
                        shU,
                        xb,
                        sharedUp,
                        dim,
                        sharedH,
                        0,
                        info);
                tg.task(
                        lp + "sh_act",
                        Qwen4ExpMtpKernels::siluMulSmallBatch,
                        ctx,
                        sharedHidden,
                        sharedUp,
                        sharedH,
                        info);
                scheduler.addWorkerGrid(gDot + lp + "sh_act", elemGrid(maxRows * sharedH));
            }
            if (shD.dataType() == DataType.Q8_0) {
                tg.task(
                        lp + "sh_dn",
                        Qwen4ExpMtpKernels::sharedDownResidualQ8_0SmallBatch,
                        ctx,
                        sharedHidden,
                        out,
                        shD.asByteArray(),
                        sharedGate,
                        sharedH,
                        dim,
                        info);
                scheduler.addWorkerGrid(gDot + lp + "sh_dn", warpRowsGrid(dim));
            } else if (shD.dataType() == DataType.Q4_0) {
                tg.task(
                        lp + "sh_dn",
                        Qwen4ExpMtpKernels::sharedDownResidualQ4_0SmallBatch,
                        ctx,
                        sharedHidden,
                        out,
                        shD.asByteArray(),
                        sharedGate,
                        sharedH,
                        dim,
                        info);
                scheduler.addWorkerGrid(gDot + lp + "sh_dn", warpRowsGrid(dim));
            } else {
                addSmallBatchProj(
                        tg,
                        scheduler,
                        gDot,
                        lp + "sh_dn",
                        ctx,
                        shD,
                        sharedHidden,
                        sharedOut,
                        sharedH,
                        dim,
                        0,
                        info);
                tg.task(
                        lp + "sh_add",
                        Qwen4ExpMtpKernels::addWeightedSmallBatch,
                        ctx,
                        out,
                        sharedOut,
                        sharedGate,
                        dim,
                        info);
                scheduler.addWorkerGrid(gDot + lp + "sh_add", elemGrid(maxRows * dim));
            }
        }
    }

    private static int kQuantKind(DataType dt) {
        return switch (dt) {
            case Q4_K -> 0;
            case Q5_K -> 1;
            case Q6_K -> 2;
            default -> throw new IllegalArgumentException("not a K-quant: " + dt);
        };
    }

    private static boolean packedScratchHolds(int elements, Qwen35Configuration config) {
        return elements <= Math.max(config.dim(), config.hiddenDim()) && elements % 32 == 0;
    }

    private static boolean simdgroupQ5_K() {
        return SchedulerDetectionService.isSubgroupShuffle32Supported()
                && !"false".equalsIgnoreCase(System.getProperty("jitllm.q5k.simdgroup"));
    }

    private static boolean simdgroupIQ4_XS() {
        return SchedulerDetectionService.isSubgroupShuffle32Supported()
                && !"false".equalsIgnoreCase(System.getProperty("jitllm.iq4xs.simdgroup"));
    }

    private static boolean evenQ8Blocks(int n, int rows) {
        return (((long) rows * (n >> 5)) & 1L) == 0L;
    }

    /** Matches {@code Qwen35FFNLayers.matVec} DP4A eligibility on non-residual normed inputs. */
    private static boolean usesDp4aNormed(TornadoTensor w, int n, int rows) {
        return switch (w.dataType()) {
            case Q8_0 -> evenQ8Blocks(n, rows);
            case Q4_0 -> true;
            case IQ4_XS -> !simdgroupIQ4_XS();
            default -> false;
        };
    }

    /** Matches {@code Qwen35FFNLayers.matVec} DP4A eligibility on {@code ssm_out_proj}. */
    private static boolean usesDp4aSsmOut(TornadoTensor w, int n, int rows) {
        return switch (w.dataType()) {
            case Q8_0 -> evenQ8Blocks(n, rows);
            case Q5_K -> !simdgroupQ5_K();
            case IQ4_XS -> !simdgroupIQ4_XS();
            default -> false;
        };
    }

    /** Matches {@code Qwen35FFNLayers.matVec} DP4A eligibility on {@code attn_output_proj}. */
    private static boolean usesDp4aAttnOut(TornadoTensor w, int n, int rows) {
        return switch (w.dataType()) {
            case Q8_0 -> evenQ8Blocks(n, rows);
            case IQ4_XS -> !simdgroupIQ4_XS();
            default -> false;
        };
    }

    private static boolean recurrentLayerUsesDp4a(
            Qwen4ExpTornadoWeights weights, Qwen35Configuration config, int l) {
        int dim = config.dim();
        int valDim = config.deltaNetValueDim();
        int valHeads = config.numberOfValueHeads();
        boolean xb =
                packedScratchHolds(dim, config)
                        && (usesDp4aNormed(weights.ssmQkv[l], dim, config.deltaNetConvDim())
                                || usesDp4aNormed(weights.ssmGate[l], dim, valDim)
                                || usesDp4aNormed(weights.ssmAlpha[l], dim, valHeads)
                                || usesDp4aNormed(weights.ssmBeta[l], dim, valHeads));
        boolean out =
                packedScratchHolds(valDim, config)
                        && usesDp4aSsmOut(weights.ssmOut[l], valDim, dim);
        return xb || out;
    }

    private static boolean attentionLayerUsesDp4a(
            Qwen4ExpTornadoWeights weights, Qwen35Configuration config, int l) {
        int dim = config.dim();
        int kvDim = config.kvDim();
        int attnDim = config.attentionOutputInputDim();
        boolean xb =
                packedScratchHolds(dim, config)
                        && (usesDp4aNormed(weights.wqLayered[l], dim, config.queryGateDim())
                                || usesDp4aNormed(weights.wkLayered[l], dim, kvDim)
                                || usesDp4aNormed(weights.wvLayered[l], dim, kvDim));
        boolean out =
                packedScratchHolds(attnDim, config)
                        && usesDp4aAttnOut(weights.woLayered[l], attnDim, dim);
        return xb || out;
    }

    private static void appendQuantizeBatch(
            TaskGraph tg,
            GridScheduler scheduler,
            String gDot,
            String name,
            KernelContext ctx,
            FloatArray x,
            Qwen4ExpMtpWorkspace mtp,
            int n,
            int maxV) {
        tg.task(
                name,
                Qwen4ExpMtpKernels::quantizeActivationQ8BlocksBatch,
                ctx,
                x,
                mtp.verifyXbQuants,
                mtp.verifyXbScales,
                mtp.verifyXbSums,
                n,
                mtp.verifyInfo);
        scheduler.addWorkerGrid(gDot + name, groupsGrid(maxV * (n >> 5), 32));
    }

    /**
     * Dispatches a trunk verify projection using DP4A when {@code quantizedActive} is true and
     * {@code Qwen35FFNLayers.matVec} would take the packed-integer path for this representation;
     * otherwise falls back to FP32 {@link #addSmallBatchProj}.
     */
    private static void addSmallBatchTrunkProj(
            TaskGraph tg,
            GridScheduler scheduler,
            String gDot,
            String name,
            KernelContext ctx,
            TornadoTensor w,
            FloatArray x,
            FloatArray out,
            int n,
            int rows,
            int residual,
            Qwen4ExpMtpWorkspace mtp,
            boolean quantizedActive,
            boolean allowQ4_0,
            boolean allowQ5K) {
        if (quantizedActive) {
            if (w.dataType() == DataType.Q8_0 && evenQ8Blocks(n, rows)) {
                tg.task(
                        name,
                        Qwen4ExpMtpKernels::smallBatchMatVecQ8_0DP4A,
                        ctx,
                        mtp.verifyXbQuants,
                        mtp.verifyXbScales,
                        out,
                        w.asByteArray(),
                        n,
                        rows,
                        residual,
                        mtp.verifyInfo);
                scheduler.addWorkerGrid(gDot + name, warpRowsGrid(rows));
                return;
            }
            if (w.dataType() == DataType.Q4_0 && allowQ4_0) {
                tg.task(
                        name,
                        Qwen4ExpMtpKernels::smallBatchMatVecQ4_0DP4A,
                        ctx,
                        mtp.verifyXbQuants,
                        mtp.verifyXbScales,
                        mtp.verifyXbSums,
                        out,
                        w.asByteArray(),
                        n,
                        rows,
                        residual,
                        mtp.verifyInfo);
                scheduler.addWorkerGrid(gDot + name, warpRowsGrid(rows));
                return;
            }
            if (w.dataType() == DataType.Q5_K && allowQ5K && !simdgroupQ5_K()) {
                tg.task(
                        name,
                        Qwen4ExpMtpKernels::smallBatchMatVecQ5_KDP4A,
                        ctx,
                        mtp.verifyXbQuants,
                        mtp.verifyXbScales,
                        mtp.verifyXbSums,
                        out,
                        w.asByteArray(),
                        n,
                        rows,
                        residual,
                        mtp.verifyInfo);
                scheduler.addWorkerGrid(gDot + name, warpRowsGrid(rows));
                return;
            }
            if (w.dataType() == DataType.IQ4_XS && !simdgroupIQ4_XS()) {
                tg.task(
                        name,
                        Qwen4ExpMtpKernels::smallBatchMatVecIQ4_XSDP4A,
                        ctx,
                        mtp.verifyXbQuants,
                        mtp.verifyXbScales,
                        out,
                        w.asByteArray(),
                        n,
                        rows,
                        residual,
                        mtp.verifyInfo);
                scheduler.addWorkerGrid(gDot + name, warpRowsGrid(rows));
                return;
            }
        }
        addSmallBatchProj(
                tg, scheduler, gDot, name, ctx, w, x, out, n, rows, residual, mtp.verifyInfo);
    }

    private static void addSmallBatchProj(
            TaskGraph tg,
            GridScheduler scheduler,
            String gDot,
            String name,
            KernelContext ctx,
            TornadoTensor w,
            FloatArray x,
            FloatArray out,
            int n,
            int rows,
            int residual,
            IntArray info) {
        switch (w.dataType()) {
            case Q8_0 ->
                    tg.task(
                            name,
                            Qwen4ExpMtpKernels::smallBatchMatVecQ8_0,
                            ctx,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            rows,
                            residual,
                            info);
            case Q4_0 ->
                    tg.task(
                            name,
                            Qwen4ExpMtpKernels::smallBatchMatVecQ4_0,
                            ctx,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            rows,
                            residual,
                            info);
            case F16 ->
                    tg.task(
                            name,
                            Qwen4ExpMtpKernels::smallBatchMatVecF16,
                            ctx,
                            x,
                            out,
                            w.asHalfFloatArray(),
                            n,
                            rows,
                            residual,
                            info);
            case F32 ->
                    tg.task(
                            name,
                            Qwen4ExpMtpKernels::smallBatchMatVecF32,
                            ctx,
                            x,
                            out,
                            w.asFloatArray(),
                            n,
                            rows,
                            residual,
                            info);
            case Q6_K ->
                    tg.task(
                            name,
                            Qwen4ExpMtpKernels::smallBatchMatVecQ6_K,
                            ctx,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            rows,
                            residual,
                            info);
            case Q5_K ->
                    tg.task(
                            name,
                            Qwen4ExpMtpKernels::smallBatchMatVecQ5_K,
                            ctx,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            rows,
                            residual,
                            info);
            case Q4_K ->
                    tg.task(
                            name,
                            Qwen4ExpMtpKernels::smallBatchMatVecQ4_K,
                            ctx,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            rows,
                            residual,
                            info);
            case IQ4_XS ->
                    tg.task(
                            name,
                            Qwen4ExpMtpKernels::smallBatchMatVecIQ4_XS,
                            ctx,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            rows,
                            residual,
                            info);
            default ->
                    throw new UnsupportedOperationException(
                            "qwen4exp MTP projection '"
                                    + name
                                    + "' has no kernel for "
                                    + w.dataType());
        }
        scheduler.addWorkerGrid(gDot + name, warpRowsGrid(rows));
    }

    private static void addHcWeights(
            List<Object> target, Qwen4ExpTornadoWeights.HyperConnection hc) {
        target.add(hc.norm().deviceArray());
        target.add(hc.down().deviceArray());
        target.add(hc.up().deviceArray());
        if (hc.inject() != null) {
            target.add(hc.inject().deviceArray());
        }
    }

    private static WorkerGrid warpRowsGrid(int rows) {
        int groups =
                Math.max(
                        1,
                        (rows + Qwen4ExpMtpKernels.WARP_ROWS - 1) / Qwen4ExpMtpKernels.WARP_ROWS);
        return WorkerGridFactory.genericWorker(
                groups * Qwen4ExpMtpKernels.LOCAL, Qwen4ExpMtpKernels.LOCAL);
    }

    private static WorkerGrid groupsGrid(int groups, int local) {
        return WorkerGridFactory.genericWorker(Math.max(1, groups) * local, local);
    }

    private static WorkerGrid elemGrid(int elements) {
        int local = Qwen4ExpMtpKernels.ELEM_LOCAL;
        int global = Math.max(local, ((elements + local - 1) / local) * local);
        return WorkerGridFactory.genericWorker(global, local);
    }
}

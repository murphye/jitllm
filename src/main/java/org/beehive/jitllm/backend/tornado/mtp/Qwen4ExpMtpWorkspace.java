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
import java.util.List;
import org.beehive.jitllm.backend.tornado.layers.PackedActivationTasks;
import org.beehive.jitllm.backend.tornado.speculative.RecurrentStateCheckpoints;
import org.beehive.jitllm.backend.tornado.speculative.SpeculativeWorkspace;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspaces;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * On-device scratch, dedicated {@code blk.40} KV cache, and {@link RecurrentStateCheckpoints} for
 * {@code qwen4exp} native GPU Multi-Token Prediction speculative decoding.
 */
public final class Qwen4ExpMtpWorkspace implements SpeculativeWorkspace {

    public final int draftTokens;
    public final int maxVerifyRows;
    public final int dim;
    public final int hc;
    public final int hcDim;
    public final int vocabSize;

    /**
     * Reusable checkpoint ring ({@code slots == draftTokens}) over {@code wrapConvState}, {@code
     * wrapDeltaState}, optional {@code wrapPleHistory}, and optional {@code wrapIndexRing}.
     */
    public final RecurrentStateCheckpoints checkpoints;

    // ── Control holders ([startPos, activeRows, kvSlot, checkpointSlots]) ────────────────────
    public final IntArray verifyInfo;
    public final IntArray draftInfo;
    public final IntArray kvUpdateInfo;
    public final IntArray copyHcInfo;

    // ── Small-batch trunk verification scratch (V = maxVerifyRows <= 4) ──────────────────────
    public final FloatArray verifyX;
    public final FloatArray verifyHcResidual;
    public final FloatArray verifyHcNormed;
    public final FloatArray verifyHcLow;
    public final FloatArray verifyHcGate;
    public final FloatArray verifyHcInject;
    public final FloatArray verifyXb;
    public final FloatArray verifyBlockOut;

    public final FloatArray verifyQGate;
    public final FloatArray verifyAttnQ;
    public final FloatArray verifyAttnGate;
    public final FloatArray verifyK;
    public final FloatArray verifyV;

    public final FloatArray verifySsmQkv;
    public final FloatArray verifySsmZ;
    public final FloatArray verifySsmAlpha;
    public final FloatArray verifySsmBeta;
    public final FloatArray verifySsmQ;
    public final FloatArray verifySsmK;
    public final FloatArray verifySsmV;
    public final FloatArray verifySsmOut;

    public final FloatArray verifyPleEmbedding;
    public final FloatArray verifyPleKey;
    public final FloatArray verifyPleValue;
    public final FloatArray verifyPleQuery;
    public final FloatArray verifyPleGated;
    public final FloatArray verifyPleNormalized;

    public final FloatArray verifyRouterLogits;
    public final FloatArray verifySharedGate;
    public final IntArray verifySelectedExperts;
    public final FloatArray verifyRoutingWeights;
    public final FloatArray verifyMoeHidden;
    public final FloatArray verifySharedHidden;
    public final FloatArray verifySharedUp;
    public final FloatArray verifySharedOut;

    public final FloatArray verifyLogits;
    public final IntArray verifyArgmax;

    // ── Small-batch DP4A activation quantization scratch (matches Qwen35FFNLayers) ───────────
    public final IntArray verifyXbQuants;
    public final FloatArray verifyXbScales;
    public final IntArray verifyXbSums;

    // ── Dedicated blk.40 MTP KV cache + draft/KV-update scratch (1..maxVerifyRows) ───────────
    public final HalfFloatArray mtpKeyCache;
    public final HalfFloatArray mtpValueCache;

    // ── Optional blk.40 sparse attention indexer state (when nextn carries indexer & ctx>topK)
    public final int mtpIndexBlocks;
    public final FloatArray mtpIndexRing;
    public final FloatArray mtpIndexRingDraft;
    public final FloatArray mtpIndexBlockKeys;
    public final FloatArray mtpIndexQuery;
    public final FloatArray mtpIndexKey;
    public final FloatArray mtpIndexScores;
    public final IntArray mtpIndexTable;
    public final IntArray mtpIndexSelected;

    public final FloatArray mtpEmbed;
    public final FloatArray mtpENorm;
    public final FloatArray mtpHIn;
    public final FloatArray mtpHNorm;
    public final FloatArray mtpEhConcat;
    public final FloatArray mtpHcResidual;
    public final FloatArray mtpLogits;
    public final IntArray mtpArgmax;

    /** Sequence position up to which {@link #mtpKeyCache} / {@link #mtpValueCache} is populated. */
    public int mtpKvFilledUpTo;

    /** Whether {@link #mtpHIn} holds a valid trunk {@code hcResidual} from a previous turn. */
    public boolean hasPendingHcResidual;

    /**
     * Trunk position corresponding to the cached {@link #mtpHIn} row (for multi-turn continuity).
     */
    public int pendingHcPos = -1;

    public Qwen4ExpMtpWorkspace(
            TornadoWorkspace trunkWs,
            Qwen35Configuration config,
            Qwen35Experts experts,
            Qwen4ExpHyperparameters hp,
            int draftTokens) {
        this(trunkWs, config, experts, hp, draftTokens, 0);
    }

    public Qwen4ExpMtpWorkspace(
            TornadoWorkspace trunkWs,
            Qwen35Configuration config,
            Qwen35Experts experts,
            Qwen4ExpHyperparameters hp,
            int draftTokens,
            int nextnIndexRatio) {
        this.draftTokens = draftTokens;
        this.maxVerifyRows = draftTokens + 1;
        this.dim = config.dim();
        this.hc = hp.hcCount();
        this.hcDim = hp.hcDim(dim);
        this.vocabSize = config.vocabularySize();

        List<RecurrentStateCheckpoints.Entry> ckEntries = new ArrayList<>(4);
        if (trunkWs.wrapConvState != null) {
            ckEntries.add(
                    RecurrentStateCheckpoints.allocate("conv", trunkWs.wrapConvState, draftTokens));
        }
        if (trunkWs.wrapDeltaState != null) {
            ckEntries.add(
                    RecurrentStateCheckpoints.allocate(
                            "delta", trunkWs.wrapDeltaState, draftTokens));
        }
        if (trunkWs.wrapPleHistory != null) {
            ckEntries.add(
                    RecurrentStateCheckpoints.allocate("ple", trunkWs.wrapPleHistory, draftTokens));
        }
        if (trunkWs.wrapIndexRing != null) {
            ckEntries.add(
                    RecurrentStateCheckpoints.allocate(
                            "indexRing", trunkWs.wrapIndexRing, draftTokens));
        }
        this.checkpoints = new RecurrentStateCheckpoints(draftTokens, ckEntries);

        this.verifyInfo = TornadoWorkspaces.ints(4);
        this.draftInfo = TornadoWorkspaces.ints(4);
        this.kvUpdateInfo = TornadoWorkspaces.ints(4);
        this.copyHcInfo = TornadoWorkspaces.ints(2);

        int v = maxVerifyRows;
        int attnDim = config.attentionOutputInputDim();
        int kvDim = config.kvDim();
        int embDim = Math.max(1, hp.pleEmbeddingDim());
        int sharedHidden = Math.max(1, experts.sharedHiddenDim());

        this.verifyX = TornadoWorkspaces.floats(v * dim);
        this.verifyHcResidual = TornadoWorkspaces.floats(v * hcDim);
        this.verifyHcNormed = TornadoWorkspaces.floats(v * hcDim);
        this.verifyHcLow = TornadoWorkspaces.floats(v * hp.hcLowRank());
        this.verifyHcGate = TornadoWorkspaces.floats(v * hcDim);
        this.verifyHcInject = TornadoWorkspaces.floats(v * hc);
        this.verifyXb = TornadoWorkspaces.floats(v * Math.max(attnDim, dim));
        this.verifyBlockOut = TornadoWorkspaces.floats(v * dim);

        this.verifyQGate = TornadoWorkspaces.floats(v * config.queryGateDim());
        this.verifyAttnQ = TornadoWorkspaces.floats(v * attnDim);
        this.verifyAttnGate = TornadoWorkspaces.floats(v * attnDim);
        this.verifyK = TornadoWorkspaces.floats(v * kvDim);
        this.verifyV = TornadoWorkspaces.floats(v * kvDim);

        this.verifySsmQkv = TornadoWorkspaces.floats(v * config.deltaNetConvDim());
        this.verifySsmZ = TornadoWorkspaces.floats(v * config.deltaNetValueDim());
        this.verifySsmAlpha = TornadoWorkspaces.floats(v * config.numberOfValueHeads());
        this.verifySsmBeta = TornadoWorkspaces.floats(v * config.numberOfValueHeads());
        this.verifySsmQ = TornadoWorkspaces.floats(v * config.deltaNetKeyDim());
        this.verifySsmK = TornadoWorkspaces.floats(v * config.deltaNetKeyDim());
        this.verifySsmV = TornadoWorkspaces.floats(v * config.deltaNetValueDim());
        this.verifySsmOut = TornadoWorkspaces.floats(v * config.deltaNetValueDim());

        this.verifyPleEmbedding = TornadoWorkspaces.floats(v * embDim);
        this.verifyPleKey = TornadoWorkspaces.floats(v * hcDim);
        this.verifyPleValue = TornadoWorkspaces.floats(v * dim);
        this.verifyPleQuery = TornadoWorkspaces.floats(v * hcDim);
        this.verifyPleGated = TornadoWorkspaces.floats(v * hcDim);
        this.verifyPleNormalized = TornadoWorkspaces.floats(v * hcDim);

        this.verifyRouterLogits = TornadoWorkspaces.floats(v * experts.count());
        this.verifySharedGate = TornadoWorkspaces.floats(v);
        this.verifySelectedExperts = TornadoWorkspaces.ints(v * experts.used());
        this.verifyRoutingWeights = TornadoWorkspaces.floats(v * experts.used());
        this.verifyMoeHidden = TornadoWorkspaces.floats(v * experts.used() * experts.hiddenDim());
        this.verifySharedHidden = TornadoWorkspaces.floats(v * sharedHidden);
        this.verifySharedUp = TornadoWorkspaces.floats(v * sharedHidden);
        this.verifySharedOut = TornadoWorkspaces.floats(v * dim);

        this.verifyLogits = TornadoWorkspaces.floats(v * vocabSize);
        this.verifyArgmax = TornadoWorkspaces.ints(v);

        if (PackedActivationTasks.enabled()) {
            int maxPacked = Math.max(dim, config.hiddenDim());
            int blocks = (maxPacked + 31) / 32;
            this.verifyXbQuants = TornadoWorkspaces.ints(v * blocks * 8);
            this.verifyXbScales = TornadoWorkspaces.floats(v * blocks);
            this.verifyXbSums = TornadoWorkspaces.ints(v * blocks);
        } else {
            this.verifyXbQuants = null;
            this.verifyXbScales = null;
            this.verifyXbSums = null;
        }

        int kvElems = Math.toIntExact((long) config.contextLength() * kvDim);
        this.mtpKeyCache = TornadoWorkspaces.halfFloats(kvElems);
        this.mtpValueCache = TornadoWorkspaces.halfFloats(kvElems);

        if (nextnIndexRatio > 0 && config.contextLength() > hp.indexerTopK()) {
            int idxDim = hp.indexerHeadDim();
            int idxHeads = hp.indexerHeads();
            int idxBlocks = config.contextLength() / nextnIndexRatio + 1;
            int budget = hp.indexerTopK() / nextnIndexRatio;
            this.mtpIndexBlocks = idxBlocks;
            this.mtpIndexRing = TornadoWorkspaces.floats(nextnIndexRatio * idxDim);
            this.mtpIndexRingDraft = TornadoWorkspaces.floats(nextnIndexRatio * idxDim);
            this.mtpIndexBlockKeys =
                    TornadoWorkspaces.floats(Math.toIntExact((long) idxBlocks * idxDim));
            this.mtpIndexQuery = TornadoWorkspaces.floats(idxHeads * idxDim);
            this.mtpIndexKey = TornadoWorkspaces.floats(v * idxDim);
            this.mtpIndexScores = TornadoWorkspaces.floats(idxBlocks);
            this.mtpIndexTable = TornadoWorkspaces.ints(budget + 1);
            this.mtpIndexSelected = TornadoWorkspaces.ints(2);
        } else {
            this.mtpIndexBlocks = 0;
            this.mtpIndexRing = null;
            this.mtpIndexRingDraft = null;
            this.mtpIndexBlockKeys = null;
            this.mtpIndexQuery = null;
            this.mtpIndexKey = null;
            this.mtpIndexScores = null;
            this.mtpIndexTable = null;
            this.mtpIndexSelected = null;
        }

        this.mtpEmbed = TornadoWorkspaces.floats(v * dim);
        this.mtpENorm = TornadoWorkspaces.floats(v * dim);
        this.mtpHIn = TornadoWorkspaces.floats(v * hcDim);
        this.mtpHNorm = TornadoWorkspaces.floats(v * hcDim);
        this.mtpEhConcat = TornadoWorkspaces.floats(v * hc * 2 * dim);
        this.mtpHcResidual = TornadoWorkspaces.floats(v * hcDim);
        this.mtpLogits = TornadoWorkspaces.floats(vocabSize);
        this.mtpArgmax = TornadoWorkspaces.ints(1);
    }

    /**
     * Metadata-only total device workspace bytes for preflight memory planning (recurrent
     * checkpoints + dedicated {@code blk.40} FP16 KV cache + small-batch verify/draft scratch).
     */
    public static long deviceWorkspaceBytes(
            Qwen35Configuration config,
            Qwen35Experts experts,
            Qwen4ExpHyperparameters hp,
            int draftTokens) {
        return deviceWorkspaceBytes(config, experts, hp, draftTokens, false);
    }

    /**
     * Metadata-only total device workspace bytes for preflight memory planning, including optional
     * {@code blk.40} sparse indexer buffers when {@code hasNextnIndexer} is true and {@code
     * contextLength > indexerTopK}.
     */
    public static long deviceWorkspaceBytes(
            Qwen35Configuration config,
            Qwen35Experts experts,
            Qwen4ExpHyperparameters hp,
            int draftTokens,
            boolean hasNextnIndexer) {
        int v = draftTokens + 1;
        long dim = config.dim();
        long hc = hp.hcCount();
        long hcDim = hp.hcDim(config.dim());
        long attnDim = config.attentionOutputInputDim();
        long kvDim = config.kvDim();
        long embDim = Math.max(1, hp.pleEmbeddingDim());
        long sharedHidden = Math.max(1, experts.sharedHiddenDim());

        // 1. Recurrent checkpoints: conv + delta + ple + optional indexRing
        long recurrentElems =
                (long) config.recurrentLayerCount()
                                * (config.convStateSize() + config.deltaNetStateSize())
                        + Math.max(1L, hp.pleConvHistory()) * hcDim;
        int blocks = hp.indexBlocks(config.numberOfLayers(), config.contextLength());
        if (blocks > 0) {
            recurrentElems +=
                    (long) hp.sparseLayers(config.numberOfLayers())
                            * hp.largestCompressRatio(config.numberOfLayers())
                            * hp.indexerHeadDim();
        }
        long checkpointBytes = RecurrentStateCheckpoints.bytesFor(draftTokens, recurrentElems);

        // 2. Dedicated blk.40 FP16 KV cache
        long mtpKvBytes = 2L * config.contextLength() * kvDim * Short.BYTES;

        // 3. Small-batch verify + draft scratch
        long maxPackedBlocks = (Math.max(dim, config.hiddenDim()) + 31L) / 32L;
        long scratchFloats =
                v
                                * (dim * 3L // verifyX, verifyBlockOut, verifySharedOut
                                        + hcDim * 4L // verifyHcResidual/Normed/Gate
                                        + hcDim * 4L // pleKey, pleQuery, pleGated, pleNormalized
                                        + hp.hcLowRank()
                                        + hc
                                        + Math.max(attnDim, dim)
                                        + config.queryGateDim()
                                        + attnDim * 2L
                                        + kvDim * 2L
                                        + config.deltaNetConvDim()
                                        + config.deltaNetValueDim() * 3L
                                        + config.numberOfValueHeads() * 2L
                                        + config.deltaNetKeyDim() * 2L
                                        + embDim
                                        + dim // pleValue
                                        + experts.count()
                                        + 1L
                                        + experts.used()
                                        + (long) experts.used() * experts.hiddenDim()
                                        + sharedHidden * 2L
                                        + config.vocabularySize()
                                        + maxPackedBlocks // verifyXbScales
                                        // MTP draft/kvUpdate scratch
                                        + dim * 2L
                                        + hcDim * 3L
                                        + hc * 2L * dim)
                        + config.vocabularySize(); // mtpLogits
        long scratchInts = (long) v * (experts.used() + 1L + maxPackedBlocks * 9L) + 16L;

        // 4. Optional blk.40 sparse indexer buffers
        int nextnRatio = hp.resolvedNextnCompressRatio(config.numberOfLayers());
        if (hasNextnIndexer && nextnRatio > 0 && config.contextLength() > hp.indexerTopK()) {
            long idxDim = hp.indexerHeadDim();
            long idxBlocks = config.contextLength() / nextnRatio + 1L;
            long budget = hp.indexerTopK() / nextnRatio;
            scratchFloats +=
                    2L * nextnRatio * idxDim
                            + idxBlocks * idxDim
                            + (long) hp.indexerHeads() * idxDim
                            + (long) v * idxDim
                            + idxBlocks;
            scratchInts += budget + 3L;
        }
        return checkpointBytes
                + mtpKvBytes
                + scratchFloats * Float.BYTES
                + scratchInts * Integer.BYTES;
    }

    @Override
    public void resetSequenceState() {
        this.mtpKvFilledUpTo = 0;
        this.hasPendingHcResidual = false;
        this.pendingHcPos = -1;
    }
}

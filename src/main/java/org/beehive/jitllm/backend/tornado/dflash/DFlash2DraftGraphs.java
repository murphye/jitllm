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
import org.beehive.jitllm.backend.tornado.kernels.SmallBatchFragmentQ4KKernels;
import org.beehive.jitllm.backend.tornado.kernels.SmallBatchQ4KKernels;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2Configuration;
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
 * Target-agnostic TornadoVM graph builder for the DFlash2 drafter itself: target-feature KV
 * injection ({@code dflash_inject_*}) and the 5-layer non-causal block-diffusion + shared lm_head +
 * 2-stage top-k + {@code selector_hidden} draft pass ({@code dflash_draft}).
 *
 * <p>Target model families (such as Muse Glimmer) only provide their parallel target-verification
 * graphs and share these drafter graphs verbatim via {@code consumeFromDevice}.
 */
public final class DFlash2DraftGraphs {

    /** Opt-out property for hardware matrix-fragment GEMMs in DFlash2 (general and legacy). */
    public static final String FRAGMENTS_PROPERTY = "jitllm.dflash2.fragments";

    /** Legacy Muse Glimmer alias for {@link #FRAGMENTS_PROPERTY}. */
    public static final String LEGACY_MUSE_FRAGMENTS_PROPERTY =
            "jitllm.museglimmer.dflash2.fragments";

    private DFlash2DraftGraphs() {}

    static boolean fragmentsRequested() {
        String general = System.getProperty(FRAGMENTS_PROPERTY);
        if ("false".equalsIgnoreCase(general)) {
            return false;
        }
        return !"false".equalsIgnoreCase(System.getProperty(LEGACY_MUSE_FRAGMENTS_PROPERTY));
    }

    /** Builds a target-agnostic DFlash2 KV-injection graph reading {@code featuresSrc}. */
    public static ImmutableTaskGraph buildInjectGraph(
            String graphName,
            boolean ownsDraftResources,
            String ctxProducer,
            String ownerInjectGraph,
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
            tg.consumeFromDevice(ctxProducer, ctx);
            tg.transferToDevice(DataTransferMode.FIRST_EXECUTION, sharedInjectResources);
        } else {
            tg.consumeFromDevice(ownerInjectGraph, ctx);
            tg.consumeFromDevice(ownerInjectGraph, sharedInjectResources);
        }

        String gp = graphName + ".";
        WorkerGrid normRowsGrid =
                WorkerGridFactory.genericWorker(
                        dflash.maxBlock * DFlash2Kernels.NORM_LOCAL, DFlash2Kernels.NORM_LOCAL);
        if (useFragments) {
            tg.task(
                    "fc_fp16",
                    SmallBatchFragmentQ4KKernels::floatRowsToFP16Pad16DynamicOffset,
                    ctx,
                    featuresSrc,
                    dflash.injectAct16,
                    dflash.injectInfo,
                    encIn);
            scheduler.addWorkerGrid(gp + "fc_fp16", fp16PairGrid(encIn));

            addFragQ4K(
                    tg,
                    scheduler,
                    gp,
                    "fc",
                    ctx,
                    dflash.injectAct16,
                    dflash.draftEncOut,
                    dw.fc,
                    encIn,
                    dim);

            tg.task(
                    "enc_norm",
                    SmallBatchFragmentQ4KKernels::rmsNormRowsToFP16Pad16,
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
                    SmallBatchQ4KKernels::quantizeActivationQ8BlocksBatchDynamicOffset,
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
                    SmallBatchQ4KKernels::matrixVectorBatchQ4_KDP4A,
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
                    SmallBatchQ4KKernels::quantizeActivationQ8BlocksBatch,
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
                addFragQ4K(
                        tg,
                        scheduler,
                        gp,
                        lp + "k",
                        ctx,
                        dflash.injectAct16,
                        dflash.draftK,
                        lw.wk(),
                        dim,
                        kvDim);
                addFragQ4K(
                        tg,
                        scheduler,
                        gp,
                        lp + "v",
                        ctx,
                        dflash.injectAct16,
                        dflash.draftV,
                        lw.wv(),
                        dim,
                        kvDim);
            } else {
                addBatchQ4K(
                        tg,
                        scheduler,
                        gp,
                        lp + "k",
                        ctx,
                        dflash.injectQuants,
                        dflash.injectScales,
                        dflash.injectSums,
                        dflash.draftK,
                        lw.wk(),
                        dflash.injectInfo,
                        dim,
                        kvDim);
                addBatchQ4K(
                        tg,
                        scheduler,
                        gp,
                        lp + "v",
                        ctx,
                        dflash.injectQuants,
                        dflash.injectScales,
                        dflash.injectSums,
                        dflash.draftV,
                        lw.wv(),
                        dflash.injectInfo,
                        dim,
                        kvDim);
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

    /** Builds the target-agnostic 5-layer DFlash2 block-diffusion + top-k + selector graph. */
    public static ImmutableTaskGraph buildDraftBlock(
            String graphName,
            String ownerInjectGraph,
            String logitsProducerGraph,
            String verifyLogitsGraph,
            KernelContext ctx,
            ByteArray targetWcls,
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

        TaskGraph tg = new TaskGraph(graphName);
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
        tg.consumeFromDevice(ownerInjectGraph, fromInject.toArray());

        // Share target lm_head from LOGITS and logits scratch buffer from VERIFY_LOGITS.
        tg.consumeFromDevice(logitsProducerGraph, targetWcls);
        tg.consumeFromDevice(verifyLogitsGraph, dflash.verifyLogits);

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

        String gp = graphName + ".";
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
                        SmallBatchFragmentQ4KKernels::floatRowsToFP16Pad16,
                        ctx,
                        dflash.draftNormed,
                        dflash.draftAct16,
                        dflash.draftInfo,
                        dim,
                        0);
                scheduler.addWorkerGrid(tgp + "attn_cproj_fp16", fp16PairGrid(dim));

                addFragFP16(
                        tg,
                        scheduler,
                        gp,
                        p + "attn_cproj",
                        ctx,
                        dflash.draftAct16,
                        dflash.draftDyn,
                        lw.attnConvProj(),
                        dim,
                        convProjDim);
            } else {
                tg.task(
                        p + "attn_cproj",
                        SmallBatchQ4KKernels::matrixVectorBatchFP16,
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
                        SmallBatchFragmentQ4KKernels::floatRowsToFP16Pad16,
                        ctx,
                        dflash.draftConvOut,
                        dflash.draftAct16,
                        dflash.draftInfo,
                        dim,
                        0);
                scheduler.addWorkerGrid(tgp + "qkv_fp16", fp16PairGrid(dim));

                addFragQ4K(
                        tg,
                        scheduler,
                        gp,
                        p + "q",
                        ctx,
                        dflash.draftAct16,
                        dflash.draftQ,
                        lw.wq(),
                        dim,
                        qDim);
                addFragQ4K(
                        tg,
                        scheduler,
                        gp,
                        p + "k",
                        ctx,
                        dflash.draftAct16,
                        dflash.draftK,
                        lw.wk(),
                        dim,
                        kvDim);
                addFragQ4K(
                        tg,
                        scheduler,
                        gp,
                        p + "v",
                        ctx,
                        dflash.draftAct16,
                        dflash.draftV,
                        lw.wv(),
                        dim,
                        kvDim);
            } else {
                tg.task(
                        p + "qkv_q8",
                        SmallBatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                        ctx,
                        dflash.draftConvOut,
                        dflash.draftQuants,
                        dflash.draftScales,
                        dflash.draftSums,
                        dflash.draftInfo,
                        dim,
                        0);
                scheduler.addWorkerGrid(tgp + "qkv_q8", quantizeGrid(dflash.maxBlock, dim));

                addBatchQ4K(
                        tg,
                        scheduler,
                        gp,
                        p + "q",
                        ctx,
                        dflash.draftQuants,
                        dflash.draftScales,
                        dflash.draftSums,
                        dflash.draftQ,
                        lw.wq(),
                        dflash.draftInfo,
                        dim,
                        qDim);
                addBatchQ4K(
                        tg,
                        scheduler,
                        gp,
                        p + "k",
                        ctx,
                        dflash.draftQuants,
                        dflash.draftScales,
                        dflash.draftSums,
                        dflash.draftK,
                        lw.wk(),
                        dflash.draftInfo,
                        dim,
                        kvDim);
                addBatchQ4K(
                        tg,
                        scheduler,
                        gp,
                        p + "v",
                        ctx,
                        dflash.draftQuants,
                        dflash.draftScales,
                        dflash.draftSums,
                        dflash.draftV,
                        lw.wv(),
                        dflash.draftInfo,
                        dim,
                        kvDim);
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
                        SmallBatchFragmentQ4KKernels::floatRowsToFP16Pad16,
                        ctx,
                        dflash.draftAttnOut,
                        dflash.draftAct16,
                        dflash.draftInfo,
                        qDim,
                        0);
                scheduler.addWorkerGrid(tgp + "o_fp16", fp16PairGrid(qDim));

                addFragQ4K(
                        tg,
                        scheduler,
                        gp,
                        p + "o",
                        ctx,
                        dflash.draftAct16,
                        dflash.draftBranchOut,
                        lw.wo(),
                        qDim,
                        dim);
            } else {
                tg.task(
                        p + "o_q8",
                        SmallBatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                        ctx,
                        dflash.draftAttnOut,
                        dflash.draftQuants,
                        dflash.draftScales,
                        dflash.draftSums,
                        dflash.draftInfo,
                        qDim,
                        0);
                scheduler.addWorkerGrid(tgp + "o_q8", quantizeGrid(dflash.maxBlock, qDim));

                addBatchQ4K(
                        tg,
                        scheduler,
                        gp,
                        p + "o",
                        ctx,
                        dflash.draftQuants,
                        dflash.draftScales,
                        dflash.draftSums,
                        dflash.draftBranchOut,
                        lw.wo(),
                        dflash.draftInfo,
                        qDim,
                        dim);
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
                        SmallBatchFragmentQ4KKernels::floatRowsToFP16Pad16,
                        ctx,
                        dflash.draftNormed,
                        dflash.draftAct16,
                        dflash.draftInfo,
                        dim,
                        0);
                scheduler.addWorkerGrid(tgp + "ffn_cproj_fp16", fp16PairGrid(dim));

                addFragFP16(
                        tg,
                        scheduler,
                        gp,
                        p + "ffn_cproj",
                        ctx,
                        dflash.draftAct16,
                        dflash.draftDyn,
                        lw.ffnConvProj(),
                        dim,
                        convProjDim);
            } else {
                tg.task(
                        p + "ffn_cproj",
                        SmallBatchQ4KKernels::matrixVectorBatchFP16,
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
                        SmallBatchFragmentQ4KKernels::floatRowsToFP16Pad16,
                        ctx,
                        dflash.draftConvOut,
                        dflash.draftAct16,
                        dflash.draftInfo,
                        dim,
                        0);
                scheduler.addWorkerGrid(tgp + "ffn_fp16", fp16PairGrid(dim));

                addFragQ4K(
                        tg,
                        scheduler,
                        gp,
                        p + "w1",
                        ctx,
                        dflash.draftAct16,
                        dflash.draftHb,
                        lw.w1(),
                        dim,
                        hidden);

                tg.task(
                        p + "w3_swiglu",
                        SmallBatchFragmentQ4KKernels::gemm16Q4KSwiGLUToFP16,
                        ctx,
                        dflash.draftAct16,
                        dflash.draftHb,
                        dflash.draftHb16,
                        lw.w3(),
                        dflash.draftInfo,
                        dim,
                        hidden);
                scheduler.addWorkerGrid(tgp + "w3_swiglu", fragGrid(hidden));

                addFragQ4K(
                        tg,
                        scheduler,
                        gp,
                        p + "w2",
                        ctx,
                        dflash.draftHb16,
                        dflash.draftBranchOut,
                        lw.w2(),
                        hidden,
                        dim);
            } else {
                tg.task(
                        p + "ffn_q8",
                        SmallBatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                        ctx,
                        dflash.draftConvOut,
                        dflash.draftQuants,
                        dflash.draftScales,
                        dflash.draftSums,
                        dflash.draftInfo,
                        dim,
                        0);
                scheduler.addWorkerGrid(tgp + "ffn_q8", quantizeGrid(dflash.maxBlock, dim));

                addBatchQ4K(
                        tg,
                        scheduler,
                        gp,
                        p + "w1",
                        ctx,
                        dflash.draftQuants,
                        dflash.draftScales,
                        dflash.draftSums,
                        dflash.draftHb,
                        lw.w1(),
                        dflash.draftInfo,
                        dim,
                        hidden);

                tg.task(
                        p + "w3_swiglu",
                        SmallBatchQ4KKernels::matrixVectorBatchSwiGLUQ4_KDP4A,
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
                        SmallBatchQ4KKernels::quantizeActivationQ8BlocksBatch,
                        ctx,
                        dflash.draftHb,
                        dflash.draftQuants,
                        dflash.draftScales,
                        dflash.draftSums,
                        dflash.draftInfo,
                        hidden,
                        0);
                scheduler.addWorkerGrid(tgp + "w2_q8", quantizeGrid(dflash.maxBlock, hidden));

                addBatchQ4K(
                        tg,
                        scheduler,
                        gp,
                        p + "w2",
                        ctx,
                        dflash.draftQuants,
                        dflash.draftScales,
                        dflash.draftSums,
                        dflash.draftBranchOut,
                        lw.w2(),
                        dflash.draftInfo,
                        hidden,
                        dim);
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
                    SmallBatchFragmentQ4KKernels::rmsNormRowsToFP16Pad16,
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
                    targetWcls,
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
                    SmallBatchQ4KKernels::matrixVectorBatchFP16,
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
                    SmallBatchQ4KKernels::quantizeActivationQ8BlocksBatch,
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
                    SmallBatchQ4KKernels::matrixVectorBatchQ4_KDP4A,
                    ctx,
                    dflash.draftQuants,
                    dflash.draftScales,
                    dflash.draftSums,
                    dflash.verifyLogits,
                    targetWcls,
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
            float lCap = cfg.selectorSoftcapAfterCorrection() ? 0.0f : cfg.finalLogitSoftcapping();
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

    static void addFragQ4K(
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
        tg.task(taskName, SmallBatchFragmentQ4KKernels::gemm16Q4K, ctx, a16, out, weight, n, d);
        scheduler.addWorkerGrid(graphPrefix + taskName, fragGrid(d));
    }

    static void addFragFP16(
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
        tg.task(taskName, SmallBatchFragmentQ4KKernels::gemm16FP16, ctx, a16, out, weight16, n, d);
        scheduler.addWorkerGrid(graphPrefix + taskName, fragGrid(d));
    }

    static void addBatchQ4K(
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
                SmallBatchQ4KKernels::matrixVectorBatchQ4_KDP4A,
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

    static WorkerGrid fragGrid(int d) {
        return WorkerGridFactory.genericWorker(
                (d / SmallBatchFragmentQ4KKernels.TILE_N) * SmallBatchFragmentQ4KKernels.LOCAL,
                SmallBatchFragmentQ4KKernels.LOCAL);
    }

    static WorkerGrid fp16PairGrid(int n) {
        return elemGrid((SmallBatchFragmentQ4KKernels.TILE_M * n) >> 1);
    }

    static WorkerGrid waveGrid(int rows) {
        return WorkerGridFactory.genericWorker(
                rows * SmallBatchQ4KKernels.WAVE_LOCAL, SmallBatchQ4KKernels.WAVE_LOCAL);
    }

    static WorkerGrid quantizeGrid(int maxRows, int n) {
        return WorkerGridFactory.genericWorker(maxRows * n, SmallBatchQ4KKernels.WAVE_LOCAL);
    }

    static WorkerGrid elemGrid(int elements) {
        int local = DFlash2Kernels.NORM_LOCAL;
        int global = ((elements + local - 1) / local) * local;
        return WorkerGridFactory.genericWorker(global, local);
    }
}

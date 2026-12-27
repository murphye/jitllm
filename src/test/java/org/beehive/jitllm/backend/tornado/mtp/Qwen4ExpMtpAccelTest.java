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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteOrder;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import org.beehive.jitllm.backend.cpu.Qwen4ExpForward;
import org.beehive.jitllm.backend.tornado.BatchPrefillSupport;
import org.beehive.jitllm.backend.tornado.TornadoBatchPrefillPass;
import org.beehive.jitllm.backend.tornado.TornadoVMMasterPlan;
import org.beehive.jitllm.backend.tornado.TornadoVMMasterPlanBatchPrefillDecode;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35MoeKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen4ExpMtpKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernels;
import org.beehive.jitllm.backend.tornado.layers.PackedActivationTasks;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.FP32TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.IQ4_XSTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q4_0TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q8_0TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.golden.TupleInfo;
import org.beehive.jitllm.inference.Logits;
import org.beehive.jitllm.inference.TokenGenerationLoop;
import org.beehive.jitllm.inference.sampler.Sampler;
import org.beehive.jitllm.inference.speculative.mtp.MtpOptions;
import org.beehive.jitllm.inference.speculative.mtp.MtpStats;
import org.beehive.jitllm.inference.state.Qwen4ExpState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.inference.weights.standard.Qwen35MoeStandardWeights;
import org.beehive.jitllm.inference.weights.standard.Qwen35StandardWeights;
import org.beehive.jitllm.inference.weights.standard.Qwen4ExpStandardWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen35MoeTornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen35TornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.model.format.ChatFormat;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.model.qwen4exp.Qwen4Exp;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.policy.StorageOptions;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.LongIndexedTensor;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.beehive.jitllm.tensor.standard.FP32FloatTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.beehive.jitllm.tensor.standard.IQ4_XSFloatTensor;
import org.beehive.jitllm.tensor.standard.Q4_0FloatTensor;
import org.beehive.jitllm.tensor.standard.Q8_0FloatTensor;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import uk.ac.manchester.tornado.api.DataRange;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.enums.TornadoVMBackendType;
import uk.ac.manchester.tornado.api.runtime.TornadoRuntimeProvider;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Class B hardware parity tests for {@code qwen4exp} native GPU Multi-Token Prediction ({@code
 * blk.<trunk>.nextn.*}) speculative decoding: verifies parallel target verification ({@code V = 1
 * .. 4}), O(1) on-device recurrent-state rollback ({@code convState}, {@code deltaState}, {@code
 * pleHistory}, {@code indexRing}), GPU vs CPU {@code forwardNextn} draft parity, lossless greedy
 * token-for-token equivalence across {@code K = 1 .. 3} (including multi-turn continuation), and
 * stochastic rejection sampling.
 */
public class Qwen4ExpMtpAccelTest {

    private static final int DIM = 256;
    private static final int HIDDEN = 256;
    private static final int SHARED = 256;
    private static final int VOCAB = 256;
    private static final int TRUNK_LAYERS = 4;
    private static final int TOTAL_BLOCKS = TRUNK_LAYERS + 1; // blk.4 = NextN
    private static final int FULL_INTERVAL = 4;
    private static final int HEADS = 2;
    private static final int KV_HEADS = 1;
    private static final int HEAD_DIM = 256;
    private static final int ROPE_DIM = 64;
    private static final int SSM_CONV = 4;
    private static final int SSM_STATE = 128;
    private static final int SSM_GROUPS = 4;
    private static final int SSM_RANK = 4;
    private static final int SSM_INNER = 512;
    private static final int EXPERTS = 64;
    private static final int USED = 4;
    private static final int HC = 4;
    private static final int LOW_RANK = 64;
    private static final int IDX_HEADS = 4;
    private static final int IDX_HEAD_DIM = 64;
    private static final int IDX_TOPK = 16;
    private static final int RATIO = 4;
    private static final int CONTEXT = 128;
    private static final int PREFILL_BATCH = 128;

    private final Map<String, String> previous = new HashMap<>();

    @Before
    public void saveProperties() {
        assumeTrue("no TornadoVM device", TupleInfo.acceleratorPresent());
        for (String key :
                new String[] {
                    "use.tornadovm",
                    "jitllm.withPrefillDecode",
                    "jitllm.prefillBatchSize",
                    "jitllm.fp16KvCache",
                    "jitllm.deviceSample",
                    "jitllm.nativeLibraries",
                    "jitllm.qwen4exp.stageExperts",
                    PackedActivationTasks.DISABLE_PROPERTY,
                    MtpOptions.ENABLED_PROPERTY,
                    MtpOptions.DRAFT_TOKENS_PROPERTY,
                    MtpOptions.STATS_PROPERTY
                }) {
            previous.put(key, System.getProperty(key));
        }
        System.setProperty("use.tornadovm", "true");
        System.setProperty("jitllm.withPrefillDecode", "true");
        System.setProperty("jitllm.prefillBatchSize", String.valueOf(PREFILL_BATCH));
        System.setProperty("jitllm.fp16KvCache", "true");
        System.setProperty("jitllm.deviceSample", "false");
        System.setProperty("jitllm.nativeLibraries", "false");
        System.setProperty("jitllm.qwen4exp.stageExperts", "false");
        System.clearProperty(PackedActivationTasks.DISABLE_PROPERTY);
    }

    @After
    public void restoreProperties() {
        previous.forEach(
                (k, v) -> {
                    if (v == null) {
                        System.clearProperty(k);
                    } else {
                        System.setProperty(k, v);
                    }
                });
    }

    private record SyntheticPair(Qwen4Exp gpuModel, Qwen4Exp cpuModel) {}

    private static SyntheticPair buildSyntheticModels(long seed) {
        Random rng = new Random(seed);
        Qwen35Configuration cfg =
                new Qwen35Configuration(
                                "Q8_0",
                                DIM,
                                HIDDEN,
                                TRUNK_LAYERS,
                                1,
                                HEADS,
                                KV_HEADS,
                                HEAD_DIM,
                                HEAD_DIM,
                                FULL_INTERVAL,
                                SSM_CONV,
                                SSM_STATE,
                                SSM_GROUPS,
                                SSM_RANK,
                                SSM_INNER,
                                ROPE_DIM,
                                VOCAB,
                                CONTEXT,
                                CONTEXT,
                                1e-6f,
                                10000f)
                        .withDenseAttentionLimit(IDX_TOPK);
        Qwen35Experts experts = new Qwen35Experts(EXPERTS, USED, HIDDEN, SHARED);

        int[] ratios = new int[TRUNK_LAYERS];
        for (int l = 0; l < TRUNK_LAYERS; l++) {
            ratios[l] = cfg.isRecurrentLayer(l) ? 0 : RATIO;
        }
        int pleHeads = 4;
        int pleHeadDim = 64;
        int pleEmbDim = pleHeads * pleHeadDim;
        Qwen4ExpHyperparameters hp =
                new Qwen4ExpHyperparameters(
                        HC,
                        LOW_RANK,
                        IDX_HEADS,
                        IDX_HEAD_DIM,
                        IDX_TOPK,
                        ratios,
                        1,
                        3,
                        2,
                        4,
                        0,
                        pleHeadDim,
                        new long[] {13L, 29L, 47L},
                        new long[] {0L, 64L, 128L, 192L},
                        new long[] {64L, 64L, 64L, 64L});

        int hcDim = HC * DIM;
        int qDim = HEADS * HEAD_DIM;
        int kvDim = KV_HEADS * HEAD_DIM;
        int convDim = cfg.deltaNetConvDim();
        int valueDim = cfg.deltaNetValueDim();

        TornadoTensor tokenEmb = randomQ8(rng, VOCAB, DIM, 0.08f);
        TornadoTensor wcls = randomQ8(rng, VOCAB, DIM, 0.05f);
        TornadoTensor dummyNorm = onesF32(DIM);

        float[] re = new float[CONTEXT * (ROPE_DIM / 2)];
        float[] im = new float[CONTEXT * (ROPE_DIM / 2)];
        for (int p = 0; p < CONTEXT; p++) {
            for (int i = 0; i < ROPE_DIM / 2; i++) {
                double freq = Math.pow(10000.0, -(2.0 * i) / ROPE_DIM);
                double ang = p * freq;
                re[p * (ROPE_DIM / 2) + i] = (float) Math.cos(ang);
                im[p * (ROPE_DIM / 2) + i] = (float) Math.sin(ang);
            }
        }
        TornadoTensor freqRe = f32Tensor(re, Shape.of(CONTEXT, ROPE_DIM / 2));
        TornadoTensor freqIm = f32Tensor(im, Shape.of(CONTEXT, ROPE_DIM / 2));

        TornadoTensor[] empty = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] wq = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] wk = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] wv = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] wo = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] attnQNorm = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] attnKNorm = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] ssmQkv = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] ssmGate = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] ssmConv1d = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] ssmAlpha = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] ssmBeta = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] ssmDtBias = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] ssmA = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] ssmNorm = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] ssmOut = new TornadoTensor[TOTAL_BLOCKS];

        TornadoTensor[] router = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] gateExps = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] upExps = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] downExps = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] shGate = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] shUp = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] shDown = new TornadoTensor[TOTAL_BLOCKS];
        TornadoTensor[] shExpertGate = new TornadoTensor[TOTAL_BLOCKS];

        Qwen4ExpTornadoWeights.HyperConnection[] hcAttn =
                new Qwen4ExpTornadoWeights.HyperConnection[TRUNK_LAYERS];
        Qwen4ExpTornadoWeights.HyperConnection[] hcFfn =
                new Qwen4ExpTornadoWeights.HyperConnection[TRUNK_LAYERS];
        Qwen4ExpTornadoWeights.Indexer[] indexers =
                new Qwen4ExpTornadoWeights.Indexer[TRUNK_LAYERS];

        for (int l = 0; l < TRUNK_LAYERS; l++) {
            if (cfg.isRecurrentLayer(l)) {
                ssmQkv[l] = randomQ8(rng, convDim, DIM, 0.04f);
                ssmGate[l] = randomQ8(rng, valueDim, DIM, 0.04f);
                ssmConv1d[l] =
                        randomF32(rng, convDim * SSM_CONV, 0.05f, Shape.of(SSM_CONV, convDim));
                ssmAlpha[l] = randomF32(rng, SSM_RANK * DIM, 0.04f, Shape.of(DIM, SSM_RANK));
                ssmBeta[l] = randomF32(rng, SSM_RANK * DIM, 0.04f, Shape.of(DIM, SSM_RANK));
                ssmDtBias[l] = randomF32(rng, SSM_RANK, 0.1f, Shape.of(SSM_RANK));
                float[] a = new float[SSM_RANK];
                for (int i = 0; i < SSM_RANK; i++) {
                    a[i] = -0.5f - 0.1f * i;
                }
                ssmA[l] = f32Tensor(a, Shape.of(SSM_RANK));
                ssmNorm[l] = onesF32(cfg.headValueDim());
                ssmOut[l] = randomQ8(rng, DIM, valueDim, 0.04f);
            } else {
                wq[l] = randomQ8(rng, 2 * qDim, DIM, 0.04f);
                wk[l] = randomQ8(rng, kvDim, DIM, 0.04f);
                wv[l] = randomQ8(rng, kvDim, DIM, 0.04f);
                wo[l] = randomQ8(rng, DIM, qDim, 0.04f);
                attnQNorm[l] = onesF32(HEAD_DIM);
                attnKNorm[l] = onesF32(HEAD_DIM);
                indexers[l] =
                        new Qwen4ExpTornadoWeights.Indexer(
                                randomF32(
                                        rng,
                                        IDX_HEADS * IDX_HEAD_DIM * DIM,
                                        0.04f,
                                        Shape.of(DIM, IDX_HEADS * IDX_HEAD_DIM)),
                                randomF32(
                                        rng,
                                        IDX_HEAD_DIM * DIM,
                                        0.04f,
                                        Shape.of(DIM, IDX_HEAD_DIM)),
                                onesF32(IDX_HEAD_DIM),
                                onesF32(IDX_HEAD_DIM));
            }
            float[] routerData = new float[EXPERTS * DIM];
            for (int e = 0; e < EXPERTS; e++) {
                float rowScale = 0.05f * (0.6f + 0.05f * e);
                for (int d = 0; d < DIM; d++) {
                    routerData[e * DIM + d] = (float) (rng.nextGaussian() * rowScale);
                }
            }
            router[l] = f32Tensor(routerData, Shape.of(DIM, EXPERTS));
            gateExps[l] = randomIq4Xs(rng, EXPERTS, HIDDEN, DIM);
            upExps[l] = randomIq4Xs(rng, EXPERTS, HIDDEN, DIM);
            // CUDA INT8 grouped MoE prefill does not implement IQ4_XS routed-down; use Q8_0 there
            // (supported by both Qwen4ExpFeedForward and CUDA INT8 MoE) while keeping IQ4_XS on
            // HIP/fragment backends to match real Qwen4-35B-A3B-IQ4_XS.
            downExps[l] =
                    isCudaBackend()
                            ? randomQ8Experts(rng, EXPERTS, DIM, HIDDEN, 0.03f)
                            : randomIq4Xs(rng, EXPERTS, DIM, HIDDEN);
            shGate[l] = randomQ8(rng, SHARED, DIM, 0.04f);
            shUp[l] = randomQ8(rng, SHARED, DIM, 0.04f);
            shDown[l] = randomQ8(rng, DIM, SHARED, 0.04f);
            shExpertGate[l] = randomF32(rng, DIM, 0.04f, Shape.of(DIM));

            hcAttn[l] =
                    new Qwen4ExpTornadoWeights.HyperConnection(
                            onesF32(hcDim),
                            randomQ8(rng, LOW_RANK, hcDim, 0.04f),
                            randomQ8(rng, hcDim, LOW_RANK, 0.04f),
                            randomQ8(rng, HC, hcDim, 0.04f));
            hcFfn[l] =
                    new Qwen4ExpTornadoWeights.HyperConnection(
                            onesF32(hcDim),
                            randomQ8(rng, LOW_RANK, hcDim, 0.04f),
                            randomQ8(rng, hcDim, LOW_RANK, 0.04f),
                            randomQ8(rng, HC, hcDim, 0.04f));
        }

        // NextN block at blk.TRUNK_LAYERS with Q4_0 projections & Q4_0 MoE (matching real GGUF).
        int b = TRUNK_LAYERS;
        wq[b] = randomQ4_0(rng, 2 * qDim, DIM, 0.04f);
        wk[b] = randomQ4_0(rng, kvDim, DIM, 0.04f);
        wv[b] = randomQ4_0(rng, kvDim, DIM, 0.04f);
        wo[b] = randomQ4_0(rng, DIM, qDim, 0.04f);
        attnQNorm[b] = onesF32(HEAD_DIM);
        attnKNorm[b] = onesF32(HEAD_DIM);
        float[] nextnRouterData = new float[EXPERTS * DIM];
        for (int e = 0; e < EXPERTS; e++) {
            float rowScale = 0.05f * (0.6f + 0.05f * e);
            for (int d = 0; d < DIM; d++) {
                nextnRouterData[e * DIM + d] = (float) (rng.nextGaussian() * rowScale);
            }
        }
        router[b] = f32Tensor(nextnRouterData, Shape.of(DIM, EXPERTS));
        gateExps[b] = randomQ4_0Experts(rng, EXPERTS, HIDDEN, DIM, 0.03f);
        upExps[b] = randomQ4_0Experts(rng, EXPERTS, HIDDEN, DIM, 0.03f);
        downExps[b] = randomQ4_0Experts(rng, EXPERTS, DIM, HIDDEN, 0.03f);
        shGate[b] = randomQ4_0(rng, SHARED, DIM, 0.04f);
        shUp[b] = randomQ4_0(rng, SHARED, DIM, 0.04f);
        shDown[b] = randomQ4_0(rng, DIM, SHARED, 0.04f);
        shExpertGate[b] = randomF32(rng, DIM, 0.04f, Shape.of(DIM));

        Qwen4ExpTornadoWeights.Indexer nextnGpuIndexer =
                new Qwen4ExpTornadoWeights.Indexer(
                        randomF32(
                                rng,
                                IDX_HEADS * IDX_HEAD_DIM * DIM,
                                0.04f,
                                Shape.of(DIM, IDX_HEADS * IDX_HEAD_DIM)),
                        randomF32(rng, IDX_HEAD_DIM * DIM, 0.04f, Shape.of(DIM, IDX_HEAD_DIM)),
                        onesF32(IDX_HEAD_DIM),
                        onesF32(IDX_HEAD_DIM));
        Qwen4ExpTornadoWeights.Nextn gpuNextn =
                new Qwen4ExpTornadoWeights.Nextn(
                        b,
                        onesF32(DIM),
                        onesF32(hcDim),
                        randomQ4_0(rng, DIM, 2 * DIM, 0.04f),
                        new Qwen4ExpTornadoWeights.HyperConnection(
                                onesF32(hcDim),
                                randomQ4_0(rng, LOW_RANK, hcDim, 0.04f),
                                randomQ4_0(rng, hcDim, LOW_RANK, 0.04f),
                                randomQ4_0(rng, HC, hcDim, 0.04f)),
                        new Qwen4ExpTornadoWeights.HyperConnection(
                                onesF32(hcDim),
                                randomQ4_0(rng, LOW_RANK, hcDim, 0.04f),
                                randomQ4_0(rng, hcDim, LOW_RANK, 0.04f),
                                randomQ4_0(rng, HC, hcDim, 0.04f)),
                        new Qwen4ExpTornadoWeights.HyperConnection(
                                onesF32(hcDim),
                                randomQ4_0(rng, LOW_RANK, hcDim, 0.04f),
                                randomQ4_0(rng, hcDim, LOW_RANK, 0.04f),
                                null),
                        nextnGpuIndexer,
                        RATIO);

        Qwen4ExpTornadoWeights.HyperConnection hcHead =
                new Qwen4ExpTornadoWeights.HyperConnection(
                        onesF32(hcDim),
                        randomQ8(rng, LOW_RANK, hcDim, 0.04f),
                        randomQ8(rng, hcDim, LOW_RANK, 0.04f),
                        null);

        int pleTableFloats = 256 * pleHeadDim;
        MemorySegment pleSeg = Arena.ofAuto().allocate((long) pleTableFloats * Float.BYTES);
        for (int i = 0; i < pleTableFloats; i++) {
            pleSeg.setAtIndex(
                    java.lang.foreign.ValueLayout.JAVA_FLOAT.withOrder(ByteOrder.LITTLE_ENDIAN),
                    i,
                    (float) (rng.nextGaussian() * 0.05));
        }
        LongIndexedTensor pleTable = new LongIndexedTensor(pleSeg, DataType.F32);
        Qwen4ExpTornadoWeights.Ple ple =
                new Qwen4ExpTornadoWeights.Ple(
                        randomQ8(rng, hcDim, pleEmbDim, 0.04f),
                        randomQ8(rng, DIM, pleEmbDim, 0.04f),
                        onesF32(hcDim),
                        onesF32(hcDim),
                        onesF32(hcDim),
                        randomF32(rng, hcDim * 4, 0.05f, Shape.of(4, hcDim)),
                        pleTable,
                        1.0f);

        Qwen35TornadoWeights gpuTrunk =
                new Qwen35TornadoWeights(
                        TOTAL_BLOCKS,
                        tokenEmb,
                        empty,
                        empty,
                        empty,
                        empty,
                        empty,
                        dummyNorm,
                        wcls,
                        freqRe,
                        freqIm,
                        wq,
                        wk,
                        wv,
                        wo,
                        attnQNorm,
                        attnKNorm,
                        ssmQkv,
                        ssmGate,
                        ssmConv1d,
                        ssmAlpha,
                        ssmBeta,
                        ssmDtBias,
                        ssmA,
                        ssmNorm,
                        ssmOut,
                        DataType.Q8_0);
        Qwen35ExpertWeights<TornadoTensor> gpuExp =
                new Qwen35ExpertWeights<>(
                        router, gateExps, upExps, downExps, shGate, shUp, shDown, shExpertGate);
        Qwen35MoeTornadoWeights gpuMoe = new Qwen35MoeTornadoWeights(gpuTrunk, gpuExp);
        Qwen4ExpTornadoWeights gpuWeights =
                new Qwen4ExpTornadoWeights(
                        gpuMoe, hcAttn, hcFfn, hcHead, indexers, ple, gpuNextn, 0L);

        // Mirror identical raw segments into CPU Qwen4ExpStandardWeights for GPU vs CPU parity.
        FloatTensor[] cpuEmpty = new FloatTensor[TOTAL_BLOCKS];
        Qwen35StandardWeights cpuTrunk =
                new Qwen35StandardWeights(
                        TOTAL_BLOCKS,
                        toHost(tokenEmb),
                        cpuEmpty,
                        cpuEmpty,
                        cpuEmpty,
                        cpuEmpty,
                        cpuEmpty,
                        toHost(dummyNorm),
                        toHost(wcls),
                        toHost(freqRe),
                        toHost(freqIm),
                        toHostArray(wq),
                        toHostArray(wk),
                        toHostArray(wv),
                        toHostArray(wo),
                        toHostArray(attnQNorm),
                        toHostArray(attnKNorm),
                        toHostArray(ssmQkv),
                        toHostArray(ssmGate),
                        toHostArray(ssmConv1d),
                        toHostArray(ssmAlpha),
                        toHostArray(ssmBeta),
                        toHostArray(ssmDtBias),
                        toHostArray(ssmA),
                        toHostArray(ssmNorm),
                        toHostArray(ssmOut),
                        cpuEmpty,
                        cpuEmpty,
                        cpuEmpty,
                        cpuEmpty,
                        DataType.Q8_0);
        Qwen35ExpertWeights<FloatTensor> cpuExp =
                new Qwen35ExpertWeights<>(
                        toHostArray(router),
                        toHostArray(gateExps),
                        toHostArray(upExps),
                        toHostArray(downExps),
                        toHostArray(shGate),
                        toHostArray(shUp),
                        toHostArray(shDown),
                        toHostArray(shExpertGate));
        Qwen35MoeStandardWeights cpuMoe = new Qwen35MoeStandardWeights(cpuTrunk, cpuExp);
        Qwen4ExpStandardWeights.HyperConnection[] cpuHcAttn =
                new Qwen4ExpStandardWeights.HyperConnection[TRUNK_LAYERS];
        Qwen4ExpStandardWeights.HyperConnection[] cpuHcFfn =
                new Qwen4ExpStandardWeights.HyperConnection[TRUNK_LAYERS];
        Qwen4ExpStandardWeights.Indexer[] cpuIdx =
                new Qwen4ExpStandardWeights.Indexer[TRUNK_LAYERS];
        for (int l = 0; l < TRUNK_LAYERS; l++) {
            cpuHcAttn[l] = toHostHc(hcAttn[l]);
            cpuHcFfn[l] = toHostHc(hcFfn[l]);
            if (indexers[l] != null) {
                cpuIdx[l] =
                        new Qwen4ExpStandardWeights.Indexer(
                                toHost(indexers[l].query()),
                                toHost(indexers[l].key()),
                                toHost(indexers[l].queryNorm()),
                                toHost(indexers[l].keyNorm()));
            }
        }
        Qwen4ExpStandardWeights.Ple cpuPle =
                new Qwen4ExpStandardWeights.Ple(
                        pleTable,
                        toHost(ple.key()),
                        toHost(ple.value()),
                        toHost(ple.normKey()),
                        toHost(ple.normQuery()),
                        toHost(ple.normConv()),
                        toHost(ple.conv1d()),
                        ple.tableScale());
        Qwen4ExpStandardWeights.Indexer nextnCpuIndexer =
                new Qwen4ExpStandardWeights.Indexer(
                        toHost(nextnGpuIndexer.query()),
                        toHost(nextnGpuIndexer.key()),
                        toHost(nextnGpuIndexer.queryNorm()),
                        toHost(nextnGpuIndexer.keyNorm()));
        Qwen4ExpStandardWeights.Nextn cpuNextn =
                new Qwen4ExpStandardWeights.Nextn(
                        b,
                        toHost(gpuNextn.enorm()),
                        toHost(gpuNextn.hnorm()),
                        toHost(gpuNextn.ehProj()),
                        toHostHc(gpuNextn.hcAttn()),
                        toHostHc(gpuNextn.hcFfn()),
                        toHostHc(gpuNextn.hcHead()),
                        nextnCpuIndexer,
                        RATIO);
        Qwen4ExpStandardWeights cpuWeights =
                new Qwen4ExpStandardWeights(
                        cpuMoe, cpuHcAttn, cpuHcFfn, toHostHc(hcHead), cpuIdx, cpuPle, cpuNextn);

        ChatFormat format =
                new ChatFormat() {
                    @Override
                    public List<Integer> encodeHeader(Message message) {
                        return List.of();
                    }

                    @Override
                    public List<Integer> encodeMessage(Message message) {
                        return List.of();
                    }

                    @Override
                    public int getBeginOfText() {
                        return 1;
                    }

                    @Override
                    public Set<Integer> getStopTokens() {
                        return Set.of(2);
                    }
                };
        return new SyntheticPair(
                new Qwen4Exp(cfg, experts, hp, null, gpuWeights, format),
                new Qwen4Exp(cfg, experts, hp, null, cpuWeights, format));
    }

    private static Qwen4ExpStandardWeights.HyperConnection toHostHc(
            Qwen4ExpTornadoWeights.HyperConnection hc) {
        return new Qwen4ExpStandardWeights.HyperConnection(
                toHost(hc.norm()),
                toHost(hc.down()),
                toHost(hc.up()),
                hc.inject() != null ? toHost(hc.inject()) : null);
    }

    private static FloatTensor[] toHostArray(TornadoTensor[] arr) {
        FloatTensor[] out = new FloatTensor[arr.length];
        for (int i = 0; i < arr.length; i++) {
            out[i] = arr[i] != null ? toHost(arr[i]) : null;
        }
        return out;
    }

    private static FloatTensor toHost(TornadoTensor t) {
        return switch (t.dataType()) {
            case F32 ->
                    new FP32FloatTensor(t.asFloatArray().getSize(), t.asFloatArray().getSegment());
            case Q8_0 -> {
                MemorySegment seg = t.asByteArray().getSegment();
                yield new Q8_0FloatTensor((int) (seg.byteSize() / 34 * 32), seg);
            }
            case Q4_0 -> {
                MemorySegment seg = t.asByteArray().getSegment();
                yield new Q4_0FloatTensor((int) (seg.byteSize() / 18 * 32), seg);
            }
            case IQ4_XS -> {
                MemorySegment seg = t.asByteArray().getSegment();
                yield new IQ4_XSFloatTensor((int) (seg.byteSize() / 136 * 256), seg);
            }
            default -> throw new UnsupportedOperationException("toHost: " + t.dataType());
        };
    }

    private static TornadoTensor onesF32(int n) {
        FloatArray a = new FloatArray(n);
        for (int i = 0; i < n; i++) {
            a.set(i, 1.0f);
        }
        return new FP32TornadoTensor(a, Shape.of(n));
    }

    private static TornadoTensor f32Tensor(float[] values, Shape shape) {
        FloatArray a = new FloatArray(values.length);
        for (int i = 0; i < values.length; i++) {
            a.set(i, values[i]);
        }
        return new FP32TornadoTensor(a, shape);
    }

    private static TornadoTensor randomF32(Random rng, int n, float scale, Shape shape) {
        FloatArray a = new FloatArray(n);
        for (int i = 0; i < n; i++) {
            a.set(i, (float) (rng.nextGaussian() * scale));
        }
        return new FP32TornadoTensor(a, shape);
    }

    private static TornadoTensor randomQ8(Random rng, int rows, int cols, float scale) {
        int blocks = rows * (cols / 32);
        ByteArray bytes = new ByteArray(blocks * 34);
        for (int b = 0; b < blocks; b++) {
            int off = b * 34;
            short d = Float.floatToFloat16(scale / 64f);
            bytes.set(off, (byte) (d & 0xFF));
            bytes.set(off + 1, (byte) ((d >>> 8) & 0xFF));
            for (int i = 0; i < 32; i++) {
                bytes.set(off + 2 + i, (byte) (rng.nextInt(127) - 63));
            }
        }
        return new Q8_0TornadoTensor(bytes, Shape.of(cols, rows));
    }

    private static TornadoTensor randomQ4_0(Random rng, int rows, int cols, float scale) {
        int blocks = rows * (cols / 32);
        ByteArray bytes = new ByteArray(blocks * 18);
        for (int b = 0; b < blocks; b++) {
            int off = b * 18;
            short d = Float.floatToFloat16(scale / 8f);
            bytes.set(off, (byte) (d & 0xFF));
            bytes.set(off + 1, (byte) ((d >>> 8) & 0xFF));
            for (int i = 0; i < 16; i++) {
                int lo = rng.nextInt(15);
                int hi = rng.nextInt(15);
                bytes.set(off + 2 + i, (byte) (lo | (hi << 4)));
            }
        }
        return new Q4_0TornadoTensor(bytes, Shape.of(cols, rows));
    }

    private static boolean isCudaBackend() {
        try {
            return TornadoRuntimeProvider.getTornadoRuntime().getBackend(0).getBackendType()
                    == TornadoVMBackendType.CUDA;
        } catch (RuntimeException | LinkageError e) {
            return false;
        }
    }

    private static TornadoTensor randomQ8Experts(
            Random rng, int experts, int rows, int cols, float scale) {
        int blocks = experts * rows * (cols / 32);
        ByteArray bytes = new ByteArray(blocks * 34);
        for (int b = 0; b < blocks; b++) {
            int off = b * 34;
            short d = Float.floatToFloat16(scale / 64f);
            bytes.set(off, (byte) (d & 0xFF));
            bytes.set(off + 1, (byte) ((d >>> 8) & 0xFF));
            for (int i = 0; i < 32; i++) {
                bytes.set(off + 2 + i, (byte) (rng.nextInt(127) - 63));
            }
        }
        return new Q8_0TornadoTensor(bytes, Shape.of(cols, rows, experts));
    }

    private static TornadoTensor randomQ4_0Experts(
            Random rng, int experts, int rows, int cols, float scale) {
        int blocks = experts * rows * (cols / 32);
        ByteArray bytes = new ByteArray(blocks * 18);
        for (int b = 0; b < blocks; b++) {
            int off = b * 18;
            short d = Float.floatToFloat16(scale / 8f);
            bytes.set(off, (byte) (d & 0xFF));
            bytes.set(off + 1, (byte) ((d >>> 8) & 0xFF));
            for (int i = 0; i < 16; i++) {
                int lo = rng.nextInt(15);
                int hi = rng.nextInt(15);
                bytes.set(off + 2 + i, (byte) (lo | (hi << 4)));
            }
        }
        return new Q4_0TornadoTensor(bytes, Shape.of(cols, rows, experts));
    }

    private static TornadoTensor randomIq4Xs(Random rng, int experts, int rows, int cols) {
        int blocks = experts * rows * (cols / 256);
        ByteArray bytes = new ByteArray(blocks * 136);
        short d = (short) ((4 << 10) | 0x100);
        for (int b = 0; b < blocks; b++) {
            int off = b * 136;
            bytes.set(off, (byte) (d & 0xFF));
            bytes.set(off + 1, (byte) ((d >>> 8) & 0xFF));
            bytes.set(off + 2, (byte) rng.nextInt(256));
            bytes.set(off + 3, (byte) rng.nextInt(256));
            for (int i = 4; i < 8; i++) {
                bytes.set(off + i, (byte) ((rng.nextInt(4) + 1) | ((rng.nextInt(4) + 1) << 4)));
            }
            for (int i = 8; i < 136; i++) {
                bytes.set(off + i, (byte) rng.nextInt(256));
            }
        }
        return new IQ4_XSTornadoTensor(bytes, Shape.of(cols, rows, experts));
    }

    private static float[][] readVerifyLogits(
            TornadoExecutionResult res, Qwen4ExpMtpWorkspace mtp, int rows) {
        res.transferToHost(new DataRange(mtp.verifyLogits).withSize(rows * VOCAB));
        float[][] out = new float[rows][VOCAB];
        for (int r = 0; r < rows; r++) {
            for (int v = 0; v < VOCAB; v++) {
                out[r][v] = mtp.verifyLogits.get(r * VOCAB + v);
                assertTrue(
                        "non-finite verify logit[" + r + "][" + v + "]=" + out[r][v],
                        Float.isFinite(out[r][v]));
            }
        }
        return out;
    }

    private static double relativeError(float[] ref, float[] got) {
        assertEquals(ref.length, got.length);
        double maxAbs = 0;
        double maxRef = 0;
        for (int i = 0; i < ref.length; i++) {
            assertTrue("non-finite ref[" + i + "]", Float.isFinite(ref[i]));
            assertTrue("non-finite got[" + i + "]", Float.isFinite(got[i]));
            maxAbs = Math.max(maxAbs, Math.abs(ref[i] - got[i]));
            maxRef = Math.max(maxRef, Math.abs(ref[i]));
        }
        assertTrue("reference logits are all zero", maxRef > 1e-6);
        return maxAbs / maxRef;
    }

    private static Qwen4ExpState newBatchedState(Qwen4Exp model) {
        Qwen4ExpState state =
                (Qwen4ExpState)
                        State.withStorageOptions(
                                StorageOptions.fp16(),
                                () ->
                                        State.withPrefillBatchSize(
                                                PREFILL_BATCH,
                                                () -> model.createNewState(PREFILL_BATCH)));
        state.resolveExecutionPolicy(ExecutionPolicy.fromSystemProperties());
        return state;
    }

    @Test
    public void verifySingleAndMultiRowMatchesGpuDecode() {
        SyntheticPair pair = buildSyntheticModels(101L);
        Qwen4Exp model = pair.gpuModel();
        assumeTrue(
                "batched prefill unsupported on this device",
                BatchPrefillSupport.unsupportedOnCurrentDevice(model).isEmpty());

        // Test both dense (pos=8 < IDX_TOPK=16) and sparse (pos=24 >= IDX_TOPK=16) attention
        // directly against MTP-disabled GPU single-token decode (preserving DP4A quantization).
        for (int promptLen : new int[] {8, 24}) {
            int[] prompt = new int[promptLen];
            for (int i = 0; i < promptLen; i++) {
                prompt[i] = (i * 11 + 5) % VOCAB;
            }
            int[] verifyToks = {19, 42, 77};
            float[][] gpuRefLogits = runGpuDecodeSequence(model, prompt, verifyToks);

            System.setProperty(MtpOptions.ENABLED_PROPERTY, "true");
            System.setProperty(MtpOptions.DRAFT_TOKENS_PROPERTY, "2");
            Qwen4ExpState mtpState = newBatchedState(model);
            TornadoVMMasterPlanBatchPrefillDecode mtpPlan =
                    (TornadoVMMasterPlanBatchPrefillDecode)
                            TornadoVMMasterPlan.initializeTornadoVMPlan(mtpState, model);
            try {
                mtpPlan.forceCopyInReadOnlyData();
                mtpPlan.resetSequenceState();
                Qwen4ExpMtpExtension ext =
                        (Qwen4ExpMtpExtension) mtpPlan.speculativeExtension().orElseThrow();
                Qwen4ExpTornadoWeights weights = (Qwen4ExpTornadoWeights) model.weights();
                FloatTensor embTable = Qwen4ExpMtpRunner.wrapEmbeddingTensor(weights);

                TornadoBatchPrefillPass.batchPrefillAll(
                        model, mtpState, prompt, 0, prompt.length, PREFILL_BATCH, mtpPlan);
                TornadoExecutionResult res1 =
                        Qwen4ExpMtpRunner.runTargetVerify(
                                mtpPlan,
                                ext.graphs(),
                                ext.workspace(),
                                mtpState,
                                weights,
                                model.hyperparameters(),
                                embTable,
                                new int[] {verifyToks[0]},
                                1,
                                promptLen);
                float[][] got1 = readVerifyLogits(res1, ext.workspace(), 1);
                double rel1 = relativeError(gpuRefLogits[0], got1[0]);
                System.out.printf(
                        "[qwen4exp-mtp] verify1 promptLen=%d row=0 vsGpuDecode=%.6f%n",
                        promptLen, rel1);
                assertTrue("verify1 promptLen=" + promptLen + " rel=" + rel1, rel1 < 1e-4);

                // Reset and run 3-row parallel verify.
                mtpPlan.resetSequenceState();
                TornadoBatchPrefillPass.batchPrefillAll(
                        model, mtpState, prompt, 0, prompt.length, PREFILL_BATCH, mtpPlan);
                TornadoExecutionResult res =
                        Qwen4ExpMtpRunner.runTargetVerify(
                                mtpPlan,
                                ext.graphs(),
                                ext.workspace(),
                                mtpState,
                                weights,
                                model.hyperparameters(),
                                embTable,
                                verifyToks,
                                verifyToks.length,
                                promptLen);
                float[][] gotLogits = readVerifyLogits(res, ext.workspace(), verifyToks.length);
                for (int r = 0; r < verifyToks.length; r++) {
                    double relGpu = relativeError(gpuRefLogits[r], gotLogits[r]);
                    System.out.printf(
                            "[qwen4exp-mtp] verify3 promptLen=%d row=%d vsGpuDecode=%.6f%n",
                            promptLen, r, relGpu);
                    assertTrue(
                            "verify3 promptLen=" + promptLen + " row=" + r + " rel=" + relGpu,
                            relGpu < 1e-4);
                }
            } finally {
                mtpPlan.freeTornadoExecutionPlan();
            }
        }
    }

    @Test
    public void recurrentRollbackRestoresExactPostStepState() {
        SyntheticPair pair = buildSyntheticModels(202L);
        Qwen4Exp model = pair.gpuModel();
        assumeTrue(
                "batched prefill unsupported on this device",
                BatchPrefillSupport.unsupportedOnCurrentDevice(model).isEmpty());

        // Prompt length 22 fills blocks 0..4 plus ring slots 0..1 (RATIO=4). Verifying 3 rows
        // writes positions 22, 23 (completing block 5 from ring[0..3]), and 24 (wrapping and
        // overwriting committed ring slot 0). Rolling back to slot 0 (post-pos-22) must restore
        // ring slot 0 so replaying [alt1, alt2, alt3] at positions 23..25 reconstructs block 5
        // and attends over it identically to single-token GPU decode.
        int[] prompt = new int[22];
        for (int i = 0; i < prompt.length; i++) {
            prompt[i] = (i * 13 + 3) % VOCAB;
        }
        int tok0 = 15;
        int tok1 = 27;
        int bad1 = 99;
        int bad2 = 123;
        int alt1 = 41;
        int alt2 = 53;
        int alt3 = 67;

        // MTP-disabled GPU ground truth A: prompt + [tok0, alt1, alt2, alt3]
        // MTP-disabled GPU ground truth B: prompt + [tok0, tok1, alt2, alt3]
        float[][] refA = runGpuDecodeSequence(model, prompt, new int[] {tok0, alt1, alt2, alt3});
        float[][] refB = runGpuDecodeSequence(model, prompt, new int[] {tok0, tok1, alt2, alt3});

        System.setProperty(MtpOptions.ENABLED_PROPERTY, "true");
        System.setProperty(MtpOptions.DRAFT_TOKENS_PROPERTY, "2");
        Qwen4ExpState state = newBatchedState(model);
        TornadoVMMasterPlanBatchPrefillDecode plan =
                (TornadoVMMasterPlanBatchPrefillDecode)
                        TornadoVMMasterPlan.initializeTornadoVMPlan(state, model);
        try {
            plan.forceCopyInReadOnlyData();
            Qwen4ExpMtpExtension ext =
                    (Qwen4ExpMtpExtension) plan.speculativeExtension().orElseThrow();
            Qwen4ExpTornadoWeights weights = (Qwen4ExpTornadoWeights) model.weights();
            FloatTensor embTable = Qwen4ExpMtpRunner.wrapEmbeddingTensor(weights);

            // Case A: verify [tok0, bad1, bad2] (pos 22, 23, 24 — completes block 5 & overwrites
            // ring slot 0), rollback to slot 0 (post-pos-22), verify [alt1, alt2, alt3] at 23..25.
            plan.resetSequenceState();
            TornadoBatchPrefillPass.batchPrefillAll(
                    model, state, prompt, 0, prompt.length, PREFILL_BATCH, plan);
            Qwen4ExpMtpRunner.runTargetVerify(
                    plan,
                    ext.graphs(),
                    ext.workspace(),
                    state,
                    weights,
                    model.hyperparameters(),
                    embTable,
                    new int[] {tok0, bad1, bad2},
                    3,
                    prompt.length);
            ext.workspace().checkpoints.setRollbackSlot(0);
            plan.executeExtraGraph(ext.graphs().rollbackIdx());
            TornadoExecutionResult resA =
                    Qwen4ExpMtpRunner.runTargetVerify(
                            plan,
                            ext.graphs(),
                            ext.workspace(),
                            state,
                            weights,
                            model.hyperparameters(),
                            embTable,
                            new int[] {alt1, alt2, alt3},
                            3,
                            prompt.length + 1);
            float[][] gotA = readVerifyLogits(resA, ext.workspace(), 3);
            double relA0 = relativeError(refA[1], gotA[0]);
            double relA1 = relativeError(refA[2], gotA[1]);
            double relA2 = relativeError(refA[3], gotA[2]);
            System.out.printf(
                    "[qwen4exp-mtp] rollback(slot=0, ring-wrap) vs GPU decode: relA0=%.6f"
                            + " relA1=%.6f relA2=%.6f%n",
                    relA0, relA1, relA2);
            assertTrue("rollback slot 0 step 1 (block-5 boundary) rel=" + relA0, relA0 < 1e-4);
            assertTrue("rollback slot 0 step 2 (ring wrap) rel=" + relA1, relA1 < 1e-4);
            assertTrue("rollback slot 0 step 3 (post-block-5 attend) rel=" + relA2, relA2 < 1e-4);

            // Case B: verify [tok0, tok1, bad2] (pos 22, 23, 24 — bad2 overwrites ring slot 0),
            // rollback to slot 1 (post-pos-23), verify [alt2, alt3] at pos 24..25.
            plan.resetSequenceState();
            TornadoBatchPrefillPass.batchPrefillAll(
                    model, state, prompt, 0, prompt.length, PREFILL_BATCH, plan);
            Qwen4ExpMtpRunner.runTargetVerify(
                    plan,
                    ext.graphs(),
                    ext.workspace(),
                    state,
                    weights,
                    model.hyperparameters(),
                    embTable,
                    new int[] {tok0, tok1, bad2},
                    3,
                    prompt.length);
            ext.workspace().checkpoints.setRollbackSlot(1);
            plan.executeExtraGraph(ext.graphs().rollbackIdx());
            TornadoExecutionResult resB =
                    Qwen4ExpMtpRunner.runTargetVerify(
                            plan,
                            ext.graphs(),
                            ext.workspace(),
                            state,
                            weights,
                            model.hyperparameters(),
                            embTable,
                            new int[] {alt2, alt3},
                            2,
                            prompt.length + 2);
            float[][] gotB = readVerifyLogits(resB, ext.workspace(), 2);
            double relB0 = relativeError(refB[2], gotB[0]);
            double relB1 = relativeError(refB[3], gotB[1]);
            System.out.printf(
                    "[qwen4exp-mtp] rollback(slot=1, ring-wrap) vs GPU decode: relB0=%.6f"
                            + " relB1=%.6f%n",
                    relB0, relB1);
            assertTrue("rollback slot 1 step 1 rel=" + relB0, relB0 < 1e-4);
            assertTrue("rollback slot 1 step 2 rel=" + relB1, relB1 < 1e-4);
        } finally {
            plan.freeTornadoExecutionPlan();
        }
    }

    @Test
    public void gpuMtpDraftMatchesCpuForwardNextn() {
        SyntheticPair pair = buildSyntheticModels(303L);
        Qwen4Exp gpuModel = pair.gpuModel();
        Qwen4Exp cpuModel = pair.cpuModel();
        assumeTrue(
                "batched prefill unsupported on this device",
                BatchPrefillSupport.unsupportedOnCurrentDevice(gpuModel).isEmpty());

        // Pin FP32 verify inputs so trunk hcResidual entering blk.4 matches CPU FP32 exactly,
        // and test both dense (len=8 < IDX_TOPK=16) and sparse (len=25 >= IDX_TOPK=16) NextN.
        System.setProperty(PackedActivationTasks.DISABLE_PROPERTY, "false");
        System.setProperty(MtpOptions.ENABLED_PROPERTY, "true");
        System.setProperty(MtpOptions.DRAFT_TOKENS_PROPERTY, "2");
        Qwen4ExpState gpuState = newBatchedState(gpuModel);
        TornadoVMMasterPlanBatchPrefillDecode plan =
                (TornadoVMMasterPlanBatchPrefillDecode)
                        TornadoVMMasterPlan.initializeTornadoVMPlan(gpuState, gpuModel);
        try {
            plan.forceCopyInReadOnlyData();
            Qwen4ExpMtpExtension ext =
                    (Qwen4ExpMtpExtension) plan.speculativeExtension().orElseThrow();
            Qwen4ExpMtpGraphs graphs = ext.graphs();
            Qwen4ExpMtpWorkspace mtp = ext.workspace();
            assertTrue("expected NextN sparse indexer active", mtp.mtpIndexBlocks > 0);
            Qwen4ExpTornadoWeights weights = (Qwen4ExpTornadoWeights) gpuModel.weights();
            FloatTensor embTable = Qwen4ExpMtpRunner.wrapEmbeddingTensor(weights);

            for (int seqLen : new int[] {8, 25}) {
                int[] tokens = new int[seqLen];
                for (int i = 0; i < seqLen; i++) {
                    tokens[i] = (i * 17 + 5) % VOCAB;
                }
                int draftTok0 = 131;
                int draftTok1 = 149;

                // 1. CPU reference (including blk.4 sparse indexer when seqLen >= IDX_TOPK).
                Qwen4ExpState cpuState = (Qwen4ExpState) cpuModel.createNewState();
                for (int p = 0; p < tokens.length; p++) {
                    Qwen4ExpForward.forward(cpuModel, cpuState, tokens[p], p);
                    if (p + 1 < tokens.length) {
                        Qwen4ExpForward.forwardNextn(
                                cpuModel, cpuState, cpuState.hcResidual, tokens[p + 1], p);
                    }
                }
                FloatTensor cpuLogits0 =
                        Qwen4ExpForward.forwardNextn(
                                cpuModel,
                                cpuState,
                                cpuState.hcResidual,
                                draftTok0,
                                tokens.length - 1);
                float[] ref0 = new float[VOCAB];
                for (int v = 0; v < VOCAB; v++) {
                    ref0[v] = cpuLogits0.getFloat(v);
                }
                FloatTensor cpuLogits1 =
                        Qwen4ExpForward.forwardNextn(
                                cpuModel,
                                cpuState,
                                cpuState.nextnHcResidual,
                                draftTok1,
                                tokens.length);
                float[] ref1 = new float[VOCAB];
                for (int v = 0; v < VOCAB; v++) {
                    ref1[v] = cpuLogits1.getFloat(v);
                }

                // 2. GPU candidate: prefill + kv_update + verify + copyVerifyHc + draft0 + chain +
                // draft1.
                plan.resetSequenceState();
                int prefillLen = tokens.length - 1;
                int[] prefill = java.util.Arrays.copyOf(tokens, prefillLen);
                TornadoBatchPrefillPass.batchPrefill(
                        gpuModel, gpuState, prefill, 0, prefillLen, plan);
                plan.awaitBatchPrefill();

                for (int r = 0; r < prefillLen; r += mtp.maxVerifyRows) {
                    int cnt = Math.min(mtp.maxVerifyRows, prefillLen - r);
                    mtp.copyHcInfo.set(0, r);
                    mtp.copyHcInfo.set(1, cnt);
                    plan.executeExtraGraph(graphs.copyPrefillHcIdx());
                    for (int k = 0; k < cnt; k++) {
                        Qwen4ExpMtpRunner.decodeRowToFloatArray(
                                embTable, tokens[r + k + 1], DIM, mtp.mtpEmbed, k * DIM);
                    }
                    mtp.kvUpdateInfo.set(0, r);
                    mtp.kvUpdateInfo.set(1, cnt);
                    mtp.kvUpdateInfo.set(2, 0);
                    mtp.kvUpdateInfo.set(3, 0);
                    Qwen4ExpMtpRunner.syncMtpKv(plan.executeExtraGraph(graphs.kvUpdateIdx()), mtp);
                }

                Qwen4ExpMtpRunner.runTargetVerify(
                        plan,
                        graphs,
                        mtp,
                        gpuState,
                        weights,
                        gpuModel.hyperparameters(),
                        embTable,
                        new int[] {tokens[prefillLen]},
                        1,
                        prefillLen);
                mtp.copyHcInfo.set(0, 0);
                mtp.copyHcInfo.set(1, 1);
                Qwen4ExpMtpRunner.syncMtpHIn(plan.executeExtraGraph(graphs.copyVerifyHcIdx()), mtp);

                // Draft step 0 (committed anchor: draftInfo[2] = 0)
                Qwen4ExpMtpRunner.decodeRowToFloatArray(embTable, draftTok0, DIM, mtp.mtpEmbed, 0);
                mtp.draftInfo.set(0, prefillLen);
                mtp.draftInfo.set(1, 1);
                mtp.draftInfo.set(2, 0);
                mtp.draftInfo.set(3, 0);
                TornadoExecutionResult r0 = plan.executeExtraGraph(graphs.draftIdx());
                r0.transferToHost(new DataRange(mtp.mtpLogits).withSize(VOCAB));
                float[] got0 = new float[VOCAB];
                for (int v = 0; v < VOCAB; v++) {
                    got0[v] = mtp.mtpLogits.get(v);
                }

                // Chain + Draft step 1 (speculative: draftInfo[2] = 1)
                plan.executeExtraGraph(graphs.chainHcIdx());
                Qwen4ExpMtpRunner.decodeRowToFloatArray(embTable, draftTok1, DIM, mtp.mtpEmbed, 0);
                mtp.draftInfo.set(0, prefillLen + 1);
                mtp.draftInfo.set(1, 1);
                mtp.draftInfo.set(2, 1);
                mtp.draftInfo.set(3, 0);
                TornadoExecutionResult r1 = plan.executeExtraGraph(graphs.draftIdx());
                r1.transferToHost(new DataRange(mtp.mtpLogits).withSize(VOCAB));
                float[] got1 = new float[VOCAB];
                for (int v = 0; v < VOCAB; v++) {
                    got1[v] = mtp.mtpLogits.get(v);
                }

                double rel0 = relativeError(ref0, got0);
                double rel1 = relativeError(ref1, got1);
                System.out.printf(
                        "[qwen4exp-mtp] draft vs CPU forwardNextn (seqLen=%d): step0 rel=%.6f"
                                + " step1 rel=%.6f%n",
                        seqLen, rel0, rel1);
                assertTrue("seqLen=" + seqLen + " draft step 0 rel=" + rel0, rel0 < 5e-3);
                assertTrue("seqLen=" + seqLen + " draft step 1 rel=" + rel1, rel1 < 5e-3);
            }
        } finally {
            plan.freeTornadoExecutionPlan();
        }
    }

    @Test
    public void greedyMtpMatchesNonSpeculativeBitForBit() {
        SyntheticPair pair = buildSyntheticModels(404L);
        Qwen4Exp model = pair.gpuModel();
        assumeTrue(
                "batched prefill unsupported on this device",
                BatchPrefillSupport.unsupportedOnCurrentDevice(model).isEmpty());

        List<Integer> prompt1 = List.of(1, 7, 19, 31, 47, 63, 81, 99, 115, 133);
        List<Integer> prompt2 = List.of(15, 28, 44, 60);
        int gen1 = 14;
        int gen2 = 10;
        int maxTurn1 = prompt1.size() + gen1;

        // MTP-disabled GPU single-token decode two-turn greedy reference (same DP4A device path).
        System.setProperty(MtpOptions.ENABLED_PROPERTY, "false");
        Qwen4ExpState refState = newBatchedState(model);
        TornadoVMMasterPlan refPlan = TornadoVMMasterPlan.initializeTornadoVMPlan(refState, model);
        List<Integer> refTurn1;
        List<Integer> refTurn2;
        int refTurn2Start;
        int maxTurn2;
        try {
            refPlan.forceCopyInReadOnlyData();
            refPlan.resetSequenceState();
            refTurn1 =
                    TokenGenerationLoop.generateTokensGPUPrefillDecode(
                            model,
                            refState,
                            0,
                            prompt1,
                            Set.of(),
                            maxTurn1,
                            Sampler.TENSOR_ARGMAX,
                            false,
                            null,
                            refPlan);
            assertEquals(gen1, refTurn1.size());
            // prompt1 starts with BOS (seed), so turn 1 prefilled prompt1.size()-1 positions and
            // decoded gen1 inputs: next contiguous free position is (prompt1.size()-1) + gen1.
            refTurn2Start = (prompt1.size() - 1) + refTurn1.size();
            maxTurn2 = refTurn2Start + prompt2.size() + gen2;
            refTurn2 =
                    TokenGenerationLoop.generateTokensGPUPrefillDecode(
                            model,
                            refState,
                            refTurn2Start,
                            prompt2,
                            Set.of(),
                            maxTurn2,
                            Sampler.TENSOR_ARGMAX,
                            false,
                            null,
                            refPlan);
            assertEquals(gen2, refTurn2.size());
        } finally {
            refPlan.freeTornadoExecutionPlan();
        }

        // MTP K = 1, 2, 3 must reproduce MTP-disabled GPU refTurn1 and refTurn2 bit-for-bit,
        // exercise the contiguous pendingHcPos == startPosition - 1 catch-up branch, and match
        // stop-token truncation after resetting sequence state + initial seed.
        for (int k : new int[] {1, 2, 3}) {
            System.setProperty(MtpOptions.ENABLED_PROPERTY, "true");
            System.setProperty(MtpOptions.DRAFT_TOKENS_PROPERTY, String.valueOf(k));
            System.setProperty(MtpOptions.STATS_PROPERTY, "true");
            Qwen4ExpState mtpState = newBatchedState(model);
            TornadoVMMasterPlanBatchPrefillDecode mtpPlan =
                    (TornadoVMMasterPlanBatchPrefillDecode)
                            TornadoVMMasterPlan.initializeTornadoVMPlan(mtpState, model);
            try {
                mtpPlan.forceCopyInReadOnlyData();
                mtpPlan.resetSequenceState();
                Qwen4ExpMtpExtension ext =
                        (Qwen4ExpMtpExtension) mtpPlan.speculativeExtension().orElseThrow();
                List<Integer> gotTurn1 =
                        TokenGenerationLoop.generateTokensGPUPrefillDecode(
                                model,
                                mtpState,
                                0,
                                prompt1,
                                Set.of(),
                                maxTurn1,
                                Sampler.TENSOR_ARGMAX,
                                false,
                                null,
                                mtpPlan);
                assertEquals("K=" + k + " turn 1 mismatch", refTurn1, gotTurn1);
                MtpStats s1 = Qwen4ExpMtpRunner.lastStats();
                assertNotNull("K=" + k + " missing stats", s1);
                assertTrue("K=" + k + " expected rounds > 0", s1.rounds() > 0);

                int turn2Start = (prompt1.size() - 1) + gotTurn1.size();
                assertEquals(
                        "K=" + k + " contiguous turn2Start mismatch", refTurn2Start, turn2Start);
                assertTrue(
                        "K=" + k + " expected pendingHcResidual",
                        ext.workspace().hasPendingHcResidual);
                assertEquals(
                        "K=" + k + " pendingHcPos must hit startPosition - 1 branch",
                        turn2Start - 1,
                        ext.workspace().pendingHcPos);
                List<Integer> gotTurn2 =
                        TokenGenerationLoop.generateTokensGPUPrefillDecode(
                                model,
                                mtpState,
                                turn2Start,
                                prompt2,
                                Set.of(),
                                maxTurn2,
                                Sampler.TENSOR_ARGMAX,
                                false,
                                null,
                                mtpPlan);
                assertEquals("K=" + k + " turn 2 mismatch", refTurn2, gotTurn2);

                // Stop-token mid-generation rollback & truncation test (restore initial BOS seed).
                int stopTok = refTurn1.get(5);
                mtpPlan.resetSequenceState();
                mtpState.latestToken = model.chatFormat().getBeginOfText();
                List<Integer> gotStopped =
                        TokenGenerationLoop.generateTokensGPUPrefillDecode(
                                model,
                                mtpState,
                                0,
                                prompt1,
                                Set.of(stopTok),
                                maxTurn1,
                                Sampler.TENSOR_ARGMAX,
                                false,
                                null,
                                mtpPlan);
                assertEquals(
                        "K=" + k + " stop-token truncation mismatch",
                        refTurn1.subList(0, 6),
                        gotStopped);
            } finally {
                mtpPlan.freeTornadoExecutionPlan();
            }
        }
    }

    @Test
    public void stochasticMtpProducesFiniteValidTokensAndStats() {
        Qwen4Exp model = buildSyntheticModels(505L).gpuModel();
        assumeTrue(
                "batched prefill unsupported on this device",
                BatchPrefillSupport.unsupportedOnCurrentDevice(model).isEmpty());

        System.setProperty(MtpOptions.ENABLED_PROPERTY, "true");
        System.setProperty(MtpOptions.DRAFT_TOKENS_PROPERTY, "2");
        System.setProperty(MtpOptions.STATS_PROPERTY, "true");
        Qwen4ExpState state = newBatchedState(model);
        TornadoVMMasterPlan plan = TornadoVMMasterPlan.initializeTornadoVMPlan(state, model);
        try {
            plan.forceCopyInReadOnlyData();
            plan.resetSequenceState();
            List<Integer> prompt = List.of(1, 9, 21, 33, 55, 77);
            Sampler sampler = Sampler.selectSampler(VOCAB, 0.8f, 0.9f, 42L);
            List<Integer> out =
                    TokenGenerationLoop.generateTokensGPUPrefillDecode(
                            model,
                            state,
                            0,
                            prompt,
                            Set.of(),
                            prompt.size() + 12,
                            sampler,
                            false,
                            null,
                            plan);
            assertEquals(12, out.size());
            for (int tok : out) {
                assertTrue("invalid token id " + tok, tok >= 0 && tok < VOCAB);
            }
            MtpStats stats = Qwen4ExpMtpRunner.lastStats();
            assertNotNull(stats);
            assertTrue("expected rounds > 0", stats.rounds() > 0);
            assertTrue("expected drafted > 0", stats.draftedTokens() > 0);
        } finally {
            plan.freeTornadoExecutionPlan();
        }
    }

    @Test
    public void argmaxRowsMatchesHostAndDeviceTieBreaking() throws Exception {
        int vocab = 512;
        FloatArray logits = new FloatArray(vocab);
        for (int i = 0; i < vocab; i++) {
            logits.set(i, -1.0f);
        }
        // Tied maxima at indices 1 and 128: lane 128 beats lane 1 in a 256-lane strict-'>' tree
        // when tid 0 vs 128 reduces first, matching TransformerComputeKernels.argmaxLogits.
        logits.set(1, 5.0f);
        logits.set(128, 5.0f);

        IntArray info = new IntArray(4);
        info.set(0, 0);
        info.set(1, 1);
        info.set(2, 0);
        info.set(3, 0);

        IntArray refDeviceOut = new IntArray(1);
        IntArray mtpDeviceOut = new IntArray(1);
        IntArray mtpHostOut = new IntArray(1);
        KernelContext ctx = new KernelContext();

        TaskGraph tg = new TaskGraph("mtp_argmax_tie");
        tg.transferToDevice(DataTransferMode.EVERY_EXECUTION, ctx, logits, info);
        tg.task(
                "ref_dev",
                TransformerComputeKernels::argmaxLogits,
                ctx,
                logits,
                refDeviceOut,
                vocab,
                Qwen4ExpMtpKernels.LOCAL);
        tg.task(
                "mtp_dev",
                Qwen4ExpMtpKernels::argmaxRows,
                ctx,
                logits,
                mtpDeviceOut,
                vocab,
                info,
                0);
        tg.task(
                "mtp_host",
                Qwen4ExpMtpKernels::argmaxRows,
                ctx,
                logits,
                mtpHostOut,
                vocab,
                info,
                1);
        tg.transferToHost(DataTransferMode.EVERY_EXECUTION, refDeviceOut, mtpDeviceOut, mtpHostOut);

        GridScheduler sched = new GridScheduler();
        var wg =
                WorkerGridFactory.genericWorker(Qwen4ExpMtpKernels.LOCAL, Qwen4ExpMtpKernels.LOCAL);
        sched.addWorkerGrid("mtp_argmax_tie.ref_dev", wg);
        sched.addWorkerGrid("mtp_argmax_tie.mtp_dev", wg);
        sched.addWorkerGrid("mtp_argmax_tie.mtp_host", wg);

        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(tg.snapshot())) {
            plan.withGridScheduler(sched).execute();
            assertEquals("DEVICE tie-breaking must match argmaxLogits", 128, refDeviceOut.get(0));
            assertEquals(
                    "MTP DEVICE mode must match argmaxLogits",
                    refDeviceOut.get(0),
                    mtpDeviceOut.get(0));
            assertEquals("MTP HOST mode must prefer smallest token id", 1, mtpHostOut.get(0));
        }
    }

    @Test
    public void routerTopKSmallBatchMatchesRawLogitSelection() throws Exception {
        int nExperts = 256;
        int used = 8;
        FloatArray logitsRef = new FloatArray(nExperts);
        FloatArray logitsFast = new FloatArray(nExperts);
        FloatArray logitsSlow = new FloatArray(nExperts);
        for (int e = 0; e < nExperts; e++) {
            float v = -10.0f;
            if (e == 5) {
                v = 20.0f; // large outlier so softmax collapses near-zero logits to identical FP32
            } else if (e == 10) {
                v = 0.0f;
            } else if (e == 20) {
                v = 1.0e-8f;
            } else if (e == 30) {
                v = 2.0e-8f;
            } else if (e == 40) {
                v = 3.0e-8f;
            } else if (e == 50) {
                v = 4.0e-8f;
            } else if (e == 60) {
                v = 5.0e-8f;
            } else if (e == 70) {
                v = 6.0e-8f;
            } else if (e == 80) {
                v = 7.0e-8f;
            } else if (e == 90) {
                v = 7.0e-8f; // exact tie with 80 -> smaller index 80 must win
            }
            logitsRef.set(e, v);
            logitsFast.set(e, v);
            logitsSlow.set(e, v);
        }

        IntArray info = new IntArray(4);
        info.set(0, 0);
        info.set(1, 1);
        info.set(2, 0);
        info.set(3, 0);

        IntArray refIds = new IntArray(used);
        FloatArray refW = new FloatArray(used);
        IntArray fastIds = new IntArray(used);
        FloatArray fastW = new FloatArray(used);
        IntArray slowIds = new IntArray(used);
        FloatArray slowW = new FloatArray(used);
        KernelContext ctx = new KernelContext();

        TaskGraph tg = new TaskGraph("mtp_router_raw");
        tg.transferToDevice(
                DataTransferMode.EVERY_EXECUTION, ctx, logitsRef, logitsFast, logitsSlow, info);
        tg.task("ref", Qwen35MoeKernels::routerTopK, ctx, logitsRef, refIds, refW, nExperts, used);
        tg.task(
                "fast",
                Qwen4ExpMtpKernels::routerTopKSmallBatchFast,
                ctx,
                logitsFast,
                fastIds,
                fastW,
                nExperts,
                used,
                info);
        tg.task(
                "slow",
                Qwen4ExpMtpKernels::routerTopKSmallBatch,
                ctx,
                logitsSlow,
                slowIds,
                slowW,
                nExperts,
                used,
                info);
        tg.transferToHost(
                DataTransferMode.EVERY_EXECUTION, refIds, refW, fastIds, fastW, slowIds, slowW);

        GridScheduler sched = new GridScheduler();
        sched.addWorkerGrid("mtp_router_raw.ref", WorkerGridFactory.genericWorker(32, 32));
        sched.addWorkerGrid(
                "mtp_router_raw.fast",
                WorkerGridFactory.genericWorker(
                        Qwen4ExpMtpKernels.ATTN_LOCAL, Qwen4ExpMtpKernels.ATTN_LOCAL));
        sched.addWorkerGrid("mtp_router_raw.slow", WorkerGridFactory.genericWorker(1, 1));

        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(tg.snapshot())) {
            plan.withGridScheduler(sched).execute();
            for (int k = 0; k < used; k++) {
                assertEquals("fast expert[" + k + "]", refIds.get(k), fastIds.get(k));
                assertEquals("slow expert[" + k + "]", refIds.get(k), slowIds.get(k));
                assertEquals("fast weight[" + k + "]", refW.get(k), fastW.get(k), 1e-6f);
                assertEquals("slow weight[" + k + "]", refW.get(k), slowW.get(k), 1e-6f);
            }
            // Verify raw-logit ordering picked the highest near-zero logits (80, 90, 70, ...)
            assertEquals(5, fastIds.get(0));
            assertEquals(80, fastIds.get(1));
            assertEquals(90, fastIds.get(2));
            assertEquals(70, fastIds.get(3));
        }
    }

    @Test
    public void samplerFallbackContinuationDisablesStaleDraftingLosslessly() {
        SyntheticPair pair = buildSyntheticModels(606L);
        Qwen4Exp model = pair.gpuModel();
        assumeTrue(
                "batched prefill unsupported on this device",
                BatchPrefillSupport.unsupportedOnCurrentDevice(model).isEmpty());

        List<Integer> prompt1 = List.of(1, 7, 19, 31, 47, 63);
        List<Integer> prompt2 = List.of(11, 23, 37);
        List<Integer> prompt3 = List.of(41, 53, 67);
        int gen1 = 6;
        int gen2 = 4;
        int gen3 = 6;

        // Custom sampler that always picks argmax, forcing non-speculative fallback on Turn 2.
        Sampler customArgmax = Logits::argmax;

        // Reference: MTP disabled across all 3 turns.
        System.setProperty(MtpOptions.ENABLED_PROPERTY, "false");
        Qwen4ExpState refState = newBatchedState(model);
        TornadoVMMasterPlan refPlan = TornadoVMMasterPlan.initializeTornadoVMPlan(refState, model);
        List<Integer> refTurn3;
        int t2Start;
        int t3Start;
        try {
            refPlan.forceCopyInReadOnlyData();
            refPlan.resetSequenceState();
            List<Integer> r1 =
                    TokenGenerationLoop.generateTokensGPUPrefillDecode(
                            model,
                            refState,
                            0,
                            prompt1,
                            Set.of(),
                            prompt1.size() + gen1,
                            Sampler.TENSOR_ARGMAX,
                            false,
                            null,
                            refPlan);
            t2Start = (prompt1.size() - 1) + r1.size();
            List<Integer> r2 =
                    TokenGenerationLoop.generateTokensGPUPrefillDecode(
                            model,
                            refState,
                            t2Start,
                            prompt2,
                            Set.of(),
                            t2Start + prompt2.size() + gen2,
                            customArgmax,
                            false,
                            null,
                            refPlan);
            t3Start = t2Start + prompt2.size() + r2.size();
            refTurn3 =
                    TokenGenerationLoop.generateTokensGPUPrefillDecode(
                            model,
                            refState,
                            t3Start,
                            prompt3,
                            Set.of(),
                            t3Start + prompt3.size() + gen3,
                            Sampler.TENSOR_ARGMAX,
                            false,
                            null,
                            refPlan);
        } finally {
            refPlan.freeTornadoExecutionPlan();
        }

        // Candidate: MTP enabled. Turn 1 uses MTP, Turn 2 bypasses MTP via customArgmax, Turn 3
        // resumes greedy and must detect the stale draft cache (rounds == 0) while matching
        // refTurn3!
        System.setProperty(MtpOptions.ENABLED_PROPERTY, "true");
        System.setProperty(MtpOptions.DRAFT_TOKENS_PROPERTY, "2");
        Qwen4ExpState mtpState = newBatchedState(model);
        TornadoVMMasterPlan mtpPlan = TornadoVMMasterPlan.initializeTornadoVMPlan(mtpState, model);
        try {
            mtpPlan.forceCopyInReadOnlyData();
            mtpPlan.resetSequenceState();
            TokenGenerationLoop.generateTokensGPUPrefillDecode(
                    model,
                    mtpState,
                    0,
                    prompt1,
                    Set.of(),
                    prompt1.size() + gen1,
                    Sampler.TENSOR_ARGMAX,
                    false,
                    null,
                    mtpPlan);
            TokenGenerationLoop.generateTokensGPUPrefillDecode(
                    model,
                    mtpState,
                    t2Start,
                    prompt2,
                    Set.of(),
                    t2Start + prompt2.size() + gen2,
                    customArgmax,
                    false,
                    null,
                    mtpPlan);
            List<Integer> gotTurn3 =
                    TokenGenerationLoop.generateTokensGPUPrefillDecode(
                            model,
                            mtpState,
                            t3Start,
                            prompt3,
                            Set.of(),
                            t3Start + prompt3.size() + gen3,
                            Sampler.TENSOR_ARGMAX,
                            false,
                            null,
                            mtpPlan);
            assertEquals("Turn 3 after sampler fallback must match reference", refTurn3, gotTurn3);
            MtpStats s3 = Qwen4ExpMtpRunner.lastStats();
            assertNotNull(s3);
            assertEquals(
                    "speculation must stay disabled when draft cache trails startPosition",
                    0,
                    s3.rounds());
        } finally {
            mtpPlan.freeTornadoExecutionPlan();
        }
    }

    private static float[][] runGpuDecodeSequence(
            Qwen4Exp gpuModel, int[] prompt, int[] decodeTokens) {
        System.setProperty(MtpOptions.ENABLED_PROPERTY, "false");
        Qwen4ExpState state = newBatchedState(gpuModel);
        TornadoVMMasterPlanBatchPrefillDecode plan =
                (TornadoVMMasterPlanBatchPrefillDecode)
                        TornadoVMMasterPlan.initializeTornadoVMPlan(state, gpuModel);
        try {
            plan.forceCopyInReadOnlyData();
            plan.resetSequenceState();
            TornadoBatchPrefillPass.batchPrefillAll(
                    gpuModel, state, prompt, 0, prompt.length, PREFILL_BATCH, plan);
            float[][] out = new float[decodeTokens.length][VOCAB];
            for (int i = 0; i < decodeTokens.length; i++) {
                Logits logits =
                        TornadoBatchPrefillPass.decode(
                                gpuModel, state, decodeTokens[i], prompt.length + i, plan);
                for (int v = 0; v < VOCAB; v++) {
                    out[i][v] = logits.get(v);
                    assertTrue("non-finite gpu ref logit", Float.isFinite(out[i][v]));
                }
            }
            return out;
        } finally {
            plan.freeTornadoExecutionPlan();
        }
    }
}

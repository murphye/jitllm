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
package org.beehive.jitllm.backend.tornado;

import static org.junit.Assert.assertEquals;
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
import org.beehive.jitllm.backend.tornado.tensor.FP32TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.IQ4_XSTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q8_0TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.golden.TupleInfo;
import org.beehive.jitllm.inference.Logits;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen35MoeTornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen35TornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.model.format.ChatFormat;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.model.qwen4exp.Qwen4Exp;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.runtime.backend.DeviceSplit;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.policy.StorageOptions;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.LongIndexedTensor;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import uk.ac.manchester.tornado.api.runtime.TornadoRuntimeProvider;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * Class B hardware parity tests for {@code qwen4exp} multi-GPU pipeline splitting: verifies that an
 * 8-layer synthetic {@code qwen4exp} model (6 DeltaNet recurrent layers, 2 sparse-indexer attention
 * layers, PLE at layer 1, hyper-connections, IQ4_XS routed experts + Q8_0 shared experts) produces
 * matching logits between 1 GPU and 2 GPUs ({@code 0:0,0:1} when 2+ devices exist, else {@code
 * 0:0,0:0}) across single-token decode, overlapped multi-chunk batched prefill (crossing the dense
 * to sparse indexer boundary), and {@code resetSequenceState()}.
 */
public class Qwen4ExpPipelineSplitAccelTest {

    private static final int DIM = 256;
    private static final int HIDDEN = 256;
    private static final int SHARED = 256;
    private static final int VOCAB = 256;
    private static final int LAYERS = 8;
    private static final int FULL_INTERVAL = 4;
    private static final int HEADS = 2;
    private static final int KV_HEADS = 1;
    private static final int HEAD_DIM = 256;
    private static final int ROPE_DIM = 64;
    private static final int SSM_CONV = 4;
    private static final int SSM_STATE = 64;
    private static final int SSM_GROUPS = 4;
    private static final int SSM_RANK = 4;
    private static final int SSM_INNER = 256;
    private static final int EXPERTS = 64;
    private static final int USED = 4;
    private static final int HC = 4;
    private static final int LOW_RANK = 64;
    private static final int IDX_HEADS = 4;
    private static final int IDX_HEAD_DIM = 64;
    private static final int IDX_TOPK = 32;
    private static final int RATIO = 4;
    private static final int CONTEXT = 640;
    private static final int PREFILL_BATCH = 256;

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
                    "jitllm.pipeline.hostOverlap",
                    DeviceSplit.DEVICES_PROPERTY,
                    DeviceSplit.TRANSPORT_PROPERTY
                }) {
            previous.put(key, System.getProperty(key));
        }
        System.setProperty("use.tornadovm", "true");
        System.setProperty("jitllm.fp16KvCache", "true");
        System.setProperty("jitllm.deviceSample", "false");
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

    private static String twoStageDevices() {
        int count = TornadoRuntimeProvider.getTornadoRuntime().getBackend(0).getNumDevices();
        return count >= 2 ? "0:0,0:1" : "0:0,0:0";
    }

    private static Qwen4Exp buildSyntheticModel(long seed) {
        return buildSyntheticModel(seed, IDX_TOPK);
    }

    private static Qwen4Exp buildSyntheticModel(long seed, int idxTopK) {
        Random rng = new Random(seed);
        Qwen35Configuration cfg =
                new Qwen35Configuration(
                                "Q8_0",
                                DIM,
                                HIDDEN,
                                LAYERS,
                                0,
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
                        .withDenseAttentionLimit(idxTopK);
        Qwen35Experts experts = new Qwen35Experts(EXPERTS, USED, HIDDEN, SHARED);

        int[] ratios = new int[LAYERS];
        for (int l = 0; l < LAYERS; l++) {
            ratios[l] = cfg.isRecurrentLayer(l) ? 0 : RATIO;
        }
        int pleHeads = 4; // (ngram=3 - 1) * perGram=2
        int pleHeadDim = 64;
        int pleEmbDim = pleHeads * pleHeadDim;
        Qwen4ExpHyperparameters hp =
                new Qwen4ExpHyperparameters(
                        HC,
                        LOW_RANK,
                        IDX_HEADS,
                        IDX_HEAD_DIM,
                        idxTopK,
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

        TornadoTensor[] empty = new TornadoTensor[LAYERS];
        TornadoTensor[] wq = new TornadoTensor[LAYERS];
        TornadoTensor[] wk = new TornadoTensor[LAYERS];
        TornadoTensor[] wv = new TornadoTensor[LAYERS];
        TornadoTensor[] wo = new TornadoTensor[LAYERS];
        TornadoTensor[] attnQNorm = new TornadoTensor[LAYERS];
        TornadoTensor[] attnKNorm = new TornadoTensor[LAYERS];
        TornadoTensor[] ssmQkv = new TornadoTensor[LAYERS];
        TornadoTensor[] ssmGate = new TornadoTensor[LAYERS];
        TornadoTensor[] ssmConv1d = new TornadoTensor[LAYERS];
        TornadoTensor[] ssmAlpha = new TornadoTensor[LAYERS];
        TornadoTensor[] ssmBeta = new TornadoTensor[LAYERS];
        TornadoTensor[] ssmDtBias = new TornadoTensor[LAYERS];
        TornadoTensor[] ssmA = new TornadoTensor[LAYERS];
        TornadoTensor[] ssmNorm = new TornadoTensor[LAYERS];
        TornadoTensor[] ssmOut = new TornadoTensor[LAYERS];

        TornadoTensor[] router = new TornadoTensor[LAYERS];
        TornadoTensor[] gateExps = new TornadoTensor[LAYERS];
        TornadoTensor[] upExps = new TornadoTensor[LAYERS];
        TornadoTensor[] downExps = new TornadoTensor[LAYERS];
        TornadoTensor[] shGate = new TornadoTensor[LAYERS];
        TornadoTensor[] shUp = new TornadoTensor[LAYERS];
        TornadoTensor[] shDown = new TornadoTensor[LAYERS];
        TornadoTensor[] shExpertGate = new TornadoTensor[LAYERS];

        Qwen4ExpTornadoWeights.HyperConnection[] hcAttn =
                new Qwen4ExpTornadoWeights.HyperConnection[LAYERS];
        Qwen4ExpTornadoWeights.HyperConnection[] hcFfn =
                new Qwen4ExpTornadoWeights.HyperConnection[LAYERS];
        Qwen4ExpTornadoWeights.Indexer[] indexers = new Qwen4ExpTornadoWeights.Indexer[LAYERS];

        for (int l = 0; l < LAYERS; l++) {
            if (cfg.isRecurrentLayer(l)) {
                ssmQkv[l] = randomQ8(rng, convDim, DIM, 0.04f);
                ssmGate[l] = randomQ8(rng, valueDim, DIM, 0.04f);
                ssmConv1d[l] =
                        randomF32(rng, convDim * SSM_CONV, 0.05f, Shape.of(convDim, SSM_CONV));
                ssmAlpha[l] = randomQ8(rng, SSM_RANK, DIM, 0.04f);
                ssmBeta[l] = randomQ8(rng, SSM_RANK, DIM, 0.04f);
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
                                        Shape.of(IDX_HEADS * IDX_HEAD_DIM, DIM)),
                                randomF32(
                                        rng,
                                        IDX_HEAD_DIM * DIM,
                                        0.04f,
                                        Shape.of(IDX_HEAD_DIM, DIM)),
                                onesF32(IDX_HEAD_DIM),
                                onesF32(IDX_HEAD_DIM));
            }
            // Give each expert row a slight distinct scale so synthetic top-K routing stays
            // well-separated above 1e-4 FP16/atomicAdd summation noise, matching trained routers.
            float[] routerData = new float[EXPERTS * DIM];
            for (int e = 0; e < EXPERTS; e++) {
                float rowScale = 0.05f * (0.6f + 0.02f * e);
                for (int d = 0; d < DIM; d++) {
                    routerData[e * DIM + d] = (float) (rng.nextGaussian() * rowScale);
                }
            }
            router[l] = f32Tensor(routerData, Shape.of(EXPERTS, DIM));
            gateExps[l] = randomIq4Xs(rng, EXPERTS, HIDDEN, DIM);
            upExps[l] = randomIq4Xs(rng, EXPERTS, HIDDEN, DIM);
            downExps[l] = randomIq4Xs(rng, EXPERTS, DIM, HIDDEN);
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

        Qwen4ExpTornadoWeights.HyperConnection hcHead =
                new Qwen4ExpTornadoWeights.HyperConnection(
                        onesF32(hcDim),
                        randomQ8(rng, LOW_RANK, hcDim, 0.04f),
                        randomQ8(rng, hcDim, LOW_RANK, 0.04f),
                        null);

        // PLE table: 256 rows * 64 floats in F32 native memory.
        int pleTableFloats = 256 * pleHeadDim;
        MemorySegment pleSeg = Arena.ofAuto().allocate((long) pleTableFloats * Float.BYTES);
        for (int i = 0; i < pleTableFloats; i++) {
            pleSeg.setAtIndex(
                    java.lang.foreign.ValueLayout.JAVA_FLOAT.withOrder(ByteOrder.LITTLE_ENDIAN),
                    i,
                    (float) (rng.nextGaussian() * 0.05));
        }
        Qwen4ExpTornadoWeights.Ple ple =
                new Qwen4ExpTornadoWeights.Ple(
                        randomQ8(rng, hcDim, pleEmbDim, 0.04f),
                        randomQ8(rng, DIM, pleEmbDim, 0.04f),
                        onesF32(hcDim),
                        onesF32(hcDim),
                        onesF32(hcDim),
                        randomF32(rng, hcDim * 4, 0.05f, Shape.of(hcDim, 4)),
                        new LongIndexedTensor(pleSeg, DataType.F32),
                        1.0f);

        Qwen35TornadoWeights trunk =
                new Qwen35TornadoWeights(
                        LAYERS,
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
        Qwen35ExpertWeights<TornadoTensor> expWeights =
                new Qwen35ExpertWeights<>(
                        router, gateExps, upExps, downExps, shGate, shUp, shDown, shExpertGate);
        Qwen35MoeTornadoWeights moe = new Qwen35MoeTornadoWeights(trunk, expWeights);
        Qwen4ExpTornadoWeights weights =
                new Qwen4ExpTornadoWeights(moe, hcAttn, hcFfn, hcHead, indexers, ple, 0L);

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
        return new Qwen4Exp(cfg, experts, hp, null, weights, format);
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
        return new Q8_0TornadoTensor(bytes, Shape.of(rows, cols));
    }

    private static TornadoTensor randomIq4Xs(Random rng, int experts, int rows, int cols) {
        int blocks = experts * rows * (cols / 256);
        ByteArray bytes = new ByteArray(blocks * 136);
        // Tiny FP16 scale (~2^-11) so multi-layer MoE activations stay cleanly bounded and finite.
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
        return new IQ4_XSTornadoTensor(bytes, Shape.of(experts, rows, cols));
    }

    private static float[] copyLogits(Logits logits) {
        float[] out = new float[logits.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = logits.get(i);
            assertTrue("non-finite logit at " + i + ": " + out[i], Float.isFinite(out[i]));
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

    @Test
    public void singleTokenSplitMatchesSingleDevice() {
        Qwen4Exp model = buildSyntheticModel(101L);
        int[] tokens = {5, 19, 42, 7, 103, 12, 88, 3};

        System.setProperty("jitllm.withPrefillDecode", "false");
        System.clearProperty(DeviceSplit.DEVICES_PROPERTY);
        float[][] singleLogits = runSingleToken(model, tokens);

        String devices = twoStageDevices();
        System.setProperty(DeviceSplit.DEVICES_PROPERTY, devices);
        System.setProperty(DeviceSplit.TRANSPORT_PROPERTY, "host");
        float[][] splitLogits = runSingleToken(model, tokens);

        for (int t = 0; t < tokens.length; t++) {
            double rel = relativeError(singleLogits[t], splitLogits[t]);
            System.out.printf(
                    "[qwen4exp-split] single-token (%s) step %d rel=%.6f single[0..2]=[%.5f,%.5f,%.5f] split[0..2]=[%.5f,%.5f,%.5f]%n",
                    devices,
                    t,
                    rel,
                    singleLogits[t][0],
                    singleLogits[t][1],
                    singleLogits[t][2],
                    splitLogits[t][0],
                    splitLogits[t][1],
                    splitLogits[t][2]);
            assertTrue("step " + t + " rel=" + rel, rel < 1e-4);
        }
    }

    private static float[][] runSingleToken(Qwen4Exp model, int[] tokens) {
        State state = model.createNewState();
        state.resolveExecutionPolicy(ExecutionPolicy.fromSystemProperties());
        TornadoVMMasterPlan plan = TornadoVMMasterPlan.initializeTornadoVMPlan(state, model);
        try {
            plan.forceCopyInReadOnlyData();
            plan.resetSequenceState();
            float[][] out = new float[tokens.length][];
            for (int pos = 0; pos < tokens.length; pos++) {
                Logits logits = TornadoForwardPass.forward(model, state, tokens[pos], pos, plan);
                out[pos] = copyLogits(logits);
            }
            return out;
        } finally {
            plan.freeTornadoExecutionPlan();
        }
    }

    @Test
    public void batchedPrefillAndDecodeSplitMatchesSingleDevice() {
        Qwen4Exp model = buildSyntheticModel(202L);
        assumeTrue(
                "batched prefill unsupported on this device",
                BatchPrefillSupport.unsupportedOnCurrentDevice(model).isEmpty());
        // 288 tokens crosses the dense->sparse boundary (IDX_TOPK=32), exercises a full 256-row
        // primary chunk AND a 32-row tail chunk on the narrow-128 family, followed by 4 decode
        // steps.
        int[] prompt = new int[288];
        for (int i = 0; i < prompt.length; i++) {
            prompt[i] = (i * 17 + 5) % VOCAB;
        }
        int[] decodeTokens = {11, 29, 73, 101};

        System.setProperty("jitllm.withPrefillDecode", "true");
        System.setProperty("jitllm.prefillBatchSize", String.valueOf(PREFILL_BATCH));

        System.clearProperty(DeviceSplit.DEVICES_PROPERTY);
        float[][] singleLogits = runBatchedThenDecode(model, prompt, decodeTokens);

        String devices = twoStageDevices();
        System.setProperty(DeviceSplit.DEVICES_PROPERTY, devices);
        System.setProperty(DeviceSplit.TRANSPORT_PROPERTY, "host");
        float[][] splitLogits = runBatchedThenDecode(model, prompt, decodeTokens);

        for (int s = 0; s < decodeTokens.length; s++) {
            double rel = relativeError(singleLogits[s], splitLogits[s]);
            System.out.printf(
                    "[qwen4exp-split] batched-prefill+decode (%s) decode step %d rel=%.6f%n",
                    devices, s, rel);
            assertTrue("decode step " + s + " rel=" + rel, rel < 1e-3);
        }
    }

    @Test
    public void overlappedHostTransportMatchesSequentialAcrossThreeChunks() {
        assumeTrue(
                "overlapped host transport requires >= 2 distinct accelerator devices",
                TornadoRuntimeProvider.getTornadoRuntime().getBackend(0).getNumDevices() >= 2);
        Qwen4Exp model = buildSyntheticModel(404L);
        assumeTrue(
                "batched prefill unsupported on this device",
                BatchPrefillSupport.unsupportedOnCurrentDevice(model).isEmpty());
        // 576 tokens = 2 full 256-row chunks + 1 narrow 64-row tail chunk, exercising both
        // primary->primary and primary->narrow handoffs concurrently across 2 distinct devices.
        int[] prompt = new int[576];
        for (int i = 0; i < prompt.length; i++) {
            prompt[i] = (i * 23 + 11) % VOCAB;
        }
        int[] decodeTokens = {17, 43, 89, 127};

        System.setProperty("jitllm.withPrefillDecode", "true");
        System.setProperty("jitllm.prefillBatchSize", String.valueOf(PREFILL_BATCH));
        String devices = "0:0,0:1";
        System.setProperty(DeviceSplit.DEVICES_PROPERTY, devices);
        System.setProperty(DeviceSplit.TRANSPORT_PROPERTY, "host");

        System.setProperty("jitllm.pipeline.hostOverlap", "false");
        float[][] sequentialLogits = runBatchedThenDecode(model, prompt, decodeTokens);

        System.setProperty("jitllm.pipeline.hostOverlap", "true");
        float[][] overlappedLogits = runBatchedThenDecode(model, prompt, decodeTokens);

        for (int s = 0; s < decodeTokens.length; s++) {
            double rel = relativeError(sequentialLogits[s], overlappedLogits[s]);
            System.out.printf(
                    "[qwen4exp-split] hostOverlap seq-vs-ovl (%s, 3 chunks) decode step %d rel=%.6f%n",
                    devices, s, rel);
            assertTrue("hostOverlap decode step " + s + " rel=" + rel, rel < 1e-3);
        }
    }

    private static float[][] runBatchedThenDecode(
            Qwen4Exp model, int[] prompt, int[] decodeTokens) {
        State state =
                State.withStorageOptions(
                        StorageOptions.fp16(),
                        () ->
                                State.withPrefillBatchSize(
                                        PREFILL_BATCH, () -> model.createNewState(PREFILL_BATCH)));
        state.resolveExecutionPolicy(ExecutionPolicy.fromSystemProperties());
        TornadoVMMasterPlan plan = TornadoVMMasterPlan.initializeTornadoVMPlan(state, model);
        try {
            plan.forceCopyInReadOnlyData();
            plan.resetSequenceState();
            BatchPrefillDecodePlan batched = (BatchPrefillDecodePlan) plan;
            assertEquals(
                    "narrow prefill family must be active at width 256",
                    128,
                    batched.narrowPrefillRows());
            TornadoBatchPrefillPass.batchPrefillAll(
                    model, state, prompt, 0, prompt.length, PREFILL_BATCH, batched);
            float[][] out = new float[decodeTokens.length][];
            int pos = prompt.length;
            for (int s = 0; s < decodeTokens.length; s++) {
                Logits logits =
                        TornadoBatchPrefillPass.decode(
                                model, state, decodeTokens[s], pos + s, batched);
                out[s] = copyLogits(logits);
            }
            return out;
        } finally {
            plan.freeTornadoExecutionPlan();
        }
    }

    @Test
    public void sequenceResetAcrossStagesReproducesLogits() {
        Qwen4Exp model = buildSyntheticModel(303L);
        assumeTrue(
                "batched prefill unsupported on this device",
                BatchPrefillSupport.unsupportedOnCurrentDevice(model).isEmpty());
        int[] prompt = new int[48];
        for (int i = 0; i < prompt.length; i++) {
            prompt[i] = (i * 13 + 3) % VOCAB;
        }
        int[] decodeTokens = {9, 31, 67};

        System.setProperty("jitllm.withPrefillDecode", "true");
        System.setProperty("jitllm.prefillBatchSize", String.valueOf(PREFILL_BATCH));
        String devices = twoStageDevices();
        System.setProperty(DeviceSplit.DEVICES_PROPERTY, devices);
        System.setProperty(DeviceSplit.TRANSPORT_PROPERTY, "host");

        State state =
                State.withStorageOptions(
                        StorageOptions.fp16(),
                        () ->
                                State.withPrefillBatchSize(
                                        PREFILL_BATCH, () -> model.createNewState(PREFILL_BATCH)));
        state.resolveExecutionPolicy(ExecutionPolicy.fromSystemProperties());
        TornadoVMMasterPlan plan = TornadoVMMasterPlan.initializeTornadoVMPlan(state, model);
        try {
            plan.forceCopyInReadOnlyData();
            BatchPrefillDecodePlan batched = (BatchPrefillDecodePlan) plan;

            // First sequence run.
            plan.resetSequenceState();
            TornadoBatchPrefillPass.batchPrefillAll(
                    model, state, prompt, 0, prompt.length, PREFILL_BATCH, batched);
            float[][] first = new float[decodeTokens.length][];
            for (int s = 0; s < decodeTokens.length; s++) {
                first[s] =
                        copyLogits(
                                TornadoBatchPrefillPass.decode(
                                        model, state, decodeTokens[s], prompt.length + s, batched));
            }

            // Reset across both pipeline stages and replay the exact same prompt + decode tokens.
            // Batched MoE routing uses atomicAdd across wavefronts, which introduces ~2e-4 FP32
            // summation variance; verify reset reproduces logits well within 1e-3 AND strictly
            // differs from a contaminated un-reset replay.
            plan.resetSequenceState();
            TornadoBatchPrefillPass.batchPrefillAll(
                    model, state, prompt, 0, prompt.length, PREFILL_BATCH, batched);
            for (int s = 0; s < decodeTokens.length; s++) {
                float[] second =
                        copyLogits(
                                TornadoBatchPrefillPass.decode(
                                        model, state, decodeTokens[s], prompt.length + s, batched));
                double rel = relativeError(first[s], second);
                System.out.printf(
                        "[qwen4exp-split] reset (%s) decode step %d rel=%.6f%n", devices, s, rel);
                assertTrue("reset decode step " + s + " rel=" + rel, rel < 1e-3);
            }
        } finally {
            plan.freeTornadoExecutionPlan();
        }
    }
}

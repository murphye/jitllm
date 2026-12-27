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
package org.beehive.jitllm.inference.speculative;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.SplittableRandom;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.layers.type.fp16.prefill.LlamaFP16LayersBatchPrefillMMA;
import org.beehive.jitllm.backend.tornado.memory.SpeculativeMemoryFootprint;
import org.beehive.jitllm.backend.tornado.memory.TornadoMemoryModel;
import org.beehive.jitllm.backend.tornado.speculative.FeatureTapSink;
import org.beehive.jitllm.backend.tornado.speculative.SpeculativeWorkspace;
import org.beehive.jitllm.backend.tornado.tensor.FP16TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.FP32TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.sampler.Sampler;
import org.beehive.jitllm.inference.sampler.ToppSampler;
import org.beehive.jitllm.inference.state.LlamaState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.tornado.LlamaTornadoWeights;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.llama.LlamaConfiguration;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.backend.Device;
import org.beehive.jitllm.runtime.backend.DeviceCapabilities;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.backend.DeviceId;
import org.beehive.jitllm.runtime.memory.KeyValueReservation;
import org.beehive.jitllm.runtime.memory.MemoryPlan;
import org.beehive.jitllm.runtime.memory.WeightFootprint;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.junit.Test;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Class A tests for the family-agnostic speculative decoding framework: lossless greedy and
 * stochastic rejection verification, {@link Sampler.TemperatureTopPSampler} / {@link ToppSampler}
 * parity, speculative KV write-end tracking, and {@link SpeculativeMemoryFootprint} accounting.
 */
public class SpeculativeFrameworkTest {

    @Test
    public void verifyGreedyAllMatchEmitsBonusToken() {
        int[] draft = {10, 20, 30};
        int[] target = {10, 20, 30, 40};
        var result = SpeculativeVerifier.verifyGreedy(draft, target);
        assertEquals(3, result.matchedDrafts());
        assertEquals(4, result.acceptedPositions());
        assertArrayEquals(new int[] {10, 20, 30, 40}, result.emittedTokens());
    }

    @Test
    public void verifyGreedyFirstMismatchStopsAndCorrects() {
        int[] draft = {10, 20, 30};
        int[] target = {10, 99, 30, 40};
        var result = SpeculativeVerifier.verifyGreedy(draft, target);
        assertEquals(1, result.matchedDrafts());
        assertEquals(2, result.acceptedPositions());
        assertArrayEquals(new int[] {10, 99}, result.emittedTokens());
    }

    @Test
    public void verifyGreedyImmediateMismatchEmitsSingleTargetToken() {
        int[] draft = {10, 20};
        int[] target = {77, 20, 30};
        var result = SpeculativeVerifier.verifyGreedy(draft, target);
        assertEquals(0, result.matchedDrafts());
        assertEquals(1, result.acceptedPositions());
        assertArrayEquals(new int[] {77}, result.emittedTokens());
    }

    @Test(expected = IllegalArgumentException.class)
    public void verifyGreedyRejectsShortTargetArgmax() {
        SpeculativeVerifier.verifyGreedy(new int[] {1, 2}, new int[] {1, 2});
    }

    @Test
    public void verifyStochasticPreservesExactTargetDistributionWithTopP() {
        // 8-token vocabulary with non-trivial target logits and skewed sparse proposal q.
        float[] targetLogitsRow0 = {2.1f, 1.8f, 1.2f, 0.4f, -0.3f, -1.5f, -2.0f, -3.5f};
        float[] targetLogitsRow1 = {0.5f, 2.0f, 1.0f, 0.0f, -0.5f, -1.0f, -2.0f, -3.0f};
        float temperature = 0.8f;
        float topP = 0.85f;

        float[] exactP = new float[targetLogitsRow0.length];
        SpeculativeVerifier.computeTargetProbs(targetLogitsRow0, temperature, topP, exactP);

        // Sparse proposal over 4 candidates with intentionally mismatched probabilities.
        int[] candIds = {0, 1, 2, 5};
        float[] candProbs = {0.15f, 0.55f, 0.20f, 0.10f};

        int trials = 120_000;
        int[] counts = new int[exactP.length];
        SplittableRandom rng = new SplittableRandom(42L);
        float[][] logits = {targetLogitsRow0, targetLogitsRow1};

        for (int t = 0; t < trials; t++) {
            // Sample a draft token from q.
            float u = rng.nextFloat();
            int draftTok = candIds[candIds.length - 1];
            float cdf = 0.0f;
            for (int k = 0; k < candIds.length; k++) {
                cdf += candProbs[k];
                if (u < cdf) {
                    draftTok = candIds[k];
                    break;
                }
            }
            DraftProposal proposal =
                    new DraftProposal(
                            new int[] {draftTok}, new int[][] {candIds}, new float[][] {candProbs});
            var res =
                    SpeculativeVerifier.verifyStochastic(proposal, logits, temperature, topP, rng);
            counts[res.emittedTokens()[0]]++;
        }

        for (int v = 0; v < exactP.length; v++) {
            double empirical = counts[v] / (double) trials;
            assertEquals(
                    "Token " + v + " distribution mismatch under rejection sampling",
                    exactP[v],
                    empirical,
                    0.01);
        }
    }

    @Test
    public void verifyStochasticAllAcceptedEmitsBonusToken() {
        float[] p0 = {10.0f, -10.0f, -10.0f, -10.0f};
        float[] p1 = {-10.0f, 10.0f, -10.0f, -10.0f};
        float[] pBonus = {-10.0f, -10.0f, 10.0f, -10.0f};
        DraftProposal proposal =
                new DraftProposal(
                        new int[] {0, 1},
                        new int[][] {{0, 1}, {1, 2}},
                        new float[][] {{0.5f, 0.5f}, {0.5f, 0.5f}});
        var res =
                SpeculativeVerifier.verifyStochastic(
                        proposal,
                        new float[][] {p0, p1, pBonus},
                        1.0f,
                        0.0f,
                        new SplittableRandom(7L));
        assertEquals(2, res.matchedDrafts());
        assertEquals(3, res.acceptedPositions());
        assertArrayEquals(new int[] {0, 1, 2}, res.emittedTokens());
    }

    @Test
    public void samplerSelectExposesTemperatureTopPParameters() {
        Sampler greedy = Sampler.selectSampler(32, 0.0f, 0.9f, 123L);
        assertEquals(Sampler.TENSOR_ARGMAX, greedy);

        Sampler stochastic = Sampler.selectSampler(32, 0.7f, 0.9f, 123L);
        assertTrue(stochastic instanceof Sampler.TemperatureTopPSampler);
        var tp = (Sampler.TemperatureTopPSampler) stochastic;
        assertEquals(0.7f, tp.temperature(), 1e-6f);
        assertEquals(0.9f, tp.topP(), 1e-6f);
        assertEquals(123L, tp.seed());
    }

    @Test
    public void toppTruncateInPlacePreservesNucleusAndRenormalizes() {
        float[] probs = {0.50f, 0.25f, 0.10f, 0.08f, 0.05f, 0.02f};
        ToppSampler.truncateInPlace(probs, 0.70f);
        // Cumulative 0.50 + 0.25 = 0.75 > 0.70 -> keeps tokens 0 and 1, zeros 2..5.
        assertEquals(0.50f / 0.75f, probs[0], 1e-6f);
        assertEquals(0.25f / 0.75f, probs[1], 1e-6f);
        assertEquals(0.0f, probs[2], 1e-6f);
        assertEquals(0.0f, probs[3], 1e-6f);
        assertEquals(0.0f, probs[4], 1e-6f);
        assertEquals(0.0f, probs[5], 1e-6f);
    }

    @Test
    public void stateTracksSpeculativeKvWriteEndMonotonicallyAndResets() {
        LlamaConfiguration cfg =
                new LlamaConfiguration("FP16", 64, 128, 2, 2, 2, 128, 64, 1e-5f, 10000.0f);
        LlamaState state = new LlamaState(cfg, -1);
        assertEquals(0, state.maxKvWriteEnd());
        state.recordKvWriteEnd(18);
        assertEquals(18, state.maxKvWriteEnd());
        state.recordKvWriteEnd(12);
        assertEquals(18, state.maxKvWriteEnd());
        state.recordKvWriteEnd(35);
        assertEquals(35, state.maxKvWriteEnd());
        state.resetSequenceState();
        assertEquals(0, state.maxKvWriteEnd());
    }

    @Test
    public void memoryModelAccountsForGenericSpeculativeFootprint() {
        Configuration cfg =
                new LlamaConfiguration("F16", 512, 1024, 4, 4, 4, 1024, 2048, 1e-5f, 10000.0f);
        WeightFootprint weights = new WeightFootprint(16L << 20, 4, 8L << 20, 2);
        ExecutionPolicy policy =
                ExecutionPolicy.builder()
                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(128)
                        .build();
        Device device =
                new Device() {
                    @Override
                    public DeviceId id() {
                        return DeviceId.of(BackendId.HIP, "0");
                    }

                    @Override
                    public DeviceCapabilities capabilities() {
                        return DeviceCapabilities.NONE;
                    }

                    @Override
                    public String displayName() {
                        return "Simulated HIP";
                    }
                };
        KeyValueReservation kv = new KeyValueReservation(2, false, 16, true);

        MemoryPlan baseline =
                TornadoMemoryModel.predict(
                        weights, cfg, policy, device, 32L << 30, kv, Optional.empty(), 0L, false);
        SpeculativeMemoryFootprint spec =
                new SpeculativeMemoryFootprint("TestDrafter", 200L << 20, 50L << 20);
        MemoryPlan withSpec =
                TornadoMemoryModel.predict(
                        weights,
                        cfg,
                        policy,
                        device,
                        32L << 30,
                        kv,
                        Optional.empty(),
                        0L,
                        false,
                        spec);

        // Two private sessions -> 2 plan copies.
        assertEquals(baseline.logicalBytes() + 2L * (250L << 20), withSpec.logicalBytes());
        assertEquals(MemoryPlan.Confidence.CONSERVATIVE, withSpec.confidence());
        assertTrue(withSpec.assumptions().contains("; testdrafter"));
        assertTrue(
                withSpec.components().stream()
                        .anyMatch(c -> c.name().equals("TestDrafter drafter weights (device)")));
        assertTrue(
                withSpec.components().stream()
                        .anyMatch(c -> c.name().equals("TestDrafter drafter KV & workspace")));
    }

    @Test
    public void speculativeWorkspaceDefaultFeatureTapIsEmpty() {
        SpeculativeWorkspace ws = () -> {};
        assertFalse(ws.featureTap().isPresent());
    }

    @Test
    public void llamaBatchPrefillMmaWiresFeatureTapSinkAcrossLayers() {
        int dim = 256;
        int hidden = 512;
        int layers = 4;
        int batchSize = 128;
        LlamaConfiguration cfg =
                new LlamaConfiguration("FP16", dim, hidden, layers, 4, 4, 256, 256, 1e-5f, 10000f);
        ExecutionPolicy policy =
                ExecutionPolicy.builder()
                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(batchSize)
                        .nativeLibraries(false)
                        .build();
        LlamaState state =
                State.withPrefillBatchSize(batchSize, () -> new LlamaState(cfg, batchSize));
        state.resolveExecutionPolicy(policy);

        List<String> emitted = new ArrayList<>();
        List<String> registeredGrids = new ArrayList<>();
        FeatureTapSink tap =
                new FeatureTapSink() {
                    @Override
                    public boolean tapsLayer(int layer) {
                        return layer == 1 || layer == 3;
                    }

                    @Override
                    public int previousTappedLayer(int layer) {
                        return layer == 3 ? 1 : -1;
                    }

                    @Override
                    public void emitPrefillTap(
                            TaskGraph graph,
                            int layer,
                            String previousTapGraphId,
                            KernelContext context,
                            FloatArray xBatch,
                            IntArray batchInfo,
                            int d) {
                        assertSame(state.workspace.wrapXBatch, xBatch);
                        assertSame(state.workspace.batchStartPosHolder, batchInfo);
                        emitted.add(
                                graph.getTaskGraphName()
                                        + ":L"
                                        + layer
                                        + "<-"
                                        + previousTapGraphId
                                        + ":dim="
                                        + d);
                    }

                    @Override
                    public void registerPrefillTapGrid(
                            GridScheduler scheduler, String graphName, int layer, int b, int d) {
                        registeredGrids.add(graphName + ":L" + layer + ":B=" + b + ":dim=" + d);
                    }
                };
        state.workspace.speculative =
                new SpeculativeWorkspace() {
                    @Override
                    public void resetSequenceState() {}

                    @Override
                    public Optional<FeatureTapSink> featureTap() {
                        return Optional.of(tap);
                    }
                };

        TornadoTensor[] norm = new TornadoTensor[layers];
        TornadoTensor[] wq = new TornadoTensor[layers];
        TornadoTensor[] wk = new TornadoTensor[layers];
        TornadoTensor[] wv = new TornadoTensor[layers];
        TornadoTensor[] wo = new TornadoTensor[layers];
        TornadoTensor[] w1 = new TornadoTensor[layers];
        TornadoTensor[] w2 = new TornadoTensor[layers];
        TornadoTensor[] w3 = new TornadoTensor[layers];
        TornadoTensor f32Dim = new FP32TornadoTensor(new FloatArray(dim), Shape.of(dim));
        TornadoTensor f16Sq =
                new FP16TornadoTensor(new HalfFloatArray(dim * dim), Shape.of(dim, dim));
        TornadoTensor f16Up =
                new FP16TornadoTensor(new HalfFloatArray(hidden * dim), Shape.of(dim, hidden));
        TornadoTensor f16Down =
                new FP16TornadoTensor(new HalfFloatArray(dim * hidden), Shape.of(hidden, dim));
        for (int l = 0; l < layers; l++) {
            norm[l] = f32Dim;
            wq[l] = f16Sq;
            wk[l] = f16Sq;
            wv[l] = f16Sq;
            wo[l] = f16Sq;
            w1[l] = f16Up;
            w2[l] = f16Down;
            w3[l] = f16Up;
        }
        TornadoTensor rope = new FP32TornadoTensor(new FloatArray(256 * 32), Shape.of(256 * 32));
        LlamaTornadoWeights weights =
                new LlamaTornadoWeights(
                        f16Sq,
                        norm,
                        wq,
                        wk,
                        wv,
                        wo,
                        norm,
                        w1,
                        w2,
                        w3,
                        f32Dim,
                        rope,
                        rope,
                        f16Sq,
                        DataType.F16);

        Device tensorCoreGpu =
                new Device() {
                    @Override
                    public DeviceId id() {
                        return DeviceId.of(BackendId.CUDA, "0");
                    }

                    @Override
                    public DeviceCapabilities capabilities() {
                        return DeviceCapabilities.of(DeviceCapability.TENSOR_CORE_MMA);
                    }

                    @Override
                    public String displayName() {
                        return "Simulated Tensor-Core GPU";
                    }
                };

        LlamaFP16LayersBatchPrefillMMA mma =
                TornadoDevices.building(
                        tensorCoreGpu,
                        () -> new LlamaFP16LayersBatchPrefillMMA(state, weights, cfg, batchSize));
        assertEquals(layers, mma.getLayerImmutableTaskGraphs().size());
        mma.updateGridScheduler(new GridScheduler());

        assertEquals(
                List.of(
                        "batchPrefillLayer_1:L1<-null:dim=256",
                        "batchPrefillLayer_3:L3<-batchPrefillLayer_1:dim=256"),
                emitted);
        assertEquals(
                List.of(
                        "batchPrefillLayer_1:L1:B=128:dim=256",
                        "batchPrefillLayer_3:L3:B=128:dim=256"),
                registeredGrids);
    }
}

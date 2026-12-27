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
package org.beehive.jitllm.inference.speculative.mtp;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Random;
import java.util.Set;
import java.util.SplittableRandom;
import org.beehive.jitllm.backend.cpu.Qwen4ExpForward;
import org.beehive.jitllm.backend.tornado.memory.SpeculativeMemoryFootprint;
import org.beehive.jitllm.backend.tornado.mtp.Qwen4ExpMtpExtension;
import org.beehive.jitllm.backend.tornado.mtp.Qwen4ExpMtpRunner;
import org.beehive.jitllm.backend.tornado.mtp.Qwen4ExpMtpWorkspace;
import org.beehive.jitllm.backend.tornado.plan.Qwen4ExpPlanProvider;
import org.beehive.jitllm.backend.tornado.speculative.RecurrentStateCheckpoints;
import org.beehive.jitllm.backend.tornado.tensor.FP16TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.FP32TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q4_0TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q8_0TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.format.GGMLType;
import org.beehive.jitllm.format.GGUF;
import org.beehive.jitllm.inference.sampler.Sampler;
import org.beehive.jitllm.inference.state.Qwen4ExpState;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.inference.weights.standard.Qwen35MoeStandardWeights;
import org.beehive.jitllm.inference.weights.standard.Qwen35StandardWeights;
import org.beehive.jitllm.inference.weights.standard.Qwen4ExpStandardWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen35MoeTornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen35TornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.format.ChatFormat;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.model.qwen4exp.Qwen4Exp;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.beehive.jitllm.tensor.standard.FP32FloatTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/**
 * Class A unit tests for {@code qwen4exp} native Multi-Token Prediction (MTP / NextN) speculative
 * decoding: option parsing and clamping, telemetry statistics, CPU {@code forwardNextn} math and
 * trunk-state isolation, plan-provider split/prepacking guards, workspace/checkpoint memory sizing,
 * and lossless sampler contract.
 */
public class Qwen4ExpMtpTest {

    private final Map<String, String> saved = new HashMap<>();

    @Before
    public void saveProperties() {
        for (String key :
                new String[] {
                    MtpOptions.ENABLED_PROPERTY,
                    MtpOptions.DRAFT_TOKENS_PROPERTY,
                    MtpOptions.STATS_PROPERTY,
                    "jitllm.qwen4exp.stageExperts"
                }) {
            saved.put(key, System.getProperty(key));
            System.clearProperty(key);
        }
    }

    @After
    public void restoreProperties() {
        saved.forEach(
                (k, v) -> {
                    if (v == null) {
                        System.clearProperty(k);
                    } else {
                        System.setProperty(k, v);
                    }
                });
    }

    @Test
    public void mtpOptionsDefaultsAndClamping() {
        assertFalse(MtpOptions.enabled());
        assertFalse(MtpOptions.statsEnabled());
        assertEquals(MtpOptions.DEFAULT_DRAFT_TOKENS, MtpOptions.draftTokens());
        assertEquals(MtpOptions.DEFAULT_DRAFT_TOKENS + 1, MtpOptions.verifyBatchSize());

        System.setProperty(MtpOptions.ENABLED_PROPERTY, "true");
        System.setProperty(MtpOptions.STATS_PROPERTY, "true");
        assertTrue(MtpOptions.enabled());
        assertTrue(MtpOptions.statsEnabled());

        System.setProperty(MtpOptions.DRAFT_TOKENS_PROPERTY, "0");
        assertEquals(MtpOptions.MIN_DRAFT_TOKENS, MtpOptions.draftTokens());

        System.setProperty(MtpOptions.DRAFT_TOKENS_PROPERTY, "-5");
        assertEquals(MtpOptions.MIN_DRAFT_TOKENS, MtpOptions.draftTokens());

        System.setProperty(MtpOptions.DRAFT_TOKENS_PROPERTY, "99");
        assertEquals(MtpOptions.MAX_DRAFT_TOKENS, MtpOptions.draftTokens());
        assertEquals(MtpOptions.MAX_VERIFY_ROWS, MtpOptions.verifyBatchSize());

        System.setProperty(MtpOptions.DRAFT_TOKENS_PROPERTY, "not-a-number");
        assertEquals(MtpOptions.DEFAULT_DRAFT_TOKENS, MtpOptions.draftTokens());

        System.setProperty(MtpOptions.DRAFT_TOKENS_PROPERTY, " 1 ");
        assertEquals(1, MtpOptions.draftTokens());
        assertEquals(2, MtpOptions.verifyBatchSize());
    }

    @Test
    public void mtpStatsRecordsAcceptanceAndLatency() {
        MtpStats stats = new MtpStats();
        assertEquals(0, stats.rounds());
        assertEquals(0.0, stats.acceptanceRate(), 1e-12);
        assertEquals(0.0, stats.meanTokensPerRound(), 1e-12);

        stats.recordRound(2, 2, 3, false, 3_000_000L, 20_000_000L, 500_000L);
        stats.recordRound(2, 1, 2, true, 3_200_000L, 21_000_000L, 700_000L);
        stats.recordRound(2, 0, 1, true, 2_800_000L, 19_000_000L, 400_000L);

        assertEquals(3, stats.rounds());
        assertEquals(6, stats.draftedTokens());
        assertEquals(3, stats.acceptedDraftTokens());
        assertEquals(6, stats.emittedTokens());
        assertEquals(2, stats.rollbacks());
        assertEquals(0.5, stats.acceptanceRate(), 1e-12);
        assertEquals(2.0, stats.meanTokensPerRound(), 1e-12);
        assertEquals(9_000_000L, stats.draftNanos());
        assertEquals(60_000_000L, stats.verifyNanos());
        assertEquals(1_600_000L, stats.postVerifyNanos());

        String summary = stats.summary();
        assertTrue(summary.contains("rounds=3"));
        assertTrue(summary.contains("emitted=6"));
        assertTrue(summary.contains("accepted=3/6 (50.0%)"));
        assertTrue(summary.contains("rollbacks=2"));
        assertTrue(summary.contains("rollback+catchup=1.6ms"));
    }

    @Test
    public void planProviderGuardsForMtp() {
        Qwen4ExpPlanProvider provider = new Qwen4ExpPlanProvider();
        ExecutionPolicy policy = ExecutionPolicy.fromSystemProperties();
        System.setProperty("jitllm.qwen4exp.stageExperts", "false");

        System.setProperty(MtpOptions.ENABLED_PROPERTY, "false");
        assertTrue(provider.splitUnsupported(DataType.Q8_0, policy, 2).isEmpty());
        assertEquals(Set.of(DataType.Q8_0, DataType.Q4_0), provider.prepackableTypes(policy));

        System.setProperty(MtpOptions.ENABLED_PROPERTY, "true");
        assertTrue(provider.splitUnsupported(DataType.Q8_0, policy, 1).isEmpty());
        assertTrue(provider.splitUnsupported(DataType.Q8_0, policy, 2).isPresent());
        assertTrue(
                provider.splitUnsupported(DataType.Q8_0, policy, 2).get().contains("jitllm.mtp"));
        assertEquals(Set.of(), provider.prepackableTypes(policy));
    }

    @Test
    public void workspaceAndCheckpointByteAccounting() {
        assertEquals(3L * 1024L * Float.BYTES, RecurrentStateCheckpoints.bytesFor(3, 1024L));
        assertThrows(
                IllegalArgumentException.class, () -> new RecurrentStateCheckpoints(0, List.of()));
        RecurrentStateCheckpoints empty = new RecurrentStateCheckpoints(2, List.of());
        empty.setRollbackSlot(0);
        empty.setRollbackSlot(1);
        assertThrows(IllegalArgumentException.class, () -> empty.setRollbackSlot(-1));
        assertThrows(IllegalArgumentException.class, () -> empty.setRollbackSlot(2));

        // Realistic Qwen4-35B-A3B geometry at ctx=2048
        Qwen35Configuration cfg =
                new Qwen35Configuration(
                        "Q8_0",
                        2048,
                        512,
                        40,
                        1,
                        16,
                        2,
                        256,
                        256,
                        4,
                        4,
                        128,
                        16,
                        32,
                        4096,
                        64,
                        248320,
                        2048,
                        2048,
                        1e-6f,
                        10_000_000f);
        Qwen35Experts experts = new Qwen35Experts(256, 8, 512, 512);
        int[] ratios = new int[40];
        for (int l = 0; l < 40; l++) {
            ratios[l] = cfg.isRecurrentLayer(l) ? 0 : 4;
        }
        Qwen4ExpHyperparameters hp =
                new Qwen4ExpHyperparameters(
                        4,
                        256,
                        4,
                        64,
                        2048,
                        ratios,
                        1,
                        3,
                        2,
                        4,
                        0,
                        64,
                        new long[] {1, 2, 3},
                        new long[] {0, 1, 2, 3},
                        new long[] {10, 10, 10, 10});

        long b1 = Qwen4ExpMtpWorkspace.deviceWorkspaceBytes(cfg, experts, hp, 1);
        long b2 = Qwen4ExpMtpWorkspace.deviceWorkspaceBytes(cfg, experts, hp, 2);
        long b3 = Qwen4ExpMtpWorkspace.deviceWorkspaceBytes(cfg, experts, hp, 3);
        assertTrue("workspace bytes should be positive", b1 > 50L * 1024 * 1024);
        assertTrue("workspace bytes must scale monotonically: b1=" + b1 + " b2=" + b2, b2 > b1);
        assertTrue("workspace bytes must scale monotonically: b2=" + b2 + " b3=" + b3, b3 > b2);
        assertTrue("workspace bytes at K=3 should remain < 1 GiB", b3 < 1024L * 1024 * 1024);

        // With ctx > indexerTopK and NextN indexer present, workspace bytes must increase.
        Qwen35Configuration longCfg =
                new Qwen35Configuration(
                        "Q8_0",
                        2048,
                        512,
                        40,
                        1,
                        16,
                        2,
                        256,
                        256,
                        4,
                        4,
                        128,
                        16,
                        32,
                        4096,
                        64,
                        248320,
                        8192,
                        8192,
                        1e-6f,
                        10_000_000f);
        long withoutIdx = Qwen4ExpMtpWorkspace.deviceWorkspaceBytes(longCfg, experts, hp, 1, false);
        long withIdx = Qwen4ExpMtpWorkspace.deviceWorkspaceBytes(longCfg, experts, hp, 1, true);
        assertTrue("NextN sparse indexer bytes must be accounted", withIdx > withoutIdx);
    }

    @Test
    public void sampleCategoricalDoublePrecisionCoversTailOfLargeUniformVocab() {
        int vocab = 248_320;
        float[] probs = new float[vocab];
        float p = 1.0f / vocab;
        java.util.Arrays.fill(probs, p);

        SplittableRandom rng = new SplittableRandom(12345L);
        int tailHits = 0;
        int draws = 4000;
        for (int i = 0; i < draws; i++) {
            int tok = Qwen4ExpMtpRunner.sampleCategorical(probs, rng);
            assertTrue(tok >= 0 && tok < vocab);
            if (tok >= 247_594) {
                tailHits++;
            }
        }
        // Expected tail hits: 4000 * (726 / 248320) ≈ 11.7; float CDF gets 0 forever.
        assertTrue(
                "expected double-precision CDF to sample tail tokens, got " + tailHits,
                tailHits > 0);
    }

    @Test
    public void extensionGuardsHcCountTypesAndTensorDimensions() {
        System.setProperty(MtpOptions.ENABLED_PROPERTY, "true");
        Qwen4Exp valid = buildMinimalTornadoModel(4, false, false, false, false);
        assertEquals(
                "valid model must pass weight & shape validation",
                Optional.empty(),
                Qwen4ExpMtpExtension.unsupportedWeightsReason(
                        (Qwen4ExpTornadoWeights) valid.weights(),
                        (Qwen35Configuration) valid.configuration(),
                        valid.experts(),
                        valid.hyperparameters()));

        Qwen4Exp tooManyHc = buildMinimalTornadoModel(6, false, false, false, false);
        Qwen4ExpState stateHc = (Qwen4ExpState) tooManyHc.createNewState();
        assertTrue(
                "hcCount > 4 must disable MTP",
                Qwen4ExpMtpExtension.tryPrepare(stateHc, tooManyHc, 8, new TornadoWorkspace())
                        .isEmpty());

        Qwen4Exp mismatchedNextn = buildMinimalTornadoModel(4, true, false, false, false);
        Optional<String> reason =
                Qwen4ExpMtpExtension.unsupportedWeightsReason(
                        (Qwen4ExpTornadoWeights) mismatchedNextn.weights(),
                        (Qwen35Configuration) mismatchedNextn.configuration(),
                        mismatchedNextn.experts(),
                        mismatchedNextn.hyperparameters());
        assertTrue("mismatched NextN gate/up must be rejected", reason.isPresent());
        assertTrue(reason.get().contains("must share one representation"));
        Qwen4ExpState stateMis = (Qwen4ExpState) mismatchedNextn.createNewState();
        assertTrue(
                "mismatched NextN gate/up must disable MTP",
                Qwen4ExpMtpExtension.tryPrepare(
                                stateMis, mismatchedNextn, 8, new TornadoWorkspace())
                        .isEmpty());

        Qwen4Exp fp16NormNextn = buildMinimalTornadoModel(4, false, true, false, false);
        Optional<String> f16Reason =
                Qwen4ExpMtpExtension.unsupportedWeightsReason(
                        (Qwen4ExpTornadoWeights) fp16NormNextn.weights(),
                        (Qwen35Configuration) fp16NormNextn.configuration(),
                        fp16NormNextn.experts(),
                        fp16NormNextn.hyperparameters());
        assertTrue("F16 nextn.enorm must be rejected", f16Reason.isPresent());
        assertTrue(f16Reason.get().contains("nextn.enorm must be F32"));
        Qwen4ExpState stateF16 = (Qwen4ExpState) fp16NormNextn.createNewState();
        assertTrue(
                "F16 nextn.enorm must disable MTP",
                Qwen4ExpMtpExtension.tryPrepare(stateF16, fp16NormNextn, 8, new TornadoWorkspace())
                        .isEmpty());

        Qwen4Exp singleStreamHnorm = buildMinimalTornadoModel(4, false, false, true, false);
        Optional<String> hnormReason =
                Qwen4ExpMtpExtension.unsupportedWeightsReason(
                        (Qwen4ExpTornadoWeights) singleStreamHnorm.weights(),
                        (Qwen35Configuration) singleStreamHnorm.configuration(),
                        singleStreamHnorm.experts(),
                        singleStreamHnorm.hyperparameters());
        assertTrue(
                "single-stream nextn.hnorm (dim != hcDim) must be rejected",
                hnormReason.isPresent());
        assertTrue(hnormReason.get().contains("nextn.hnorm"));
        Qwen4ExpState stateHnorm = (Qwen4ExpState) singleStreamHnorm.createNewState();
        assertTrue(
                "wrong nextn.hnorm dimension must disable MTP",
                Qwen4ExpMtpExtension.tryPrepare(
                                stateHnorm, singleStreamHnorm, 8, new TornadoWorkspace())
                        .isEmpty());

        Qwen4Exp badEhShape =
                buildMinimalTornadoModel(4, false, false, false, true, false, false, false);
        Optional<String> ehReason =
                Qwen4ExpMtpExtension.unsupportedWeightsReason(
                        (Qwen4ExpTornadoWeights) badEhShape.weights(),
                        (Qwen35Configuration) badEhShape.configuration(),
                        badEhShape.experts(),
                        badEhShape.hyperparameters());
        assertTrue("wrong nextn.eh_proj shape must be rejected", ehReason.isPresent());
        assertTrue(ehReason.get().contains("nextn.eh_proj"));

        // Transposed nextn.eh_proj [dim, 2*dim] has the same element count as [2*dim, dim] but
        // must be rejected because MTP kernels read rows of width 2*dim.
        Qwen4Exp transposedEh =
                buildMinimalTornadoModel(4, false, false, false, false, true, false, false);
        Optional<String> transposedReason =
                Qwen4ExpMtpExtension.unsupportedWeightsReason(
                        (Qwen4ExpTornadoWeights) transposedEh.weights(),
                        (Qwen35Configuration) transposedEh.configuration(),
                        transposedEh.experts(),
                        transposedEh.hyperparameters());
        assertTrue("transposed nextn.eh_proj must be rejected", transposedReason.isPresent());
        assertTrue(transposedReason.get().contains("nextn.eh_proj"));

        // F32 token_embd is unsupported by TornadoBatchPrefillPass.stage and must be rejected.
        Qwen4Exp f32Emb =
                buildMinimalTornadoModel(4, false, false, false, false, false, true, false);
        Optional<String> f32EmbReason =
                Qwen4ExpMtpExtension.unsupportedWeightsReason(
                        (Qwen4ExpTornadoWeights) f32Emb.weights(),
                        (Qwen35Configuration) f32Emb.configuration(),
                        f32Emb.experts(),
                        f32Emb.hyperparameters());
        assertTrue("F32 token_embd must be rejected", f32EmbReason.isPresent());
        assertTrue(f32EmbReason.get().contains("token_embd"));

        // Unequal recurrent headKeyDim != headValueDim must be rejected by runtime & tryPrepare.
        Qwen4Exp rectHead =
                buildMinimalTornadoModel(4, false, false, false, false, false, false, true);
        Optional<String> rectReason =
                Qwen4ExpMtpExtension.unsupportedWeightsReason(
                        (Qwen4ExpTornadoWeights) rectHead.weights(),
                        (Qwen35Configuration) rectHead.configuration(),
                        rectHead.experts(),
                        rectHead.hyperparameters());
        assertTrue("headKeyDim != headValueDim must be rejected", rectReason.isPresent());
        assertTrue(rectReason.get().contains("headKeyDim == headValueDim"));
        Qwen4ExpState stateRect = (Qwen4ExpState) rectHead.createNewState();
        assertTrue(
                "headKeyDim != headValueDim must disable MTP in tryPrepare",
                Qwen4ExpMtpExtension.tryPrepare(stateRect, rectHead, 8, new TornadoWorkspace())
                        .isEmpty());
    }

    @Test
    public void preflightMatchesRuntimeEligibilityAndDoesNotLeakDescriptors() throws IOException {
        System.setProperty(MtpOptions.ENABLED_PROPERTY, "true");
        System.setProperty(MtpOptions.DRAFT_TOKENS_PROPERTY, "2");
        System.setProperty("jitllm.qwen4exp.stageExperts", "false");

        Path dir = Files.createTempDirectory("qwen4exp-mtp-gguf");
        try {
            Path validGguf = dir.resolve("valid.gguf");
            Path q6kEhGguf = dir.resolve("q6k_eh.gguf");
            Path incompleteGguf = dir.resolve("incomplete_nextn.gguf");
            Path badHnormGguf = dir.resolve("bad_hnorm.gguf");
            Path transposedEhGguf = dir.resolve("transposed_eh.gguf");
            Path f32EmbGguf = dir.resolve("f32_emb.gguf");

            writeSyntheticQwen4ExpGguf(validGguf, GGMLType.Q4_0, true, false, false, GGMLType.Q8_0);
            writeSyntheticQwen4ExpGguf(q6kEhGguf, GGMLType.Q6_K, true, false, false, GGMLType.Q8_0);
            writeSyntheticQwen4ExpGguf(
                    incompleteGguf, GGMLType.Q4_0, false, false, false, GGMLType.Q8_0);
            writeSyntheticQwen4ExpGguf(
                    badHnormGguf, GGMLType.Q4_0, true, true, false, GGMLType.Q8_0);
            writeSyntheticQwen4ExpGguf(
                    transposedEhGguf, GGMLType.Q4_0, true, false, true, GGMLType.Q8_0);
            writeSyntheticQwen4ExpGguf(f32EmbGguf, GGMLType.Q4_0, true, false, false, GGMLType.F32);

            Qwen35Configuration cfg = syntheticGgufConfig();
            Qwen35Configuration rectCfg =
                    new Qwen35Configuration(
                            "Q8_0", 64, 128, 2, 1, 2, 1, 32, 32, 2, 4, 16, 2, 2, 64, 16, 16, 32, 32,
                            1e-6f, 10000f);
            ExecutionPolicy batched =
                    ExecutionPolicy.builder()
                            .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                            .prefillBatchSize(8)
                            .build();

            SpeculativeMemoryFootprint validFp =
                    Qwen4ExpMtpExtension.memoryFootprint(cfg, validGguf, batched);
            assertTrue(
                    "valid NextN GGUF must report weight bytes > 0",
                    validFp.deviceWeightBytes() > 0);
            assertTrue(
                    "valid NextN GGUF must report workspace bytes > 0",
                    validFp.deviceWorkspaceBytes() > 0);

            assertEquals(
                    "unsupported Q6_K eh_proj must report NONE in preflight",
                    SpeculativeMemoryFootprint.NONE,
                    Qwen4ExpMtpExtension.memoryFootprint(cfg, q6kEhGguf, batched));
            assertEquals(
                    "incomplete NextN block must report NONE in preflight",
                    SpeculativeMemoryFootprint.NONE,
                    Qwen4ExpMtpExtension.memoryFootprint(cfg, incompleteGguf, batched));
            assertEquals(
                    "single-stream nextn.hnorm must report NONE in preflight",
                    SpeculativeMemoryFootprint.NONE,
                    Qwen4ExpMtpExtension.memoryFootprint(cfg, badHnormGguf, batched));
            assertEquals(
                    "transposed nextn.eh_proj must report NONE in preflight",
                    SpeculativeMemoryFootprint.NONE,
                    Qwen4ExpMtpExtension.memoryFootprint(cfg, transposedEhGguf, batched));
            assertEquals(
                    "F32 token_embd must report NONE in preflight",
                    SpeculativeMemoryFootprint.NONE,
                    Qwen4ExpMtpExtension.memoryFootprint(cfg, f32EmbGguf, batched));
            assertEquals(
                    "unequal recurrent headKeyDim != headValueDim must report NONE in preflight",
                    SpeculativeMemoryFootprint.NONE,
                    Qwen4ExpMtpExtension.memoryFootprint(rectCfg, validGguf, batched));

            // Incomplete or malformed optional NextN blocks must not break ordinary CPU loading
            // and must load as null rather than exposing invalid shapes to forwardNextn.
            System.setProperty(MtpOptions.ENABLED_PROPERTY, "false");
            Model cpuModel = ModelLoader.loadModel(incompleteGguf, 32, false, false);
            assertTrue(cpuModel instanceof Qwen4Exp);
            Qwen4ExpStandardWeights cpuW = (Qwen4ExpStandardWeights) cpuModel.weights();
            assertNull("incomplete optional NextN must load as null on CPU", cpuW.nextn);

            Model badHnormCpu = ModelLoader.loadModel(badHnormGguf, 32, false, false);
            assertNull(
                    "malformed nextn.hnorm must load as null on CPU",
                    ((Qwen4ExpStandardWeights) badHnormCpu.weights()).nextn);

            Model transposedEhCpu = ModelLoader.loadModel(transposedEhGguf, 32, false, false);
            assertNull(
                    "transposed nextn.eh_proj must load as null on CPU",
                    ((Qwen4ExpStandardWeights) transposedEhCpu.weights()).nextn);

            // Explicit NextN attention.compress_ratios entry (dense=0 vs sparse=4 vs omitted).
            Path explicitDenseNextn = dir.resolve("nextn_explicit_dense.gguf");
            Path explicitSparseNextn = dir.resolve("nextn_explicit_sparse.gguf");
            writeSyntheticQwen4ExpGguf(
                    explicitDenseNextn,
                    GGMLType.Q4_0,
                    true,
                    false,
                    false,
                    GGMLType.Q8_0,
                    new int[] {0, 4, 0},
                    true);
            writeSyntheticQwen4ExpGguf(
                    explicitSparseNextn,
                    GGMLType.Q4_0,
                    true,
                    false,
                    false,
                    GGMLType.Q8_0,
                    new int[] {0, 0, 4},
                    true);

            Qwen4Exp denseNextnCpu =
                    (Qwen4Exp) ModelLoader.loadModel(explicitDenseNextn, 32, false, false);
            assertEquals(0, denseNextnCpu.hyperparameters().resolvedNextnCompressRatio(2));
            Qwen4ExpStandardWeights denseNextnW = (Qwen4ExpStandardWeights) denseNextnCpu.weights();
            assertNotNull(denseNextnW.nextn);
            assertNull(
                    "explicit compress_ratios[2]=0 keeps NextN dense", denseNextnW.nextn.indexer());
            assertEquals(0, denseNextnW.nextn.compressRatio());

            Qwen4Exp sparseNextnCpu =
                    (Qwen4Exp) ModelLoader.loadModel(explicitSparseNextn, 32, false, false);
            assertEquals(4, sparseNextnCpu.hyperparameters().resolvedNextnCompressRatio(2));
            Qwen4ExpStandardWeights sparseNextnW =
                    (Qwen4ExpStandardWeights) sparseNextnCpu.weights();
            assertNotNull(sparseNextnW.nextn);
            assertNotNull(
                    "explicit compress_ratios[2]=4 enables sparse NextN even on dense trunk",
                    sparseNextnW.nextn.indexer());
            assertEquals(4, sparseNextnW.nextn.compressRatio());

            // Preflight reflects explicit dense vs sparse NextN workspace & weight differences.
            System.setProperty(MtpOptions.ENABLED_PROPERTY, "true");
            SpeculativeMemoryFootprint denseNextnFp =
                    Qwen4ExpMtpExtension.memoryFootprint(cfg, explicitDenseNextn, batched);
            SpeculativeMemoryFootprint sparseNextnFp =
                    Qwen4ExpMtpExtension.memoryFootprint(cfg, explicitSparseNextn, batched);
            assertTrue(
                    "sparse NextN must reserve more weight bytes (indexer) than dense NextN",
                    sparseNextnFp.deviceWeightBytes() > denseNextnFp.deviceWeightBytes());
            assertTrue(
                    "sparse NextN must reserve more workspace bytes than dense NextN",
                    sparseNextnFp.deviceWorkspaceBytes() > denseNextnFp.deviceWorkspaceBytes());

            // Unsupported optional NextN compress_ratio (e.g. 3 not dividing top_k=16) must NOT
            // block baseline trunk loading; it must warn and run NextN dense across CPU +
            // preflight.
            Path badNextnRatioGguf = dir.resolve("bad_nextn_ratio.gguf");
            writeSyntheticQwen4ExpGguf(
                    badNextnRatioGguf,
                    GGMLType.Q4_0,
                    true,
                    false,
                    false,
                    GGMLType.Q8_0,
                    new int[] {0, 4, 3},
                    true);
            System.setProperty(MtpOptions.ENABLED_PROPERTY, "false");
            Qwen4Exp badRatioCpu =
                    (Qwen4Exp) ModelLoader.loadModel(badNextnRatioGguf, 32, false, false);
            assertEquals(0, badRatioCpu.hyperparameters().resolvedNextnCompressRatio(2));
            assertNull(
                    "unsupported optional NextN ratio must keep NextN dense rather than failing load",
                    ((Qwen4ExpStandardWeights) badRatioCpu.weights()).nextn.indexer());
            System.setProperty(MtpOptions.ENABLED_PROPERTY, "true");
            assertEquals(
                    "preflight for unsupported NextN ratio must match dense NextN footprint",
                    denseNextnFp,
                    Qwen4ExpMtpExtension.memoryFootprint(cfg, badNextnRatioGguf, batched));

            // Indexer narrower than ropeDimensionCount must fall back to dense NextN on BOTH CPU
            // and preflight (never risking out-of-bounds RoPE writes into the indexer key buffer).
            Qwen35Configuration wideRopeCfg =
                    new Qwen35Configuration(
                            "Q8_0", 64, 128, 2, 1, 2, 1, 32, 32, 2, 4, 32, 2, 2, 64, 64, 16, 32, 32,
                            1e-6f, 10000f);
            SpeculativeMemoryFootprint wideRopeFp =
                    Qwen4ExpMtpExtension.memoryFootprint(wideRopeCfg, explicitSparseNextn, batched);
            assertEquals(
                    "indexerHeadDim < ropeDimensionCount must fall back to dense NextN in preflight",
                    validFp,
                    wideRopeFp);

            // Malformed optional NextN indexer shape must fall back to dense NextN in preflight
            // (matching runtime dense fallback instead of dropping the whole MTP footprint).
            Path badNextnIdxGguf = dir.resolve("bad_nextn_indexer.gguf");
            writeSyntheticQwen4ExpGguf(
                    badNextnIdxGguf,
                    GGMLType.Q4_0,
                    true,
                    false,
                    false,
                    GGMLType.Q8_0,
                    new int[] {0, 4, 4},
                    true,
                    true);
            SpeculativeMemoryFootprint badIdxFp =
                    Qwen4ExpMtpExtension.memoryFootprint(cfg, badNextnIdxGguf, batched);
            assertEquals(
                    "malformed optional NextN indexer must fall back to dense NextN footprint",
                    denseNextnFp,
                    badIdxFp);

            // Repeated preflight probes must not leak open FileChannels.
            System.setProperty(MtpOptions.ENABLED_PROPERTY, "true");
            Path fdDir = Path.of("/proc/self/fd");
            if (Files.isDirectory(fdDir)) {
                long fdsBefore = countEntries(fdDir);
                for (int i = 0; i < 20; i++) {
                    Path p = (i & 1) == 0 ? validGguf : q6kEhGguf;
                    Qwen4ExpMtpExtension.memoryFootprint(cfg, p, batched);
                }
                long fdsAfter = countEntries(fdDir);
                assertTrue(
                        "preflight must not leak open file descriptors (before="
                                + fdsBefore
                                + ", after="
                                + fdsAfter
                                + ")",
                        fdsAfter <= fdsBefore + 2);
            }
        } finally {
            try (var s = Files.list(dir)) {
                for (Path p : s.toList()) {
                    Files.deleteIfExists(p);
                }
            }
            Files.deleteIfExists(dir);
        }
    }

    @Test
    public void readMetadataOnlyValidatesSplitGgufShardsWithoutLeakingDescriptors()
            throws IOException {
        Path dir = Files.createTempDirectory("gguf-split-ro");
        try {
            // 1. Valid 2-part split GGUF
            Path valid1 = dir.resolve("ok-00001-of-00002.gguf");
            Path valid2 = dir.resolve("ok-00002-of-00002.gguf");
            writeMinimalShard(valid1, 0, 2, 2, List.of("a.weight"));
            writeMinimalShard(valid2, 1, 2, 2, List.of("b.weight"));

            GGUF merged = GGUF.readMetadataOnly(valid1);
            assertEquals(2, merged.getTensorInfos().size());
            assertTrue(merged.getTensorInfos().containsKey("a.weight"));
            assertTrue(merged.getTensorInfos().containsKey("b.weight"));

            // 1b. Modifying or deleting a secondary shard must invalidate the metadata cache.
            writeMinimalShard(valid2, 1, 2, 2, List.of("c_updated.weight"));
            GGUF refreshed = GGUF.readMetadataOnly(valid1);
            assertTrue(
                    "cache must refresh when shard 2 changes",
                    refreshed.getTensorInfos().containsKey("c_updated.weight"));
            assertFalse(refreshed.getTensorInfos().containsKey("b.weight"));

            Files.delete(valid2);
            assertThrows(java.io.FileNotFoundException.class, () -> GGUF.readMetadataOnly(valid1));
            writeMinimalShard(valid2, 1, 2, 2, List.of("b.weight"));

            // 1c. Redirecting or removing a secondary shard symlink must invalidate the cache
            // even while the original symlink target remains intact on disk.
            Path targetA = dir.resolve("target_a.gguf");
            Path targetB = dir.resolve("target_b.gguf");
            writeMinimalShard(targetA, 1, 2, 2, List.of("sym_a.weight"));
            writeMinimalShard(targetB, 1, 2, 2, List.of("sym_b.weight"));
            Path sym1 = dir.resolve("sym-00001-of-00002.gguf");
            Path sym2 = dir.resolve("sym-00002-of-00002.gguf");
            writeMinimalShard(sym1, 0, 2, 2, List.of("head.weight"));
            Files.createSymbolicLink(sym2, targetA);
            GGUF symInitial = GGUF.readMetadataOnly(sym1);
            assertTrue(symInitial.getTensorInfos().containsKey("sym_a.weight"));

            Files.delete(sym2);
            Files.createSymbolicLink(sym2, targetB);
            GGUF symRedirected = GGUF.readMetadataOnly(sym1);
            assertTrue(
                    "redirected secondary shard symlink must invalidate cache",
                    symRedirected.getTensorInfos().containsKey("sym_b.weight"));
            assertFalse(symRedirected.getTensorInfos().containsKey("sym_a.weight"));

            Files.delete(sym2);
            assertThrows(java.io.FileNotFoundException.class, () -> GGUF.readMetadataOnly(sym1));

            // 2. Opening non-first shard must fail (matching loadGGUFMetadata)
            assertThrows(IllegalArgumentException.class, () -> GGUF.readMetadataOnly(valid2));

            // 3. Wrong split.no on shard 2 must fail
            Path badNo1 = dir.resolve("badno-00001-of-00002.gguf");
            Path badNo2 = dir.resolve("badno-00002-of-00002.gguf");
            writeMinimalShard(badNo1, 0, 2, 2, List.of("a.weight"));
            writeMinimalShard(badNo2, 0, 2, 2, List.of("b.weight"));
            assertThrows(IllegalArgumentException.class, () -> GGUF.readMetadataOnly(badNo1));

            // 4. Duplicate tensor across shards must fail
            Path dup1 = dir.resolve("dup-00001-of-00002.gguf");
            Path dup2 = dir.resolve("dup-00002-of-00002.gguf");
            writeMinimalShard(dup1, 0, 2, 2, List.of("a.weight"));
            writeMinimalShard(dup2, 1, 2, 2, List.of("a.weight"));
            assertThrows(IllegalArgumentException.class, () -> GGUF.readMetadataOnly(dup1));

            // 5. Declared split.tensors.count mismatch must fail
            Path cnt1 = dir.resolve("cnt-00001-of-00002.gguf");
            Path cnt2 = dir.resolve("cnt-00002-of-00002.gguf");
            writeMinimalShard(cnt1, 0, 2, 3, List.of("a.weight"));
            writeMinimalShard(cnt2, 1, 2, 3, List.of("b.weight"));
            assertThrows(IllegalArgumentException.class, () -> GGUF.readMetadataOnly(cnt1));
        } finally {
            try (var s = Files.list(dir)) {
                for (Path p : s.toList()) {
                    Files.deleteIfExists(p);
                }
            }
            Files.deleteIfExists(dir);
        }
    }

    @Test
    public void runnerSupportsSamplerContract() {
        assertTrue(
                Qwen4ExpMtpRunner.supportsSampler(
                        Sampler.TENSOR_ARGMAX, ExecutionPolicy.SamplingResidency.HOST));
        assertTrue(
                Qwen4ExpMtpRunner.supportsSampler(
                        Sampler.TENSOR_ARGMAX, ExecutionPolicy.SamplingResidency.DEVICE));

        Sampler stochastic = Sampler.selectSampler(256, 0.7f, 0.9f, 7L);
        assertTrue(
                Qwen4ExpMtpRunner.supportsSampler(
                        stochastic, ExecutionPolicy.SamplingResidency.HOST));
        assertFalse(
                Qwen4ExpMtpRunner.supportsSampler(
                        stochastic, ExecutionPolicy.SamplingResidency.DEVICE));

        Sampler custom = logits -> 0;
        assertFalse(
                Qwen4ExpMtpRunner.supportsSampler(custom, ExecutionPolicy.SamplingResidency.HOST));
        assertFalse(
                Qwen4ExpMtpRunner.supportsSampler(
                        custom, ExecutionPolicy.SamplingResidency.DEVICE));

        // Reusing a TemperatureTopPSampler across turns must preserve its RNG stream rather than
        // reseeding from scratch on every turn; a separate value-equal record instance must stay
        // isolated with its own independent RNG stream.
        Sampler.TemperatureTopPSampler s1 =
                (Sampler.TemperatureTopPSampler) Sampler.selectSampler(256, 0.7f, 0.9f, 42L);
        Sampler.TemperatureTopPSampler s2 =
                new Sampler.TemperatureTopPSampler(
                        s1.temperature(), s1.topP(), s1.seed(), s1.delegate());
        assertEquals("distinct records with identical components are value-equal", s1, s2);
        assertTrue("test requires two distinct object references", s1 != s2);
        SplittableRandom r1a = Qwen4ExpMtpRunner.rngFor(s1);
        long firstDraw = r1a.nextLong();
        SplittableRandom r1b = Qwen4ExpMtpRunner.rngFor(s1);
        assertTrue("reused sampler must return the same RNG stream", r1a == r1b);
        long secondDraw = r1b.nextLong();
        assertTrue("reused sampler stream must advance across turns", firstDraw != secondDraw);
        SplittableRandom r2 = Qwen4ExpMtpRunner.rngFor(s2);
        assertTrue("distinct value-equal sampler must have its own RNG stream", r1a != r2);
        assertEquals(
                "distinct value-equal sampler with the same seed starts from the same first draw",
                firstDraw,
                r2.nextLong());
    }

    @Test
    public void forwardNextnPreservesTrunkStateAndSupportsChaining() {
        int dim = 32;
        int hidden = 16;
        int shared = 16;
        int vocab = 24;
        int trunkLayers = 2; // layer 0 recurrent, layer 1 attention; blk.2 = NextN
        int totalBlocks = 3;
        int heads = 2;
        int kvHeads = 1;
        int headDim = 16;
        int ropeDim = 8;
        int ssmConv = 4;
        int ssmState = 16;
        int ssmGroups = 2;
        int ssmRank = 2;
        int ssmInner = 32;
        int hc = 4;
        int lowRank = 8;
        int ctx = 16;
        Random rng = new Random(77L);

        Qwen35Configuration cfg =
                new Qwen35Configuration(
                        "F32",
                        dim,
                        hidden,
                        trunkLayers,
                        1,
                        heads,
                        kvHeads,
                        headDim,
                        headDim,
                        2,
                        ssmConv,
                        ssmState,
                        ssmGroups,
                        ssmRank,
                        ssmInner,
                        ropeDim,
                        vocab,
                        ctx,
                        ctx,
                        1e-6f,
                        10000f);
        Qwen35Experts experts = new Qwen35Experts(4, 2, hidden, shared);
        int[] ratios = new int[trunkLayers];
        ratios[1] = 2;
        Qwen4ExpHyperparameters hp =
                new Qwen4ExpHyperparameters(
                        hc,
                        lowRank,
                        2,
                        16,
                        4,
                        ratios,
                        -1,
                        0,
                        0,
                        0,
                        0,
                        0,
                        new long[0],
                        new long[0],
                        new long[0]);

        FloatTensor[] empty = new FloatTensor[totalBlocks];
        FloatTensor[] wq = new FloatTensor[totalBlocks];
        FloatTensor[] wk = new FloatTensor[totalBlocks];
        FloatTensor[] wv = new FloatTensor[totalBlocks];
        FloatTensor[] wo = new FloatTensor[totalBlocks];
        FloatTensor[] attnQNorm = new FloatTensor[totalBlocks];
        FloatTensor[] attnKNorm = new FloatTensor[totalBlocks];
        FloatTensor[] ssmQkv = new FloatTensor[totalBlocks];
        FloatTensor[] ssmGate = new FloatTensor[totalBlocks];
        FloatTensor[] ssmConv1d = new FloatTensor[totalBlocks];
        FloatTensor[] ssmAlpha = new FloatTensor[totalBlocks];
        FloatTensor[] ssmBeta = new FloatTensor[totalBlocks];
        FloatTensor[] ssmDtBias = new FloatTensor[totalBlocks];
        FloatTensor[] ssmA = new FloatTensor[totalBlocks];
        FloatTensor[] ssmNorm = new FloatTensor[totalBlocks];
        FloatTensor[] ssmOut = new FloatTensor[totalBlocks];
        FloatTensor[] router = new FloatTensor[totalBlocks];
        FloatTensor[] gateExps = new FloatTensor[totalBlocks];
        FloatTensor[] upExps = new FloatTensor[totalBlocks];
        FloatTensor[] downExps = new FloatTensor[totalBlocks];
        FloatTensor[] shGate = new FloatTensor[totalBlocks];
        FloatTensor[] shUp = new FloatTensor[totalBlocks];
        FloatTensor[] shDown = new FloatTensor[totalBlocks];
        FloatTensor[] shExpertGate = new FloatTensor[totalBlocks];

        int qDim = heads * headDim;
        int kvDim = kvHeads * headDim;
        int hcDim = hc * dim;
        for (int b = 0; b < totalBlocks; b++) {
            if (b < trunkLayers && cfg.isRecurrentLayer(b)) {
                ssmQkv[b] = randF32(rng, cfg.deltaNetConvDim() * dim, 0.1f);
                ssmGate[b] = randF32(rng, cfg.deltaNetValueDim() * dim, 0.1f);
                ssmConv1d[b] = randF32(rng, cfg.deltaNetConvDim() * ssmConv, 0.1f);
                ssmAlpha[b] = randF32(rng, ssmRank * dim, 0.1f);
                ssmBeta[b] = randF32(rng, ssmRank * dim, 0.1f);
                ssmDtBias[b] = randF32(rng, ssmRank, 0.1f);
                ssmA[b] = constF32(ssmRank, -0.5f);
                ssmNorm[b] = constF32(cfg.headValueDim(), 1.0f);
                ssmOut[b] = randF32(rng, dim * cfg.deltaNetValueDim(), 0.1f);
            } else {
                wq[b] = randF32(rng, 2 * qDim * dim, 0.1f);
                wk[b] = randF32(rng, kvDim * dim, 0.1f);
                wv[b] = randF32(rng, kvDim * dim, 0.1f);
                wo[b] = randF32(rng, dim * qDim, 0.1f);
                attnQNorm[b] = constF32(headDim, 1.0f);
                attnKNorm[b] = constF32(headDim, 1.0f);
            }
            router[b] = randF32(rng, 4 * dim, 0.1f);
            gateExps[b] = randF32(rng, 4 * hidden * dim, 0.1f);
            upExps[b] = randF32(rng, 4 * hidden * dim, 0.1f);
            downExps[b] = randF32(rng, 4 * dim * hidden, 0.1f);
            shGate[b] = randF32(rng, shared * dim, 0.1f);
            shUp[b] = randF32(rng, shared * dim, 0.1f);
            shDown[b] = randF32(rng, dim * shared, 0.1f);
            shExpertGate[b] = randF32(rng, dim, 0.1f);
        }

        Qwen4ExpStandardWeights.HyperConnection[] hcAttn =
                new Qwen4ExpStandardWeights.HyperConnection[trunkLayers];
        Qwen4ExpStandardWeights.HyperConnection[] hcFfn =
                new Qwen4ExpStandardWeights.HyperConnection[trunkLayers];
        for (int l = 0; l < trunkLayers; l++) {
            hcAttn[l] = randHc(rng, dim, hc, lowRank, true);
            hcFfn[l] = randHc(rng, dim, hc, lowRank, true);
        }
        Qwen4ExpStandardWeights.Indexer nextnIdx =
                new Qwen4ExpStandardWeights.Indexer(
                        randF32(rng, 2 * 16 * dim, 0.1f),
                        randF32(rng, 16 * dim, 0.1f),
                        constF32(16, 1.0f),
                        constF32(16, 1.0f));
        Qwen4ExpStandardWeights.Nextn nextn =
                new Qwen4ExpStandardWeights.Nextn(
                        trunkLayers,
                        constF32(dim, 1.0f),
                        constF32(hcDim, 1.0f),
                        randF32(rng, dim * 2 * dim, 0.1f),
                        randHc(rng, dim, hc, lowRank, true),
                        randHc(rng, dim, hc, lowRank, true),
                        randHc(rng, dim, hc, lowRank, false),
                        nextnIdx,
                        2);

        float[] re = new float[ctx * (ropeDim / 2)];
        float[] im = new float[ctx * (ropeDim / 2)];
        for (int p = 0; p < ctx; p++) {
            for (int i = 0; i < ropeDim / 2; i++) {
                double ang = p * Math.pow(10000.0, -(2.0 * i) / ropeDim);
                re[p * (ropeDim / 2) + i] = (float) Math.cos(ang);
                im[p * (ropeDim / 2) + i] = (float) Math.sin(ang);
            }
        }
        Qwen35StandardWeights trunk =
                new Qwen35StandardWeights(
                        totalBlocks,
                        randF32(rng, vocab * dim, 0.2f),
                        empty,
                        empty,
                        empty,
                        empty,
                        empty,
                        constF32(dim, 1.0f),
                        randF32(rng, vocab * dim, 0.1f),
                        ofF32(re),
                        ofF32(im),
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
                        empty,
                        empty,
                        empty,
                        empty,
                        DataType.F32);
        Qwen35MoeStandardWeights moe =
                new Qwen35MoeStandardWeights(
                        trunk,
                        new Qwen35ExpertWeights<>(
                                router,
                                gateExps,
                                upExps,
                                downExps,
                                shGate,
                                shUp,
                                shDown,
                                shExpertGate));
        Qwen4ExpStandardWeights weights =
                new Qwen4ExpStandardWeights(
                        moe,
                        hcAttn,
                        hcFfn,
                        randHc(rng, dim, hc, lowRank, false),
                        new Qwen4ExpStandardWeights.Indexer[trunkLayers],
                        null,
                        nextn);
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
        Qwen4Exp model = new Qwen4Exp(cfg, experts, hp, null, weights, format);
        Qwen4ExpState state = (Qwen4ExpState) model.createNewState();

        // CPU NextN indexer arrays must stay unallocated until forwardNextn actually runs.
        assertNull(
                "NextN CPU indexer storage must be allocated lazily",
                state.indexerKeys[trunkLayers]);
        assertNull(
                "NextN CPU indexer block keys must be allocated lazily",
                state.indexerBlockKeys[trunkLayers]);

        // Run trunk for 6 tokens (crossing NextN sparse indexerTopK=4), snapshot trunk state, and
        // draft two chained steps via forwardNextn exercising NextN sparse selection.
        for (int p = 0; p < 6; p++) {
            Qwen4ExpForward.forward(model, state, 3 + p, p);
            if (p == 0) {
                assertNull(
                        "Ordinary trunk forward must not allocate NextN indexer storage",
                        state.indexerKeys[trunkLayers]);
            }
            if (p < 5) {
                Qwen4ExpForward.forwardNextn(model, state, state.hcResidual, 4 + p, p);
            }
        }
        assertNotNull(
                "forwardNextn should lazily allocate NextN indexer storage",
                state.indexerKeys[trunkLayers]);
        float[] hcSnap = toArray(state.hcResidual);
        float[] xSnap = toArray(state.x);
        float[] convSnap = toArray(state.convState[0]);
        float[] deltaSnap = toArray(state.deltaState[0]);

        // Draft step 0 from trunk hcResidual at pos=5 (> indexerTopK=4), then chain step 1 at
        // pos=6.
        FloatTensor logits0 = Qwen4ExpForward.forwardNextn(model, state, state.hcResidual, 5, 5);
        float[] l0 = toArray(logits0);
        float[] nextnHc0 = toArray(state.nextnHcResidual);

        FloatTensor logits1 =
                Qwen4ExpForward.forwardNextn(model, state, state.nextnHcResidual, 9, 6);
        float[] l1 = toArray(logits1);

        // Assert finite non-trivial logits and distinct chained steps.
        double norm0 = 0;
        double norm1 = 0;
        double diff01 = 0;
        for (int v = 0; v < vocab; v++) {
            assertTrue(Float.isFinite(l0[v]));
            assertTrue(Float.isFinite(l1[v]));
            norm0 += l0[v] * l0[v];
            norm1 += l1[v] * l1[v];
            diff01 += Math.abs(l0[v] - l1[v]);
        }
        assertTrue("step 0 logits should be non-zero", norm0 > 1e-6);
        assertTrue("step 1 logits should be non-zero", norm1 > 1e-6);
        assertTrue("chained step 1 logits should differ from step 0", diff01 > 1e-4);

        // Verify nextnHcResidual was populated and trunk state remained bit-for-bit untouched.
        double hcDiff = 0;
        for (int i = 0; i < hcDim; i++) {
            hcDiff += Math.abs(nextnHc0[i] - hcSnap[i]);
        }
        assertTrue("nextnHcResidual should differ from trunk hcResidual", hcDiff > 1e-4);
        assertArrayEquals(hcSnap, toArray(state.hcResidual), 0.0f);
        assertArrayEquals(xSnap, toArray(state.x), 0.0f);
        assertArrayEquals(convSnap, toArray(state.convState[0]), 0.0f);
        assertArrayEquals(deltaSnap, toArray(state.deltaState[0]), 0.0f);
    }

    private static Qwen4ExpStandardWeights.HyperConnection randHc(
            Random rng, int dim, int hc, int lowRank, boolean inject) {
        int hcDim = hc * dim;
        return new Qwen4ExpStandardWeights.HyperConnection(
                constF32(hcDim, 1.0f),
                randF32(rng, lowRank * hcDim, 0.1f),
                randF32(rng, hcDim * lowRank, 0.1f),
                inject ? randF32(rng, hc * hcDim, 0.1f) : null);
    }

    private static FloatTensor randF32(Random rng, int n, float scale) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) {
            a[i] = (float) (rng.nextGaussian() * scale);
        }
        return ofF32(a);
    }

    private static FloatTensor constF32(int n, float val) {
        float[] a = new float[n];
        java.util.Arrays.fill(a, val);
        return ofF32(a);
    }

    private static FloatTensor ofF32(float[] a) {
        MemorySegment seg = Arena.ofAuto().allocate((long) a.length * Float.BYTES);
        for (int i = 0; i < a.length; i++) {
            seg.setAtIndex(ValueLayout.JAVA_FLOAT.withOrder(ByteOrder.LITTLE_ENDIAN), i, a[i]);
        }
        return new FP32FloatTensor(a.length, seg);
    }

    private static Qwen4Exp buildMinimalTornadoModel(
            int hc,
            boolean mismatchNextnGateUp,
            boolean fp16NextnEnorm,
            boolean singleStreamNextnHnorm,
            boolean badEhProjShape) {
        return buildMinimalTornadoModel(
                hc,
                mismatchNextnGateUp,
                fp16NextnEnorm,
                singleStreamNextnHnorm,
                badEhProjShape,
                false,
                false,
                false);
    }

    private static Qwen4Exp buildMinimalTornadoModel(
            int hc,
            boolean mismatchNextnGateUp,
            boolean fp16NextnEnorm,
            boolean singleStreamNextnHnorm,
            boolean badEhProjShape,
            boolean transposedEhProj,
            boolean f32TokenEmbd,
            boolean mismatchedRecurrentHeadWidth) {
        int dim = 64;
        int hidden = 64;
        int vocab = 32;
        int trunkLayers = 2;
        int totalBlocks = 3;
        int heads = 2;
        int kvHeads = 1;
        int headDim = 32;
        int ropeDim = 16;
        int lowRank = 32;
        int hcDim = hc * dim;
        int ctx = 32;
        int ssmState = mismatchedRecurrentHeadWidth ? 16 : 32;
        Qwen35Configuration cfg =
                new Qwen35Configuration(
                        "Q8_0",
                        dim,
                        hidden,
                        trunkLayers,
                        1,
                        heads,
                        kvHeads,
                        headDim,
                        headDim,
                        2,
                        4,
                        ssmState,
                        2,
                        2,
                        64,
                        ropeDim,
                        vocab,
                        ctx,
                        ctx,
                        1e-6f,
                        10000f);
        Qwen35Experts experts = new Qwen35Experts(4, 2, hidden, hidden);
        Qwen4ExpHyperparameters hp =
                new Qwen4ExpHyperparameters(
                        hc,
                        lowRank,
                        2,
                        32,
                        16,
                        new int[trunkLayers],
                        -1,
                        0,
                        0,
                        0,
                        0,
                        0,
                        new long[0],
                        new long[0],
                        new long[0]);
        int convDim = cfg.deltaNetConvDim();
        int valDim = cfg.deltaNetValueDim();
        int valHeads = cfg.numberOfValueHeads();
        int qGateDim = cfg.queryGateDim();
        int kvDim = cfg.kvDim();
        int attnDim = cfg.attentionOutputInputDim();

        TornadoTensor[] empty = new TornadoTensor[totalBlocks];
        TornadoTensor[] wq = new TornadoTensor[totalBlocks];
        TornadoTensor[] wk = new TornadoTensor[totalBlocks];
        TornadoTensor[] wv = new TornadoTensor[totalBlocks];
        TornadoTensor[] wo = new TornadoTensor[totalBlocks];
        TornadoTensor[] qn = new TornadoTensor[totalBlocks];
        TornadoTensor[] kn = new TornadoTensor[totalBlocks];
        TornadoTensor[] ssmQkv = new TornadoTensor[totalBlocks];
        TornadoTensor[] ssmGate = new TornadoTensor[totalBlocks];
        TornadoTensor[] ssmConv = new TornadoTensor[totalBlocks];
        TornadoTensor[] ssmAlpha = new TornadoTensor[totalBlocks];
        TornadoTensor[] ssmBeta = new TornadoTensor[totalBlocks];
        TornadoTensor[] ssmDt = new TornadoTensor[totalBlocks];
        TornadoTensor[] ssmA = new TornadoTensor[totalBlocks];
        TornadoTensor[] ssmNorm = new TornadoTensor[totalBlocks];
        TornadoTensor[] ssmOut = new TornadoTensor[totalBlocks];
        TornadoTensor[] router = new TornadoTensor[totalBlocks];
        TornadoTensor[] gateE = new TornadoTensor[totalBlocks];
        TornadoTensor[] upE = new TornadoTensor[totalBlocks];
        TornadoTensor[] downE = new TornadoTensor[totalBlocks];
        TornadoTensor[] shG = new TornadoTensor[totalBlocks];
        TornadoTensor[] shU = new TornadoTensor[totalBlocks];
        TornadoTensor[] shD = new TornadoTensor[totalBlocks];
        TornadoTensor[] shGateIn = new TornadoTensor[totalBlocks];
        for (int b = 0; b < totalBlocks; b++) {
            if (b < trunkLayers && cfg.isRecurrentLayer(b)) {
                ssmQkv[b] = zeroQ8(dim, convDim);
                ssmGate[b] = zeroQ8(dim, valDim);
                ssmConv[b] = zeroF32Matrix(cfg.ssmConvKernel(), convDim);
                ssmAlpha[b] = zeroF32Matrix(dim, valHeads);
                ssmBeta[b] = zeroF32Matrix(dim, valHeads);
                ssmDt[b] = zeroF32(valHeads);
                ssmA[b] = zeroF32(valHeads);
                ssmNorm[b] = zeroF32(cfg.headValueDim());
                ssmOut[b] = zeroQ8(valDim, dim);
            } else {
                wq[b] = zeroQ8(dim, qGateDim);
                wk[b] = zeroQ8(dim, kvDim);
                wv[b] = zeroQ8(dim, kvDim);
                wo[b] = zeroQ8(attnDim, dim);
                qn[b] = zeroF32(headDim);
                kn[b] = zeroF32(headDim);
            }
            router[b] = zeroF32Matrix(dim, experts.count());
            gateE[b] =
                    (mismatchNextnGateUp && b == trunkLayers)
                            ? zeroQ4Experts(dim, hidden, experts.count())
                            : zeroQ8Experts(dim, hidden, experts.count());
            upE[b] = zeroQ8Experts(dim, hidden, experts.count());
            downE[b] = zeroQ8Experts(hidden, dim, experts.count());
            shG[b] = zeroQ8(dim, hidden);
            shU[b] = zeroQ8(dim, hidden);
            shD[b] = zeroQ8(hidden, dim);
            shGateIn[b] = zeroF32(dim);
        }
        Qwen4ExpTornadoWeights.HyperConnection hcW =
                new Qwen4ExpTornadoWeights.HyperConnection(
                        zeroF32(hcDim),
                        zeroQ8(hcDim, lowRank),
                        zeroQ8(lowRank, hcDim),
                        zeroQ8(hcDim, hc));
        Qwen4ExpTornadoWeights.HyperConnection hcHead =
                new Qwen4ExpTornadoWeights.HyperConnection(
                        zeroF32(hcDim), zeroQ8(hcDim, lowRank), zeroQ8(lowRank, hcDim), null);
        Qwen4ExpTornadoWeights.HyperConnection[] hcAttn = {hcW, hcW};
        Qwen4ExpTornadoWeights.HyperConnection[] hcFfn = {hcW, hcW};
        TornadoTensor ehProj =
                badEhProjShape
                        ? zeroQ4(dim, dim)
                        : (transposedEhProj ? zeroQ4(dim, 2 * dim) : zeroQ4(2 * dim, dim));
        Qwen4ExpTornadoWeights.Nextn nextn =
                new Qwen4ExpTornadoWeights.Nextn(
                        trunkLayers,
                        fp16NextnEnorm
                                ? new FP16TornadoTensor(new HalfFloatArray(dim), Shape.of(dim))
                                : zeroF32(dim),
                        singleStreamNextnHnorm ? zeroF32(dim) : zeroF32(hcDim),
                        ehProj,
                        hcW,
                        hcW,
                        hcHead,
                        null,
                        0);
        Qwen35TornadoWeights trunk =
                new Qwen35TornadoWeights(
                        totalBlocks,
                        f32TokenEmbd ? zeroF32Matrix(dim, vocab) : zeroQ8(dim, vocab),
                        empty,
                        empty,
                        empty,
                        empty,
                        empty,
                        zeroF32(dim),
                        zeroQ8(dim, vocab),
                        zeroF32(ctx * (ropeDim / 2)),
                        zeroF32(ctx * (ropeDim / 2)),
                        wq,
                        wk,
                        wv,
                        wo,
                        qn,
                        kn,
                        ssmQkv,
                        ssmGate,
                        ssmConv,
                        ssmAlpha,
                        ssmBeta,
                        ssmDt,
                        ssmA,
                        ssmNorm,
                        ssmOut,
                        DataType.Q8_0);
        Qwen35MoeTornadoWeights moe =
                new Qwen35MoeTornadoWeights(
                        trunk,
                        new Qwen35ExpertWeights<>(
                                router, gateE, upE, downE, shG, shU, shD, shGateIn));
        Qwen4ExpTornadoWeights weights =
                new Qwen4ExpTornadoWeights(
                        moe,
                        hcAttn,
                        hcFfn,
                        hcHead,
                        new Qwen4ExpTornadoWeights.Indexer[trunkLayers],
                        null,
                        nextn,
                        0L);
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

    private static TornadoTensor zeroF32(int elems) {
        return new FP32TornadoTensor(new FloatArray(elems), Shape.of(elems));
    }

    private static TornadoTensor zeroF32Matrix(int d0, int d1) {
        return new FP32TornadoTensor(new FloatArray(d0 * d1), Shape.of(d0, d1));
    }

    private static TornadoTensor zeroQ8(int inDim, int outDim) {
        int bytes = ((inDim * outDim) / 32) * 34;
        return new Q8_0TornadoTensor(new ByteArray(bytes), Shape.of(inDim, outDim));
    }

    private static TornadoTensor zeroQ4(int inDim, int outDim) {
        int bytes = ((inDim * outDim) / 32) * 18;
        return new Q4_0TornadoTensor(new ByteArray(bytes), Shape.of(inDim, outDim));
    }

    private static TornadoTensor zeroQ8Experts(int inDim, int outDim, int experts) {
        int bytes = ((inDim * outDim * experts) / 32) * 34;
        return new Q8_0TornadoTensor(new ByteArray(bytes), Shape.of(inDim, outDim, experts));
    }

    private static TornadoTensor zeroQ4Experts(int inDim, int outDim, int experts) {
        int bytes = ((inDim * outDim * experts) / 32) * 18;
        return new Q4_0TornadoTensor(new ByteArray(bytes), Shape.of(inDim, outDim, experts));
    }

    private static Qwen35Configuration syntheticGgufConfig() {
        return new Qwen35Configuration(
                "Q8_0", 64, 128, 2, 1, 2, 1, 32, 32, 2, 4, 32, 2, 2, 64, 16, 16, 32, 32, 1e-6f,
                10000f);
    }

    private static long countEntries(Path dir) throws IOException {
        try (var s = Files.list(dir)) {
            return s.count();
        }
    }

    /** Writes a minimal valid {@code qwen4exp} GGUF (2 trunk layers + blk.2 NextN) for tests. */
    private static void writeSyntheticQwen4ExpGguf(
            Path outPath,
            GGMLType ehProjType,
            boolean includeNextnHcHeadUp,
            boolean badHnorm,
            boolean transposedEhProj,
            GGMLType tokenEmbdType)
            throws IOException {
        writeSyntheticQwen4ExpGguf(
                outPath,
                ehProjType,
                includeNextnHcHeadUp,
                badHnorm,
                transposedEhProj,
                tokenEmbdType,
                new int[] {0, 0, 0},
                false);
    }

    private static void writeSyntheticQwen4ExpGguf(
            Path outPath,
            GGMLType ehProjType,
            boolean includeNextnHcHeadUp,
            boolean badHnorm,
            boolean transposedEhProj,
            GGMLType tokenEmbdType,
            int[] compressRatios,
            boolean includeIndexers)
            throws IOException {
        writeSyntheticQwen4ExpGguf(
                outPath,
                ehProjType,
                includeNextnHcHeadUp,
                badHnorm,
                transposedEhProj,
                tokenEmbdType,
                compressRatios,
                includeIndexers,
                false);
    }

    private static void writeSyntheticQwen4ExpGguf(
            Path outPath,
            GGMLType ehProjType,
            boolean includeNextnHcHeadUp,
            boolean badHnorm,
            boolean transposedEhProj,
            GGMLType tokenEmbdType,
            int[] compressRatios,
            boolean includeIndexers,
            boolean badNextnIndexerShape)
            throws IOException {
        int dim = 64;
        int hc = 4;
        int hcDim = hc * dim;
        int lowRank = 32;
        int vocab = 16;
        int hidden = 64;
        int shared = 64;
        int nExp = 4;
        int used = 2;
        int heads = 2;
        int kvHeads = 1;
        int headDim = 32;
        int convDim = 2 * 64 + 64;
        int valDim = 64;
        int valHeads = 2;

        record TensorDef(String name, int[] dims, GGMLType type) {}
        List<TensorDef> defs = new ArrayList<>();
        defs.add(new TensorDef("token_embd.weight", new int[] {dim, vocab}, tokenEmbdType));
        defs.add(new TensorDef("output.weight", new int[] {dim, vocab}, GGMLType.Q8_0));
        defs.add(new TensorDef("output_hc_norm.weight", new int[] {hcDim}, GGMLType.F32));
        defs.add(new TensorDef("output_hc_down.weight", new int[] {hcDim, lowRank}, GGMLType.F16));
        defs.add(new TensorDef("output_hc_up.weight", new int[] {lowRank, hcDim}, GGMLType.F16));

        for (int b = 0; b < 3; b++) {
            String blk = "blk." + b + ".";
            defs.add(new TensorDef(blk + "hc_attn_norm.weight", new int[] {hcDim}, GGMLType.F32));
            defs.add(
                    new TensorDef(
                            blk + "hc_attn_down_inject.weight",
                            new int[] {hcDim, lowRank + hc},
                            GGMLType.Q8_0));
            defs.add(
                    new TensorDef(
                            blk + "hc_attn_up.weight", new int[] {lowRank, hcDim}, GGMLType.Q8_0));
            defs.add(new TensorDef(blk + "hc_ffn_norm.weight", new int[] {hcDim}, GGMLType.F32));
            defs.add(
                    new TensorDef(
                            blk + "hc_ffn_down_inject.weight",
                            new int[] {hcDim, lowRank + hc},
                            GGMLType.Q8_0));
            defs.add(
                    new TensorDef(
                            blk + "hc_ffn_up.weight", new int[] {lowRank, hcDim}, GGMLType.Q8_0));
            if (b == 0) {
                defs.add(
                        new TensorDef(
                                blk + "attn_qkv_gate.weight",
                                new int[] {dim, convDim + valDim},
                                GGMLType.Q8_0));
                defs.add(
                        new TensorDef(
                                blk + "ssm_beta_alpha.weight",
                                new int[] {dim, 2 * valHeads},
                                GGMLType.F32));
                defs.add(
                        new TensorDef(
                                blk + "ssm_out.weight", new int[] {valDim, dim}, GGMLType.Q8_0));
                defs.add(
                        new TensorDef(
                                blk + "ssm_conv1d.weight", new int[] {4, convDim}, GGMLType.F32));
                defs.add(new TensorDef(blk + "ssm_dt.bias", new int[] {valHeads}, GGMLType.F32));
                defs.add(new TensorDef(blk + "ssm_a", new int[] {valHeads}, GGMLType.F32));
                defs.add(new TensorDef(blk + "ssm_norm.weight", new int[] {32}, GGMLType.F32));
            } else {
                defs.add(
                        new TensorDef(
                                blk + "attn_q.weight",
                                new int[] {dim, 2 * heads * headDim},
                                GGMLType.Q8_0));
                defs.add(
                        new TensorDef(
                                blk + "attn_k.weight",
                                new int[] {dim, kvHeads * headDim},
                                GGMLType.Q8_0));
                defs.add(
                        new TensorDef(
                                blk + "attn_v.weight",
                                new int[] {dim, kvHeads * headDim},
                                GGMLType.Q8_0));
                defs.add(
                        new TensorDef(
                                blk + "attn_output.weight",
                                new int[] {heads * headDim, dim},
                                GGMLType.Q8_0));
                defs.add(
                        new TensorDef(
                                blk + "attn_q_norm.weight", new int[] {headDim}, GGMLType.F32));
                defs.add(
                        new TensorDef(
                                blk + "attn_k_norm.weight", new int[] {headDim}, GGMLType.F32));
            }
            defs.add(
                    new TensorDef(
                            blk + "ffn_gate_inp.weight", new int[] {dim, nExp}, GGMLType.F32));
            defs.add(
                    new TensorDef(
                            blk + "ffn_gate_inp_shexp.weight", new int[] {dim}, GGMLType.F32));
            defs.add(
                    new TensorDef(
                            blk + "ffn_gate_exps.weight",
                            new int[] {dim, hidden, nExp},
                            GGMLType.Q8_0));
            defs.add(
                    new TensorDef(
                            blk + "ffn_up_exps.weight",
                            new int[] {dim, hidden, nExp},
                            GGMLType.Q8_0));
            defs.add(
                    new TensorDef(
                            blk + "ffn_down_exps.weight",
                            new int[] {hidden, dim, nExp},
                            GGMLType.Q8_0));
            defs.add(
                    new TensorDef(
                            blk + "ffn_gate_shexp.weight", new int[] {dim, shared}, GGMLType.Q8_0));
            defs.add(
                    new TensorDef(
                            blk + "ffn_up_shexp.weight", new int[] {dim, shared}, GGMLType.Q8_0));
            defs.add(
                    new TensorDef(
                            blk + "ffn_down_shexp.weight", new int[] {shared, dim}, GGMLType.Q8_0));
            if (includeIndexers && b > 0) {
                int qProjOut = (badNextnIndexerShape && b == 2) ? 32 : 64;
                defs.add(
                        new TensorDef(
                                blk + "indexer.q_proj.weight",
                                new int[] {dim, qProjOut},
                                GGMLType.F32));
                defs.add(
                        new TensorDef(
                                blk + "indexer.k_proj.weight", new int[] {dim, 32}, GGMLType.F32));
                defs.add(
                        new TensorDef(blk + "indexer.q_norm.weight", new int[] {32}, GGMLType.F32));
                defs.add(
                        new TensorDef(blk + "indexer.k_norm.weight", new int[] {32}, GGMLType.F32));
            }
        }

        // NextN head tensors at blk.2
        defs.add(new TensorDef("blk.2.nextn.enorm.weight", new int[] {dim}, GGMLType.F32));
        defs.add(
                new TensorDef(
                        "blk.2.nextn.hnorm.weight",
                        new int[] {badHnorm ? dim : hcDim},
                        GGMLType.F32));
        defs.add(
                new TensorDef(
                        "blk.2.nextn.eh_proj.weight",
                        transposedEhProj ? new int[] {dim, 2 * dim} : new int[] {2 * dim, dim},
                        ehProjType));
        defs.add(new TensorDef("blk.2.nextn.hc_head_norm.weight", new int[] {hcDim}, GGMLType.F32));
        defs.add(
                new TensorDef(
                        "blk.2.nextn.hc_head_down.weight",
                        new int[] {hcDim, lowRank},
                        GGMLType.Q4_0));
        if (includeNextnHcHeadUp) {
            defs.add(
                    new TensorDef(
                            "blk.2.nextn.hc_head_up.weight",
                            new int[] {lowRank, hcDim},
                            GGMLType.Q4_0));
        }

        // Metadata KV pairs
        Map<String, Object> kv = new LinkedHashMap<>();
        kv.put("general.architecture", "qwen4exp");
        kv.put("general.file_type", 7); // Q8_0
        kv.put("qwen4exp.block_count", 3);
        kv.put("qwen4exp.nextn_predict_layers", 1);
        kv.put("qwen4exp.context_length", 32);
        kv.put("qwen4exp.embedding_length", dim);
        kv.put("qwen4exp.attention.head_count", heads);
        kv.put("qwen4exp.attention.head_count_kv", kvHeads);
        kv.put("qwen4exp.attention.key_length", headDim);
        kv.put("qwen4exp.attention.value_length", headDim);
        kv.put("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        kv.put("qwen4exp.attention.full_attention_interval", 2);
        kv.put("qwen4exp.attention.recurrent_layers", new boolean[] {true, false, false});
        kv.put("qwen4exp.rope.dimension_count", 16);
        kv.put("qwen4exp.rope.freq_base", 10000.0f);
        kv.put("qwen4exp.ssm.conv_kernel", 4);
        kv.put("qwen4exp.ssm.state_size", 32);
        kv.put("qwen4exp.ssm.group_count", 2);
        kv.put("qwen4exp.ssm.time_step_rank", valHeads);
        kv.put("qwen4exp.ssm.inner_size", valDim);
        kv.put("qwen4exp.expert_count", nExp);
        kv.put("qwen4exp.expert_used_count", used);
        kv.put("qwen4exp.expert_feed_forward_length", hidden);
        kv.put("qwen4exp.expert_shared_feed_forward_length", shared);
        kv.put("qwen4exp.hyper_connection.count", hc);
        kv.put("qwen4exp.hyper_connection.low_rank", lowRank);
        kv.put("qwen4exp.attention.indexer.head_count", 2);
        kv.put("qwen4exp.attention.indexer.key_length", 32);
        kv.put("qwen4exp.attention.indexer.top_k", 16);
        kv.put("qwen4exp.attention.compress_ratios", compressRatios);
        kv.put("tokenizer.ggml.model", "gpt2");
        String[] tokens = new String[vocab];
        for (int i = 0; i < vocab; i++) {
            tokens[i] = i == 0 ? "<|endoftext|>" : ("t" + i);
        }
        kv.put("tokenizer.ggml.tokens", tokens);
        kv.put("tokenizer.ggml.merges", new String[0]);
        kv.put("tokenizer.ggml.bos_token_id", 0);
        kv.put("tokenizer.ggml.eos_token_id", 0);

        ByteArrayOutputStream header = new ByteArrayOutputStream();
        putInt(header, 0x46554747); // GGUF
        putInt(header, 3);
        putLong(header, defs.size());
        putLong(header, kv.size());
        for (var e : kv.entrySet()) {
            putStr(header, e.getKey());
            Object v = e.getValue();
            if (v instanceof String s) {
                putInt(header, 8);
                putStr(header, s);
            } else if (v instanceof Integer iv) {
                putInt(header, 4);
                putInt(header, iv);
            } else if (v instanceof Float fv) {
                putInt(header, 6);
                putInt(header, Float.floatToRawIntBits(fv));
            } else if (v instanceof boolean[] ba) {
                putInt(header, 9);
                putInt(header, 7);
                putLong(header, ba.length);
                for (boolean b : ba) {
                    header.write(b ? 1 : 0);
                }
            } else if (v instanceof int[] ia) {
                putInt(header, 9);
                putInt(header, 4);
                putLong(header, ia.length);
                for (int x : ia) {
                    putInt(header, x);
                }
            } else if (v instanceof String[] sa) {
                putInt(header, 9);
                putInt(header, 8);
                putLong(header, sa.length);
                for (String s : sa) {
                    putStr(header, s);
                }
            }
        }
        long dataOffset = 0L;
        for (TensorDef td : defs) {
            putStr(header, td.name());
            putInt(header, td.dims().length);
            for (int d : td.dims()) {
                putLong(header, d);
            }
            putInt(header, td.type().ordinal());
            putLong(header, dataOffset);
            long elems = 1L;
            for (int d : td.dims()) {
                elems *= d;
            }
            long bs = td.type().getBlockSize();
            long bytes = ((elems + bs - 1) / bs) * td.type().getTypeSize();
            dataOffset += (bytes + 31L) & ~31L;
        }
        while ((header.size() & 31) != 0) {
            header.write(0);
        }
        byte[] all = new byte[header.size() + (int) dataOffset];
        System.arraycopy(header.toByteArray(), 0, all, 0, header.size());
        Files.write(outPath, all);
    }

    private static void writeMinimalShard(
            Path outPath, int splitNo, int splitCount, int totalTensors, List<String> tensorNames)
            throws IOException {
        Map<String, Object> kv = new LinkedHashMap<>();
        kv.put("general.architecture", "qwen4exp");
        kv.put("split.no", splitNo);
        kv.put("split.count", splitCount);
        kv.put("split.tensors.count", totalTensors);
        ByteArrayOutputStream header = new ByteArrayOutputStream();
        putInt(header, 0x46554747);
        putInt(header, 3);
        putLong(header, tensorNames.size());
        putLong(header, kv.size());
        for (var e : kv.entrySet()) {
            putStr(header, e.getKey());
            Object v = e.getValue();
            if (v instanceof String s) {
                putInt(header, 8);
                putStr(header, s);
            } else if (v instanceof Integer iv) {
                putInt(header, 4);
                putInt(header, iv);
            }
        }
        long dataOffset = 0L;
        for (String name : tensorNames) {
            putStr(header, name);
            putInt(header, 1);
            putLong(header, 32L);
            putInt(header, GGMLType.F32.ordinal());
            putLong(header, dataOffset);
            dataOffset += 128L;
        }
        while ((header.size() & 31) != 0) {
            header.write(0);
        }
        byte[] all = new byte[header.size() + (int) dataOffset];
        System.arraycopy(header.toByteArray(), 0, all, 0, header.size());
        Files.write(outPath, all);
    }

    private static void putInt(ByteArrayOutputStream out, int v) {
        ByteBuffer b = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v);
        out.writeBytes(b.array());
    }

    private static void putLong(ByteArrayOutputStream out, long v) {
        ByteBuffer b = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v);
        out.writeBytes(b.array());
    }

    private static void putStr(ByteArrayOutputStream out, String s) {
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
        putLong(out, bytes.length);
        out.writeBytes(bytes);
    }

    private static float[] toArray(FloatTensor t) {
        float[] out = new float[t.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = t.getFloat(i);
        }
        return out;
    }
}

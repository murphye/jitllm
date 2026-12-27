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
package org.beehive.jitllm.golden;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import org.beehive.jitllm.api.GenerationRequest;
import org.beehive.jitllm.api.GenerationResult;
import org.beehive.jitllm.api.GenerationSession;
import org.beehive.jitllm.api.LocalModels;
import org.beehive.jitllm.api.ModelOptions;
import org.beehive.jitllm.api.SessionOptions;
import org.beehive.jitllm.api.TextGenerationModel;
import org.beehive.jitllm.backend.cpu.DFlash2CpuEngine;
import org.beehive.jitllm.backend.tornado.TornadoVMMasterPlan;
import org.beehive.jitllm.backend.tornado.TornadoVMMasterPlanBatchPrefillDecode;
import org.beehive.jitllm.backend.tornado.dflash.DFlash2Workspace;
import org.beehive.jitllm.backend.tornado.dflash.MuseGlimmerDFlash2Extension;
import org.beehive.jitllm.backend.tornado.dflash.MuseGlimmerDFlash2Graphs;
import org.beehive.jitllm.backend.tornado.dflash.MuseGlimmerDFlash2Runner;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2Configuration;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2DraftModel;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2Stats;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.weights.tornado.MuseGlimmerTornadoWeights;
import org.beehive.jitllm.model.loader.DFlash2Loader;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.beehive.jitllm.model.museglimmer.MuseGlimmer;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.beehive.jitllm.tensor.standard.Q4_KFloatTensor;
import org.junit.Test;
import uk.ac.manchester.tornado.api.DataRange;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;

/**
 * Class B on-hardware verification for experimental Muse Glimmer 1.5 30B DFlash2 speculative
 * decoding.
 *
 * <p>Skips cleanly when the target or DFlash2 GGUF weights are absent. Run under {@code
 * -Paccel-tests} on a GPU with {@code -Duse.tornadovm=true -Dtornado.device.memory=28GB}.
 */
public class MuseGlimmerDFlash2AccelTest {

    private static final String DEFAULT_DIR =
            System.getProperty("user.home")
                    + "/.cache/jitllm/models/meta-models/Muse-Glimmer-1.5-30B-GGUF";

    private static Path resolveTargetModel() {
        String prop = System.getProperty("jitllm.test.museglimmer.model");
        if (prop != null && !prop.isBlank()) {
            return Path.of(prop);
        }
        return Path.of(DEFAULT_DIR, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
    }

    private static Path resolveDFlash2Model() {
        String prop = System.getProperty("jitllm.test.museglimmer.dflash2.model");
        if (prop != null && !prop.isBlank()) {
            return Path.of(prop);
        }
        return Path.of(DEFAULT_DIR, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
    }

    @Test
    public void draftCpuGpuParityOnRealWeights() throws Exception {
        Path targetPath = resolveTargetModel();
        Path dflashPath = resolveDFlash2Model();
        assumeTrue(
                "Target Muse Glimmer GGUF missing: " + targetPath, Files.isRegularFile(targetPath));
        assumeTrue("DFlash2 GGUF missing: " + dflashPath, Files.isRegularFile(dflashPath));

        String prevModel = System.getProperty(DFlash2Configuration.MODEL_PROPERTY);
        String prevPrefill = System.getProperty("jitllm.withPrefillDecode");
        String prevBatch = System.getProperty("jitllm.prefillBatchSize");
        System.setProperty(DFlash2Configuration.MODEL_PROPERTY, dflashPath.toString());
        System.setProperty("jitllm.withPrefillDecode", "true");
        System.setProperty("jitllm.prefillBatchSize", "2048");
        try {
            MuseGlimmer model = (MuseGlimmer) ModelLoader.loadModel(targetPath, 32768, true, true);
            ExecutionPolicy policy = ExecutionPolicy.fromSystemProperties();
            MuseGlimmerState state =
                    (MuseGlimmerState) model.createNewState(policy.prefillBatchSize());
            state.resolveExecutionPolicy(policy);
            TornadoVMMasterPlanBatchPrefillDecode plan =
                    (TornadoVMMasterPlanBatchPrefillDecode)
                            TornadoVMMasterPlan.initializeTornadoVMPlan(state, model);
            try {
                MuseGlimmerTornadoWeights weights = (MuseGlimmerTornadoWeights) model.weights();
                MuseGlimmerDFlash2Extension ext =
                        (MuseGlimmerDFlash2Extension) plan.speculativeExtension().orElseThrow();
                DFlash2Workspace dflash = ext.workspace();
                MuseGlimmerDFlash2Graphs graphs = ext.graphs();
                FloatTensor embTable = MuseGlimmerDFlash2Runner.wrapEmbeddingTensor(weights);
                int dim = model.configuration().dim();

                float[] mask = new float[dim];
                int maskTok = dflash.config.maskTokenId();
                for (int j = 0; j < dim; j++) {
                    mask[j] = embTable.getFloat(maskTok * dim + j);
                }
                dflash.cachedMaskEmbedding = mask;

                // Capture real 30B target features for 3 prefix positions on GPU.
                int[] prompt = {200000, 128000, 1000, 2000};
                dflash.verifyInfo.set(0, 0);
                dflash.verifyInfo.set(1, 3);
                dflash.verifyInfo.set(2, 0);
                dflash.verifyInfo.set(3, 0);
                for (int r = 0; r < 3; r++) {
                    for (int j = 0; j < dim; j++) {
                        dflash.verifyX.set(r * dim + j, embTable.getFloat(prompt[r] * dim + j));
                    }
                }
                plan.executeExtraGraph(graphs.verifyActIdx());
                TornadoExecutionResult lastRes = null;
                for (int g = 0; g < graphs.verifyLayerCount(); g++) {
                    lastRes = plan.executeExtraGraph(graphs.verifyLayerStartIdx() + g);
                }
                int encIn = dflash.config.encoderInputDim();
                lastRes.transferToHost(new DataRange(dflash.verifyFeatures).withSize(3 * encIn));
                float[] cpuFeats = new float[3 * encIn];
                for (int i = 0; i < cpuFeats.length; i++) {
                    cpuFeats[i] = dflash.verifyFeatures.get(i);
                }

                // Inject + draft on GPU.
                dflash.draftValidFrom = 0;
                MuseGlimmerDFlash2Runner.runInjectVerify(plan, graphs, dflash, 0, 3);
                int topK = dflash.config.selectorTopK();
                int rank = dflash.config.selectorRank();
                var gpuProp =
                        MuseGlimmerDFlash2Runner.runDraft(
                                plan,
                                graphs,
                                dflash,
                                embTable,
                                prompt[3],
                                3,
                                15,
                                0.0f,
                                null,
                                new int[15][topK],
                                new float[15][topK],
                                new float[15 * rank],
                                dim);

                // Inject + draft on exact CPU reference engine with the same weights & features.
                DFlash2DraftModel cpuDraft = DFlash2Loader.load(dflashPath, false);
                var wclsSeg = weights.wclsByteArray.asByteArray().getSegment();
                FloatTensor wclsHost =
                        new Q4_KFloatTensor((int) (wclsSeg.byteSize() / 144 * 256), wclsSeg);
                DFlash2CpuEngine cpuEngine = new DFlash2CpuEngine(cpuDraft, embTable, wclsHost);
                cpuEngine.inject(cpuFeats, 0, 3);
                var cpuProp = cpuEngine.draft(prompt[3], 3, 15, 0.0f, null);

                int matches = 0;
                for (int i = 0; i < 15; i++) {
                    if (gpuProp.tokens()[i] == cpuProp.tokens()[i]) {
                        matches++;
                    }
                }
                assertTrue(
                        "Expected >= 12/15 CPU-vs-GPU draft agreement on real 2.8B weights (got "
                                + matches
                                + "/15)",
                        matches >= 12);
            } finally {
                plan.freeTornadoExecutionPlan();
            }
        } finally {
            restoreProp(DFlash2Configuration.MODEL_PROPERTY, prevModel);
            restoreProp("jitllm.withPrefillDecode", prevPrefill);
            restoreProp("jitllm.prefillBatchSize", prevBatch);
        }
    }

    @Test
    public void losslessGreedySelfConsistencyAndStochasticExecution() throws Exception {
        Path targetPath = resolveTargetModel();
        Path dflashPath = resolveDFlash2Model();
        assumeTrue(
                "Target Muse Glimmer GGUF missing: " + targetPath, Files.isRegularFile(targetPath));
        assumeTrue("DFlash2 GGUF missing: " + dflashPath, Files.isRegularFile(dflashPath));

        String prevModel = System.getProperty(DFlash2Configuration.MODEL_PROPERTY);
        String prevDraft = System.getProperty(DFlash2Configuration.DRAFT_TOKENS_PROPERTY);
        String prevEffort = System.getProperty("jitllm.museglimmer.reasoningEffort");
        System.setProperty(DFlash2Configuration.MODEL_PROPERTY, dflashPath.toString());
        System.setProperty("jitllm.museglimmer.reasoningEffort", "low");
        try {
            ModelOptions opts = ModelOptions.builder().contextLength(32768).build();
            String prompt =
                    "Write a clean Java implementation of an O(1) LRU cache using a doubly linked"
                            + " list and HashMap. Output only the code.";
            try (TextGenerationModel model =
                            (TextGenerationModel) LocalModels.load(targetPath, opts);
                    GenerationSession session = model.newSession(SessionOptions.defaults())) {
                session.prepare();

                // Full block draftTokens=15 (verify B=16).
                System.setProperty(DFlash2Configuration.DRAFT_TOKENS_PROPERTY, "15");
                session.reset();
                MuseGlimmerDFlash2Runner.clearLastStats();
                GenerationResult fullBlock =
                        session.generate(
                                GenerationRequest.builder()
                                        .prompt(prompt)
                                        .maxNewTokens(256)
                                        .temperature(0.0f)
                                        .build());
                DFlash2Stats fullStats = MuseGlimmerDFlash2Runner.lastStats();
                assertNotNull(
                        "Expected DFlash2 speculative path to run for draftTokens=15", fullStats);
                assertTrue(
                        "Expected DFlash2 rounds > 0 for draftTokens=15",
                        fullStats.rounds() > 0 && fullStats.totalEmitted() > 0);

                // Narrow draftTokens=1 (verify B=2) on the exact same FP16 verify engine: greedy
                // speculative verification MUST produce the exact same token sequence!
                System.setProperty(DFlash2Configuration.DRAFT_TOKENS_PROPERTY, "1");
                session.reset();
                MuseGlimmerDFlash2Runner.clearLastStats();
                GenerationResult narrowBlock =
                        session.generate(
                                GenerationRequest.builder()
                                        .prompt(prompt)
                                        .maxNewTokens(256)
                                        .temperature(0.0f)
                                        .build());
                DFlash2Stats narrowStats = MuseGlimmerDFlash2Runner.lastStats();
                assertNotNull(
                        "Expected DFlash2 speculative path to run for draftTokens=1", narrowStats);
                assertTrue(
                        "Expected DFlash2 rounds > 0 for draftTokens=1",
                        narrowStats.rounds() > 0 && narrowStats.totalEmitted() > 0);

                assertFalse(
                        "Greedy DFlash2 visible output must be non-empty",
                        fullBlock.text().isBlank());
                assertEquals(
                        "Lossless greedy DFlash2 must match identically between draftTokens=15 and"
                                + " draftTokens=1",
                        narrowBlock.text(),
                        fullBlock.text());

                // Stochastic sampling (Leviathan et al. exact rejection sampling).
                System.setProperty(DFlash2Configuration.DRAFT_TOKENS_PROPERTY, "15");
                session.reset();
                MuseGlimmerDFlash2Runner.clearLastStats();
                GenerationResult stochastic =
                        session.generate(
                                GenerationRequest.builder()
                                        .prompt(prompt)
                                        .maxNewTokens(256)
                                        .temperature(0.7f)
                                        .topP(0.9f)
                                        .seed(42L)
                                        .build());
                DFlash2Stats stochasticStats = MuseGlimmerDFlash2Runner.lastStats();
                assertNotNull(
                        "Expected DFlash2 speculative path to run for stochastic mode",
                        stochasticStats);
                assertTrue(
                        "Expected DFlash2 rounds > 0 for stochastic mode",
                        stochasticStats.rounds() > 0 && stochasticStats.totalEmitted() > 0);
                assertTrue("Stochastic run must generate tokens", stochastic.generatedTokens() > 0);
                assertFalse("Stochastic output must be non-empty", stochastic.text().isBlank());
            }
        } finally {
            restoreProp(DFlash2Configuration.MODEL_PROPERTY, prevModel);
            restoreProp(DFlash2Configuration.DRAFT_TOKENS_PROPERTY, prevDraft);
            restoreProp("jitllm.museglimmer.reasoningEffort", prevEffort);
        }
    }

    private static void restoreProp(String key, String prev) {
        if (prev == null) {
            System.clearProperty(key);
        } else {
            System.setProperty(key, prev);
        }
    }
}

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

import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Set;
import java.util.SplittableRandom;
import java.util.function.Consumer;
import java.util.function.IntConsumer;
import org.beehive.jitllm.auxiliary.RunMetrics;
import org.beehive.jitllm.backend.tornado.TornadoBatchPrefillPass;
import org.beehive.jitllm.backend.tornado.TornadoVMMasterPlanBatchPrefillDecode;
import org.beehive.jitllm.inference.CancellableTokenConsumer;
import org.beehive.jitllm.inference.GenerationCursor;
import org.beehive.jitllm.inference.PromptIngestion;
import org.beehive.jitllm.inference.sampler.Sampler;
import org.beehive.jitllm.inference.speculative.DraftProposal;
import org.beehive.jitllm.inference.speculative.SpeculativeDecoder;
import org.beehive.jitllm.inference.speculative.SpeculativeVerifier;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2Configuration;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2Selector;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2Stats;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.tornado.MuseGlimmerTornadoWeights;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.museglimmer.MuseGlimmer;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.beehive.jitllm.tensor.standard.Q4_0FloatTensor;
import org.beehive.jitllm.tensor.standard.Q4_1FloatTensor;
import org.beehive.jitllm.tensor.standard.Q4_KFloatTensor;
import org.beehive.jitllm.tensor.standard.Q5_0FloatTensor;
import org.beehive.jitllm.tensor.standard.Q5_KFloatTensor;
import org.beehive.jitllm.tensor.standard.Q6_KFloatTensor;
import org.beehive.jitllm.tensor.standard.Q8_0FloatTensor;
import org.beehive.jitllm.tokenizer.Tokenizer;
import uk.ac.manchester.tornado.api.DataRange;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * Orchestrates experimental GPU DFlash2 block-diffusion speculative decoding for Meta Muse Glimmer
 * 1.5 30B over a {@link TornadoVMMasterPlanBatchPrefillDecode}.
 */
public final class MuseGlimmerDFlash2Runner {

    private static final System.Logger LOGGER =
            System.getLogger(MuseGlimmerDFlash2Runner.class.getName());

    private static final boolean IGNORE_EOS = Boolean.getBoolean("jitllm.bench.ignoreEos");

    /** Snapshot of the most recent DFlash2 generation's stats (for diagnostics and tests). */
    private static volatile DFlash2Stats lastStats;

    private MuseGlimmerDFlash2Runner() {}

    /** Returns the stats recorded by the most recent DFlash2 generation, or {@code null}. */
    public static DFlash2Stats lastStats() {
        return lastStats;
    }

    /** Clears {@link #lastStats()} prior to a fresh test invocation. */
    public static void clearLastStats() {
        lastStats = null;
    }

    /**
     * Whether {@code sampler} is supported for exact lossless DFlash2 verification under host
     * sampling residency.
     */
    public static boolean supportsSampler(Sampler sampler) {
        return supportsSampler(sampler, ExecutionPolicy.SamplingResidency.HOST);
    }

    /**
     * Whether {@code sampler} is supported for exact lossless DFlash2 verification under {@code
     * samplingResidency}. Greedy argmax ({@link Sampler#TENSOR_ARGMAX}) runs on-device without
     * logits transfer and is supported under both {@code HOST} and {@code DEVICE} residency; plain
     * temperature/top-p sampling transfers target logits to the host and is therefore only
     * supported under {@code HOST} residency. Stateful penalty samplers, custom callbacks, and
     * stochastic samplers under {@code DEVICE} residency fall back cleanly to non-speculative
     * single-token decode.
     */
    public static boolean supportsSampler(
            Sampler sampler, ExecutionPolicy.SamplingResidency samplingResidency) {
        if (sampler == Sampler.TENSOR_ARGMAX) {
            return true;
        }
        return samplingResidency == ExecutionPolicy.SamplingResidency.HOST
                && sampler instanceof Sampler.TemperatureTopPSampler;
    }

    /**
     * Runs batched target prefill (capturing target layer features for the draft sliding window),
     * emits the first token from the final prompt position, then executes DFlash2 draft + parallel
     * target verify + lossless acceptance rounds until stop/budget/cancellation.
     */
    public static List<Integer> generate(
            MuseGlimmer model,
            MuseGlimmerState state,
            GenerationCursor cursor,
            int startPosition,
            List<Integer> promptTokens,
            Set<Integer> stopTokens,
            int maxTokens,
            Sampler sampler,
            boolean echo,
            IntConsumer onTokenGenerated,
            TornadoVMMasterPlanBatchPrefillDecode plan) {
        Consumer<String> echoSink = echo ? msg -> LOGGER.log(System.Logger.Level.DEBUG, msg) : null;
        return generate(
                model,
                state,
                cursor,
                startPosition,
                promptTokens,
                stopTokens,
                maxTokens,
                sampler,
                echoSink,
                onTokenGenerated,
                plan);
    }

    /**
     * Creates a {@link SpeculativeDecoder} bound to {@code plan}, {@code graphs}, and {@code
     * dflash}.
     */
    public static SpeculativeDecoder decoderFor(
            TornadoVMMasterPlanBatchPrefillDecode plan,
            MuseGlimmerDFlash2Graphs graphs,
            DFlash2Workspace dflash) {
        return new SpeculativeDecoder() {
            @Override
            public boolean supportsSampler(
                    Sampler sampler, ExecutionPolicy.SamplingResidency samplingResidency) {
                return MuseGlimmerDFlash2Runner.supportsSampler(sampler, samplingResidency);
            }

            @Override
            public List<Integer> generate(
                    Model model,
                    State state,
                    GenerationCursor cursor,
                    int startPosition,
                    List<Integer> promptTokens,
                    Set<Integer> stopTokens,
                    int maxTokens,
                    Sampler sampler,
                    Consumer<String> echoSink,
                    IntConsumer onTokenGenerated) {
                return MuseGlimmerDFlash2Runner.generate(
                        (MuseGlimmer) model,
                        (MuseGlimmerState) state,
                        cursor,
                        startPosition,
                        promptTokens,
                        stopTokens,
                        maxTokens,
                        sampler,
                        echoSink,
                        onTokenGenerated,
                        plan,
                        graphs,
                        dflash);
            }
        };
    }

    /**
     * Runs batched target prefill and DFlash2 speculative decoding, forwarding echoed prompt and
     * generated text fragments to {@code echoSink} when non-null.
     */
    public static List<Integer> generate(
            MuseGlimmer model,
            MuseGlimmerState state,
            GenerationCursor cursor,
            int startPosition,
            List<Integer> promptTokens,
            Set<Integer> stopTokens,
            int maxTokens,
            Sampler sampler,
            Consumer<String> echoSink,
            IntConsumer onTokenGenerated,
            TornadoVMMasterPlanBatchPrefillDecode plan) {
        MuseGlimmerDFlash2Extension ext =
                (MuseGlimmerDFlash2Extension)
                        plan.speculativeExtension()
                                .orElseThrow(
                                        () ->
                                                new IllegalStateException(
                                                        "DFlash2 extension not attached to plan"));
        return generate(
                model,
                state,
                cursor,
                startPosition,
                promptTokens,
                stopTokens,
                maxTokens,
                sampler,
                echoSink,
                onTokenGenerated,
                plan,
                ext.graphs(),
                ext.workspace());
    }

    private static List<Integer> generate(
            MuseGlimmer model,
            MuseGlimmerState state,
            GenerationCursor cursor,
            int startPosition,
            List<Integer> promptTokens,
            Set<Integer> stopTokens,
            int maxTokens,
            Sampler sampler,
            Consumer<String> echoSink,
            IntConsumer onTokenGenerated,
            TornadoVMMasterPlanBatchPrefillDecode plan,
            MuseGlimmerDFlash2Graphs graphs,
            DFlash2Workspace dflash) {
        long startNanos = System.nanoTime();
        MuseGlimmerConfiguration targetCfg = model.configuration();
        MuseGlimmerTornadoWeights targetWeights = (MuseGlimmerTornadoWeights) model.weights();
        DFlash2Configuration dCfg = dflash.config;

        int actualMaxTokens =
                (maxTokens < 0 || targetCfg.contextLength() < maxTokens)
                        ? targetCfg.contextLength()
                        : maxTokens;
        int batchSize = state.executionPolicy().prefillBatchSize();
        int promptSize = promptTokens.size();
        int generatedTokenBudget = Math.max(0, actualMaxTokens - startPosition - promptSize);

        List<Integer> generatedTokens = new ArrayList<>();
        PromptIngestion ingestion = PromptIngestion.of(cursor.seed(), promptTokens, startPosition);
        int currentToken = ingestion.firstToken();
        int pos = startPosition;

        // Reconcile draft KV ring state with startPosition (fresh turn, continuation, or rewind).
        if (startPosition <= 0) {
            state.resetKvWriteEnd();
        }
        reconcileDraftKvWindow(dflash, startPosition);
        lastStats = null;

        FloatTensor embTable = wrapEmbeddingTensor(targetWeights);
        ensureMaskEmbedding(dflash, embTable, targetCfg.dim());

        // ── 1. Target batched prefill + draft KV injection of sliding-window tail ──
        boolean seedIsPromptHead = ingestion.firstIndex() == 1;
        int prefillTokenCount = seedIsPromptHead ? Math.max(0, promptSize - 1) : promptSize;
        int[] prefillSeq = new int[prefillTokenCount];
        if (seedIsPromptHead) {
            for (int i = 0; i < prefillTokenCount; i++) {
                prefillSeq[i] = promptTokens.get(i);
            }
        } else if (prefillTokenCount > 0) {
            prefillSeq[0] = currentToken;
            for (int i = 1; i < promptSize; i++) {
                prefillSeq[i] = promptTokens.get(i - 1);
            }
        }

        int prefillCount = Math.max(0, Math.min(prefillTokenCount, actualMaxTokens - pos));
        int swa = dCfg.slidingWindow();
        int prefillEndPos = pos + prefillCount; // exclusive
        int injectCutoffPos = swa > 0 ? Math.max(pos, prefillEndPos - swa) : pos;

        for (int off = 0; off < prefillCount; off += batchSize) {
            int size = Math.min(batchSize, prefillCount - off);
            if (off > 0) {
                plan.awaitBatchPrefill();
            }
            int chunkStartPos = pos + off;
            int[] chunk = Arrays.copyOfRange(prefillSeq, off, off + size);
            TornadoBatchPrefillPass.batchPrefill(model, state, chunk, chunkStartPos, size, plan);
            plan.awaitBatchPrefill();

            // Inject the portion of this prefill chunk that falls inside the draft sliding window.
            int chunkEndPos = chunkStartPos + size;
            if (chunkEndPos > injectCutoffPos) {
                int startRow = Math.max(0, injectCutoffPos - chunkStartPos);
                int toInject = size - startRow;
                injectFromPrefill(
                        plan, graphs, dflash, chunkStartPos + startRow, startRow, toInject);
                if (dflash.draftInjectedUpTo < chunkStartPos + startRow) {
                    dflash.draftValidFrom = chunkStartPos + startRow;
                }
                dflash.draftInjectedUpTo = chunkEndPos;
            }
        }

        if (echoSink != null) {
            for (int b = 0; b < prefillCount; b++) {
                int echoed = promptTokens.get(Math.min(b, promptSize - 1));
                echoSink.accept(
                        Tokenizer.replaceControlCharacters(
                                model.tokenizer().decode(List.of(echoed))));
            }
        }

        if (promptSize > 0) {
            currentToken = promptTokens.get(promptSize - 1);
        }
        pos = startPosition + prefillTokenCount;
        cursor.advance(currentToken);

        long decodeStartNanos = System.nanoTime();
        DFlash2Stats stats = new DFlash2Stats();

        boolean greedy = sampler == Sampler.TENSOR_ARGMAX;
        float temperature = 0.0f;
        float topP = 0.0f;
        SplittableRandom rng = null;
        if (!greedy) {
            Sampler.TemperatureTopPSampler ts = (Sampler.TemperatureTopPSampler) sampler;
            temperature = ts.temperature();
            topP = ts.topP();
            rng = new SplittableRandom(ts.seed());
        }

        int vocabSize = targetCfg.vocabularySize();
        int dim = targetCfg.dim();
        int configuredDraft = dCfg.configuredDraftTokens();

        // ── 2. First generated token via 1-row target verify (also captures last prompt tap) ──
        if (pos < actualMaxTokens && generatedTokens.size() < generatedTokenBudget) {
            int[] singleTok = {currentToken};
            TornadoExecutionResult verifyRes =
                    runTargetVerify(
                            plan, graphs, dflash, embTable, singleTok, 1, pos, state.kvSlot, dim);
            state.recordKvWriteEnd(pos + 1);
            int firstGenerated;
            if (greedy) {
                firstGenerated = dflash.verifyArgmax.get(0);
            } else {
                float[][] logitsRows = readVerifyLogits(verifyRes, dflash, 1, vocabSize);
                float[] probs = new float[vocabSize];
                SpeculativeVerifier.computeTargetProbs(logitsRows[0], temperature, topP, probs);
                firstGenerated = sampleCategorical(probs, rng);
            }

            emitToken(firstGenerated, generatedTokens, model, echoSink, onTokenGenerated);
            if (!isStopToken(firstGenerated, stopTokens)) {
                cursor.advance(firstGenerated);
            }
            // The verify row at pos consumed the last prompt token regardless of whether the
            // emitted token stops generation; commit it so multi-turn continuations retain draft
            // KV history without a gap.
            runInjectVerify(plan, graphs, dflash, pos, 1);
            dflash.draftInjectedUpTo = pos + 1;
            if (!shouldStop(
                    firstGenerated,
                    generatedTokens.size(),
                    generatedTokenBudget,
                    stopTokens,
                    onTokenGenerated)) {
                currentToken = firstGenerated;
                pos++;
            } else {
                finishMetrics(
                        promptSize, startNanos, decodeStartNanos, generatedTokens.size(), stats);
                return generatedTokens;
            }
        }

        // ── 3. Main DFlash2 speculative decoding loop ────────────────────────
        int[] verifyTokens = new int[dflash.maxBlock];
        int[] targetArgmax = new int[dflash.maxBlock];
        int topK = dCfg.selectorTopK();
        int rank = dCfg.selectorRank();
        int[][] candIds = new int[dflash.maxDraft][topK];
        float[][] unary = new float[dflash.maxDraft][topK];
        float[] gates = new float[dflash.maxDraft * rank];

        while (pos < actualMaxTokens && generatedTokens.size() < generatedTokenBudget) {
            int remainingBudget = generatedTokenBudget - generatedTokens.size();
            int remainingCtx = actualMaxTokens - pos;
            // A verify batch of (1 + nDraft) tokens produces up to (1 + nDraft) tokens and writes
            // positions [pos .. pos + nDraft], so cap nDraft so pos + nDraft < actualMaxTokens.
            int nDraft = Math.min(configuredDraft, Math.min(remainingBudget - 1, remainingCtx - 1));

            if (nDraft <= 0) {
                // Only 1 token left in budget or context — run a single-row target verify.
                verifyTokens[0] = currentToken;
                TornadoExecutionResult verifyRes =
                        runTargetVerify(
                                plan,
                                graphs,
                                dflash,
                                embTable,
                                verifyTokens,
                                1,
                                pos,
                                state.kvSlot,
                                dim);
                state.recordKvWriteEnd(pos + 1);
                int nextToken;
                if (greedy) {
                    nextToken = dflash.verifyArgmax.get(0);
                } else {
                    float[][] logitsRows = readVerifyLogits(verifyRes, dflash, 1, vocabSize);
                    float[] probs = new float[vocabSize];
                    SpeculativeVerifier.computeTargetProbs(logitsRows[0], temperature, topP, probs);
                    nextToken = sampleCategorical(probs, rng);
                }
                emitToken(nextToken, generatedTokens, model, echoSink, onTokenGenerated);
                if (!isStopToken(nextToken, stopTokens)) {
                    cursor.advance(nextToken);
                    isCancelled(onTokenGenerated);
                }
                runInjectVerify(plan, graphs, dflash, pos, 1);
                dflash.draftInjectedUpTo = pos + 1;
                break;
            }

            // (a) Draft nDraft tokens via 1-launch GPU block diffusion + CPU selector walk.
            long t0 = System.nanoTime();
            DraftProposal proposal =
                    runDraft(
                            plan,
                            graphs,
                            dflash,
                            embTable,
                            currentToken,
                            pos,
                            nDraft,
                            temperature,
                            rng,
                            candIds,
                            unary,
                            gates,
                            dim);
            long t1 = System.nanoTime();

            // (b) Verify [anchor, draft_0 .. draft_{nDraft-1}] in parallel on target 30B model.
            int verifyLen = nDraft + 1;
            verifyTokens[0] = currentToken;
            System.arraycopy(proposal.tokens(), 0, verifyTokens, 1, nDraft);

            TornadoExecutionResult verifyRes =
                    runTargetVerify(
                            plan,
                            graphs,
                            dflash,
                            embTable,
                            verifyTokens,
                            verifyLen,
                            pos,
                            state.kvSlot,
                            dim);
            // Record the full speculative lookahead written to the target sliding KV ring so
            // rewind eligibility accounts for positions written even when drafts are rejected.
            state.recordKvWriteEnd(pos + verifyLen);
            long t2 = System.nanoTime();

            // (c) Lossless verification (greedy GPU argmax or exact Leviathan rejection sampling).
            SpeculativeVerifier.VerificationResult vr;
            if (greedy) {
                for (int i = 0; i < verifyLen; i++) {
                    targetArgmax[i] = dflash.verifyArgmax.get(i);
                }
                vr = SpeculativeVerifier.verifyGreedy(proposal.tokens(), targetArgmax);
            } else {
                float[][] logitsRows = readVerifyLogits(verifyRes, dflash, verifyLen, vocabSize);
                vr =
                        SpeculativeVerifier.verifyStochastic(
                                proposal, logitsRows, temperature, topP, rng);
            }

            // (d) Emit accepted tokens sequentially, advancing cursor for every non-EOS token.
            int[] emittedBatch = vr.emittedTokens();
            BatchEmitOutcome outcome =
                    emitBatchAndAdvanceCursor(
                            emittedBatch,
                            generatedTokens,
                            generatedTokenBudget,
                            stopTokens,
                            cursor,
                            model,
                            echoSink,
                            onTokenGenerated);
            boolean stopped = outcome.stopped();
            int actualEmitted = outcome.emittedCount();

            // (e) Inject all consumed target features into draft KV cache and advance pos/anchor.
            // Each emitted token (including a terminal EOS/budget/cancelled token) was produced by
            // one verify input row at [pos .. pos + actualEmitted - 1]; the final output token
            // itself has not been fed yet.
            long t3 = System.nanoTime();
            int consumedRows = stopped ? outcome.consumedFeatureRows() : vr.acceptedPositions();
            if (consumedRows > 0) {
                runInjectVerify(plan, graphs, dflash, pos, consumedRows);
                dflash.draftInjectedUpTo = pos + consumedRows;
            }
            if (!stopped) {
                pos += consumedRows;
                currentToken = emittedBatch[emittedBatch.length - 1];
            }
            long t4 = System.nanoTime();

            stats.recordRound(
                    nDraft,
                    Math.min(vr.matchedDrafts(), actualEmitted),
                    actualEmitted,
                    t1 - t0,
                    t2 - t1,
                    t4 - t3);

            if (stopped) {
                break;
            }
        }

        finishMetrics(promptSize, startNanos, decodeStartNanos, generatedTokens.size(), stats);
        return generatedTokens;
    }

    /**
     * Standalone GPU draft pass for testing/parity (assumes draft KV cache is already populated via
     * {@link #runInjectVerify} / {@link #injectFromPrefill}).
     */
    public static DraftProposal runDraft(
            TornadoVMMasterPlanBatchPrefillDecode plan,
            MuseGlimmerDFlash2Graphs graphs,
            DFlash2Workspace dflash,
            FloatTensor targetEmbTable,
            int anchorToken,
            int pos0,
            int nDraft,
            float temperature,
            SplittableRandom rng,
            int[][] candIds,
            float[][] unary,
            float[] gates,
            int dim) {
        int blockLen = nDraft + 1;
        dflash.draftInfo.set(0, pos0);
        dflash.draftInfo.set(1, blockLen);
        dflash.draftInfo.set(2, dflash.draftValidFrom);
        dflash.draftInfo.set(3, 0);

        dflash.draftLogitInfo.set(0, pos0);
        dflash.draftLogitInfo.set(1, nDraft);
        dflash.draftLogitInfo.set(2, 0);
        dflash.draftLogitInfo.set(3, 0);

        // Stage anchor embedding in row 0 and cached MASK embedding in rows [1..nDraft].
        float embScale = dflash.config.embeddingScale();
        decodeRowToFloatArray(targetEmbTable, anchorToken, dim, dflash.draftX, 0, embScale);
        float[] maskRow = dflash.cachedMaskEmbedding;
        for (int r = 1; r < blockLen; r++) {
            int off = r * dim;
            for (int j = 0; j < dim; j++) {
                dflash.draftX.set(off + j, maskRow[j]);
            }
        }

        plan.executeExtraGraph(graphs.draftIdx());

        int topK = dflash.config.selectorTopK();
        int rank = dflash.config.selectorRank();
        for (int s = 0; s < nDraft; s++) {
            int kOff = s * topK;
            for (int k = 0; k < topK; k++) {
                candIds[s][k] = dflash.draftTopKIds.get(kOff + k);
                unary[s][k] = dflash.draftTopKVals.get(kOff + k);
            }
            int gOff = s * rank;
            for (int r = 0; r < rank; r++) {
                gates[gOff + r] = dflash.draftSelectorGate.get(gOff + r);
            }
        }

        return DFlash2Selector.walk(
                anchorToken,
                nDraft,
                candIds,
                unary,
                gates,
                dflash.weights.selectorPredecessorHost,
                dflash.weights.selectorSuccessorHost,
                rank,
                temperature,
                rng,
                dflash.config.selectorSoftcapAfterCorrection(),
                dflash.config.finalLogitSoftcapping());
    }

    public static TornadoExecutionResult runTargetVerify(
            TornadoVMMasterPlanBatchPrefillDecode plan,
            MuseGlimmerDFlash2Graphs graphs,
            DFlash2Workspace dflash,
            FloatTensor targetEmbTable,
            int[] tokens,
            int activeRows,
            int pos0,
            int kvSlot,
            int dim) {
        dflash.verifyInfo.set(0, pos0);
        dflash.verifyInfo.set(1, activeRows);
        dflash.verifyInfo.set(2, kvSlot);
        dflash.verifyInfo.set(3, 0);

        for (int r = 0; r < activeRows; r++) {
            decodeRowToFloatArray(targetEmbTable, tokens[r], dim, dflash.verifyX, r * dim, 0.0f);
        }

        plan.executeExtraGraph(graphs.verifyActIdx());
        int start = graphs.verifyLayerStartIdx();
        int count = graphs.verifyLayerCount();
        for (int g = 0; g < count; g++) {
            plan.executeExtraGraph(start + g);
        }
        return plan.executeExtraGraph(graphs.verifyLogitsIdx());
    }

    public static void runInjectVerify(
            TornadoVMMasterPlanBatchPrefillDecode plan,
            MuseGlimmerDFlash2Graphs graphs,
            DFlash2Workspace dflash,
            int startPos,
            int nRows) {
        if (nRows <= 0) {
            return;
        }
        dflash.injectInfo.set(0, startPos);
        dflash.injectInfo.set(1, nRows);
        dflash.injectInfo.set(2, 0);
        dflash.injectInfo.set(3, 0);
        TornadoExecutionResult res = plan.executeExtraGraph(graphs.injectVerifyIdx());
        // Synchronize before returning so subsequent turns or slices cannot overwrite injectInfo
        // while an asynchronous HIP graph replay is still reading it.
        res.transferToHost(new DataRange(dflash.draftKeyCache).withSize(1));
    }

    private static void injectFromPrefill(
            TornadoVMMasterPlanBatchPrefillDecode plan,
            MuseGlimmerDFlash2Graphs graphs,
            DFlash2Workspace dflash,
            int startPos,
            int startRow,
            int count) {
        int step = dflash.maxBlock;
        TornadoExecutionResult lastInject = null;
        for (int off = 0; off < count; off += step) {
            if (lastInject != null) {
                // Wait for the previous slice to consume injectInfo before overwriting it on
                // asynchronous HIP graph replay (same barrier pattern as awaitBatchPrefill).
                lastInject.transferToHost(new DataRange(dflash.draftKeyCache).withSize(1));
            }
            int n = Math.min(step, count - off);
            dflash.injectInfo.set(0, startPos + off);
            dflash.injectInfo.set(1, n);
            dflash.injectInfo.set(2, 0);
            dflash.injectInfo.set(3, startRow + off);
            lastInject = plan.executeExtraGraph(graphs.injectPrefillIdx());
        }
        if (lastInject != null) {
            lastInject.transferToHost(new DataRange(dflash.draftKeyCache).withSize(1));
        }
    }

    private static float[][] readVerifyLogits(
            TornadoExecutionResult verifyRes, DFlash2Workspace dflash, int rows, int vocabSize) {
        verifyRes.transferToHost(new DataRange(dflash.verifyLogits).withSize(rows * vocabSize));
        float[][] out = new float[rows][vocabSize];
        for (int r = 0; r < rows; r++) {
            int base = r * vocabSize;
            float[] dst = out[r];
            for (int v = 0; v < vocabSize; v++) {
                dst[v] = dflash.verifyLogits.get(base + v);
            }
        }
        return out;
    }

    private static void reconcileDraftKvWindow(DFlash2Workspace dflash, int startPosition) {
        if (startPosition <= 0) {
            dflash.draftValidFrom = 0;
            dflash.draftInjectedUpTo = 0;
            return;
        }
        if (startPosition < dflash.draftValidFrom) {
            dflash.draftValidFrom = startPosition;
            dflash.draftInjectedUpTo = startPosition;
        } else if (startPosition < dflash.draftInjectedUpTo) {
            // Rewind within the retained ring capacity keeps earlier KV entries valid if they were
            // not overwritten by newer writes.
            int overwrittenUpTo = dflash.draftInjectedUpTo - dflash.draftKvCapacity;
            if (overwrittenUpTo > dflash.draftValidFrom) {
                dflash.draftValidFrom = overwrittenUpTo;
            }
            if (dflash.draftValidFrom > startPosition) {
                dflash.draftValidFrom = startPosition;
            }
            dflash.draftInjectedUpTo = startPosition;
        } else if (startPosition > dflash.draftInjectedUpTo) {
            // Gap (e.g., previous turn skipped injection): mark validFrom at startPosition so no
            // stale KV is read.
            dflash.draftValidFrom = startPosition;
            dflash.draftInjectedUpTo = startPosition;
        }
    }

    private static void ensureMaskEmbedding(
            DFlash2Workspace dflash, FloatTensor embTable, int dim) {
        if (dflash.cachedMaskEmbedding != null) {
            return;
        }
        float[] mask = new float[dim];
        int maskTok = dflash.config.maskTokenId();
        float scale = dflash.config.embeddingScale();
        int rowStart = maskTok * dim;
        for (int j = 0; j < dim; j++) {
            float v = embTable.getFloat(rowStart + j);
            mask[j] = scale != 0.0f ? v * scale : v;
        }
        dflash.cachedMaskEmbedding = mask;
    }

    private static void decodeRowToFloatArray(
            FloatTensor table, int tokenId, int dim, FloatArray dst, int dstOffset, float scale) {
        int rowStart = tokenId * dim;
        if (scale != 0.0f) {
            for (int j = 0; j < dim; j++) {
                dst.set(dstOffset + j, table.getFloat(rowStart + j) * scale);
            }
        } else {
            for (int j = 0; j < dim; j++) {
                dst.set(dstOffset + j, table.getFloat(rowStart + j));
            }
        }
    }

    public static FloatTensor wrapEmbeddingTensor(MuseGlimmerTornadoWeights weights) {
        var emb = weights.getTokenEmbeddingTable();
        return switch (emb.dataType()) {
            case Q4_K -> {
                MemorySegment seg = emb.asByteArray().getSegment();
                yield new Q4_KFloatTensor((int) (seg.byteSize() / 144 * 256), seg);
            }
            case Q8_0 -> {
                MemorySegment seg = emb.asByteArray().getSegment();
                yield new Q8_0FloatTensor((int) (seg.byteSize() / 34 * 32), seg);
            }
            case Q4_0 -> {
                MemorySegment seg = emb.asByteArray().getSegment();
                yield new Q4_0FloatTensor((int) (seg.byteSize() / 18 * 32), seg);
            }
            case Q4_1 -> {
                MemorySegment seg = emb.asByteArray().getSegment();
                yield new Q4_1FloatTensor((int) (seg.byteSize() / 20 * 32), seg);
            }
            case Q5_0 -> {
                MemorySegment seg = emb.asByteArray().getSegment();
                yield new Q5_0FloatTensor((int) (seg.byteSize() / 22 * 32), seg);
            }
            case Q5_K -> {
                MemorySegment seg = emb.asByteArray().getSegment();
                yield new Q5_KFloatTensor((int) (seg.byteSize() / 176 * 256), seg);
            }
            case Q6_K -> {
                MemorySegment seg = emb.asByteArray().getSegment();
                yield new Q6_KFloatTensor((int) (seg.byteSize() / 210 * 256), seg);
            }
            case F16 -> {
                var hf = emb.asHalfFloatArray();
                yield new org.beehive.jitllm.tensor.standard.FP16FloatTensor(
                        hf.getSize(), hf.getSegment());
            }
            case F32 -> {
                var fa = emb.asFloatArray();
                yield new org.beehive.jitllm.tensor.standard.FP32FloatTensor(
                        fa.getSize(), fa.getSegment());
            }
            default ->
                    throw new UnsupportedOperationException(
                            "Unsupported target embedding type for DFlash2: " + emb.dataType());
        };
    }

    /** Result of emitting a verified batch of tokens and updating the continuation cursor. */
    public record BatchEmitOutcome(int emittedCount, boolean stopped, int consumedFeatureRows) {}

    /**
     * Emits tokens from {@code emittedBatch} until either the batch finishes or a terminal
     * condition (EOS, token budget, or cancellation) triggers. Advances {@code cursor} for every
     * non-EOS emitted token and reports all consumed verification input rows ({@code emittedCount})
     * so draft KV injection leaves no gap on multi-turn continuation.
     */
    public static BatchEmitOutcome emitBatchAndAdvanceCursor(
            int[] emittedBatch,
            List<Integer> generatedTokens,
            int generatedTokenBudget,
            Set<Integer> stopTokens,
            GenerationCursor cursor,
            MuseGlimmer model,
            boolean echo,
            IntConsumer onTokenGenerated) {
        Consumer<String> echoSink = echo ? msg -> LOGGER.log(System.Logger.Level.DEBUG, msg) : null;
        return emitBatchAndAdvanceCursor(
                emittedBatch,
                generatedTokens,
                generatedTokenBudget,
                stopTokens,
                cursor,
                model,
                echoSink,
                onTokenGenerated);
    }

    /**
     * Emits tokens from {@code emittedBatch}, forwarding echoed token text to {@code echoSink} when
     * non-null.
     */
    public static BatchEmitOutcome emitBatchAndAdvanceCursor(
            int[] emittedBatch,
            List<Integer> generatedTokens,
            int generatedTokenBudget,
            Set<Integer> stopTokens,
            GenerationCursor cursor,
            MuseGlimmer model,
            Consumer<String> echoSink,
            IntConsumer onTokenGenerated) {
        int actualEmitted = 0;
        boolean stopped = false;
        for (int tok : emittedBatch) {
            emitToken(tok, generatedTokens, model, echoSink, onTokenGenerated);
            actualEmitted++;
            if (!isStopToken(tok, stopTokens)) {
                cursor.advance(tok);
            }
            if (shouldStop(
                    tok,
                    generatedTokens.size(),
                    generatedTokenBudget,
                    stopTokens,
                    onTokenGenerated)) {
                stopped = true;
                break;
            }
        }
        return new BatchEmitOutcome(actualEmitted, stopped, actualEmitted);
    }

    private static void emitToken(
            int token,
            List<Integer> generatedTokens,
            MuseGlimmer model,
            Consumer<String> echoSink,
            IntConsumer onTokenGenerated) {
        if (echoSink != null) {
            echoSink.accept(
                    Tokenizer.replaceControlCharacters(model.tokenizer().decode(List.of(token))));
        }
        generatedTokens.add(token);
        if (onTokenGenerated != null) {
            onTokenGenerated.accept(token);
        }
    }

    private static boolean isStopToken(int token, Set<Integer> stopTokens) {
        return !IGNORE_EOS && stopTokens.contains(token);
    }

    private static boolean shouldStop(
            int token,
            int generatedCount,
            int generatedTokenBudget,
            Set<Integer> stopTokens,
            IntConsumer onTokenGenerated) {
        if (isStopToken(token, stopTokens)) {
            return true;
        }
        boolean cancelled = isCancelled(onTokenGenerated);
        return cancelled || generatedCount >= generatedTokenBudget;
    }

    private static boolean isCancelled(IntConsumer onTokenGenerated) {
        return onTokenGenerated instanceof CancellableTokenConsumer c && c.cancellationRequested();
    }

    private static int sampleCategorical(float[] probs, SplittableRandom rng) {
        double r = rng.nextDouble();
        double cdf = 0.0;
        int lastPositive = 0;
        for (int i = 0; i < probs.length; i++) {
            float p = probs[i];
            if (p > 0.0f) {
                lastPositive = i;
                cdf += p;
                if (r < cdf) {
                    return i;
                }
            }
        }
        return lastPositive;
    }

    private static void finishMetrics(
            int promptSize,
            long startNanos,
            long decodeStartNanos,
            int generatedCount,
            DFlash2Stats stats) {
        long endNanos = System.nanoTime();
        RunMetrics.setInferenceMetrics(
                promptSize,
                decodeStartNanos - startNanos,
                generatedCount,
                endNanos - decodeStartNanos,
                endNanos - startNanos);
        RunMetrics.setHasPrefillPhase(true);
        lastStats = stats;
        if (stats.rounds() > 0 && DFlash2Configuration.statsEnabled()) {
            LOGGER.log(System.Logger.Level.INFO, stats.summary());
        }
    }
}

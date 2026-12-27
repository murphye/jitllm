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

import java.lang.foreign.MemorySegment;
import java.lang.ref.ReferenceQueue;
import java.lang.ref.WeakReference;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Set;
import java.util.SplittableRandom;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Consumer;
import java.util.function.IntConsumer;
import org.beehive.jitllm.auxiliary.RunMetrics;
import org.beehive.jitllm.backend.tornado.Qwen4ExpDeviceStaging;
import org.beehive.jitllm.backend.tornado.TornadoBatchPrefillPass;
import org.beehive.jitllm.backend.tornado.TornadoVMMasterPlanBatchPrefillDecode;
import org.beehive.jitllm.inference.CancellableTokenConsumer;
import org.beehive.jitllm.inference.GenerationCursor;
import org.beehive.jitllm.inference.PromptIngestion;
import org.beehive.jitllm.inference.sampler.Sampler;
import org.beehive.jitllm.inference.speculative.DraftProposal;
import org.beehive.jitllm.inference.speculative.SpeculativeDecoder;
import org.beehive.jitllm.inference.speculative.SpeculativeVerifier;
import org.beehive.jitllm.inference.speculative.mtp.MtpOptions;
import org.beehive.jitllm.inference.speculative.mtp.MtpStats;
import org.beehive.jitllm.inference.state.Qwen4ExpState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen4exp.Qwen4Exp;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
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
 * Orchestrates native GPU Multi-Token Prediction ({@code blk.<trunk>.nextn.*}) speculative decoding
 * for {@code qwen4exp} over {@link TornadoVMMasterPlanBatchPrefillDecode} with O(1) on-device
 * recurrent-state rollback ({@code convState}, {@code deltaState}, {@code pleHistory}, {@code
 * indexRing}).
 */
public final class Qwen4ExpMtpRunner {

    private static final System.Logger LOGGER = System.getLogger(Qwen4ExpMtpRunner.class.getName());

    private static final boolean IGNORE_EOS = Boolean.getBoolean("jitllm.bench.ignoreEos");

    private static volatile MtpStats lastStats;

    /**
     * Retains one {@link SplittableRandom} stream per {@link Sampler} object identity (not record
     * equality) so multi-turn callers reusing a {@link Sampler.TemperatureTopPSampler} keep
     * advancing its RNG stream across turns while distinct equal records stay isolated.
     */
    private static final ReferenceQueue<Sampler> SAMPLER_QUEUE = new ReferenceQueue<>();

    private static final ConcurrentHashMap<IdentityWeakKey, SplittableRandom> SAMPLER_RNGS =
            new ConcurrentHashMap<>();

    private static final class IdentityWeakKey extends WeakReference<Sampler> {
        private final int identityHash;

        IdentityWeakKey(Sampler referent, ReferenceQueue<Sampler> queue) {
            super(referent, queue);
            this.identityHash = System.identityHashCode(referent);
        }

        @Override
        public int hashCode() {
            return identityHash;
        }

        @Override
        public boolean equals(Object other) {
            if (this == other) {
                return true;
            }
            if (!(other instanceof IdentityWeakKey that)) {
                return false;
            }
            Sampler self = get();
            return self != null && self == that.get();
        }
    }

    private Qwen4ExpMtpRunner() {}

    /**
     * Returns the persistent {@link SplittableRandom} stream associated with {@code sampler} by
     * object identity so multi-turn callers reusing one {@link Sampler.TemperatureTopPSampler} keep
     * advancing its RNG state across turns while distinct equal sampler records stay isolated.
     */
    public static SplittableRandom rngFor(Sampler.TemperatureTopPSampler sampler) {
        IdentityWeakKey stale;
        while ((stale = (IdentityWeakKey) SAMPLER_QUEUE.poll()) != null) {
            SAMPLER_RNGS.remove(stale);
        }
        IdentityWeakKey lookup = new IdentityWeakKey(sampler, null);
        SplittableRandom existing = SAMPLER_RNGS.get(lookup);
        if (existing != null) {
            return existing;
        }
        IdentityWeakKey tracked = new IdentityWeakKey(sampler, SAMPLER_QUEUE);
        SplittableRandom created = new SplittableRandom(sampler.seed());
        SplittableRandom raced = SAMPLER_RNGS.putIfAbsent(tracked, created);
        return raced != null ? raced : created;
    }

    /** Snapshot of the most recent MTP generation's stats (for diagnostics and tests). */
    public static MtpStats lastStats() {
        return lastStats;
    }

    public static void clearLastStats() {
        lastStats = null;
    }

    /**
     * Lossless sampler support contract matching {@link SpeculativeDecoder#supportsSampler}: greedy
     * argmax under both {@code HOST} and {@code DEVICE} residency, and plain temperature/top-p
     * sampling under {@code HOST} residency.
     */
    public static boolean supportsSampler(
            Sampler sampler, ExecutionPolicy.SamplingResidency samplingResidency) {
        if (sampler == Sampler.TENSOR_ARGMAX) {
            return true;
        }
        return samplingResidency == ExecutionPolicy.SamplingResidency.HOST
                && sampler instanceof Sampler.TemperatureTopPSampler;
    }

    public static SpeculativeDecoder decoderFor(
            TornadoVMMasterPlanBatchPrefillDecode plan,
            Qwen4ExpMtpGraphs graphs,
            Qwen4ExpMtpWorkspace mtp) {
        return new SpeculativeDecoder() {
            @Override
            public boolean supportsSampler(
                    Sampler sampler, ExecutionPolicy.SamplingResidency samplingResidency) {
                return Qwen4ExpMtpRunner.supportsSampler(sampler, samplingResidency);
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
                        true);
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
                    IntConsumer onTokenGenerated,
                    boolean promptChargedInFull) {
                return Qwen4ExpMtpRunner.generate(
                        (Qwen4Exp) model,
                        (Qwen4ExpState) state,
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
                        mtp,
                        promptChargedInFull);
            }
        };
    }

    static List<Integer> generate(
            Qwen4Exp model,
            Qwen4ExpState state,
            GenerationCursor cursor,
            int startPosition,
            List<Integer> promptTokens,
            Set<Integer> stopTokens,
            int maxTokens,
            Sampler sampler,
            Consumer<String> echoSink,
            IntConsumer onTokenGenerated,
            TornadoVMMasterPlanBatchPrefillDecode plan,
            Qwen4ExpMtpGraphs graphs,
            Qwen4ExpMtpWorkspace mtp) {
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
                graphs,
                mtp,
                true);
    }

    static List<Integer> generate(
            Qwen4Exp model,
            Qwen4ExpState state,
            GenerationCursor cursor,
            int startPosition,
            List<Integer> promptTokens,
            Set<Integer> stopTokens,
            int maxTokens,
            Sampler sampler,
            Consumer<String> echoSink,
            IntConsumer onTokenGenerated,
            TornadoVMMasterPlanBatchPrefillDecode plan,
            Qwen4ExpMtpGraphs graphs,
            Qwen4ExpMtpWorkspace mtp,
            boolean promptChargedInFull) {
        long startNanos = System.nanoTime();
        Qwen35Configuration cfg = (Qwen35Configuration) model.configuration();
        Qwen4ExpHyperparameters hp = model.hyperparameters();
        Qwen4ExpTornadoWeights weights = (Qwen4ExpTornadoWeights) model.weights();

        int actualMaxTokens =
                (maxTokens < 0 || cfg.contextLength() < maxTokens)
                        ? cfg.contextLength()
                        : maxTokens;
        int batchSize = state.executionPolicy().prefillBatchSize();
        int promptSize = promptTokens.size();
        int generatedTokenBudget =
                promptChargedInFull
                        ? Math.max(0, actualMaxTokens - startPosition - promptSize)
                        : Integer.MAX_VALUE;

        List<Integer> generatedTokens = new ArrayList<>();
        PromptIngestion ingestion = PromptIngestion.of(cursor.seed(), promptTokens, startPosition);
        int currentToken = ingestion.firstToken();
        int pos = startPosition;

        if (startPosition <= 0) {
            state.resetKvWriteEnd();
            mtp.resetSequenceState();
        }
        lastStats = null;

        FloatTensor embTable = wrapEmbeddingTensor(weights);
        int dim = cfg.dim();
        int vocabSize = cfg.vocabularySize();

        // ── 1. Batched trunk prefill + lightweight blk.40 KV-cache population ──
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
        int finalPromptToken = promptSize > 0 ? promptTokens.get(promptSize - 1) : currentToken;

        // Multi-turn continuation: verify blk.40 draft KV/indexer history is contiguous with
        // startPosition. If a prior turn bypassed MTP (e.g. an unsupported sampler fallback),
        // mtpKvFilledUpTo will trail startPosition - 1; keep speculation disabled for this
        // continuation rather than letting blk.40 attend to stale or uninitialized KV rows.
        boolean draftCacheValid;
        if (startPosition <= 0) {
            draftCacheValid = true;
        } else if (mtp.hasPendingHcResidual
                && mtp.pendingHcPos == startPosition - 1
                && mtp.mtpKvFilledUpTo == startPosition - 1) {
            int firstInputTok = prefillTokenCount > 0 ? prefillSeq[0] : finalPromptToken;
            decodeRowToFloatArray(embTable, firstInputTok, dim, mtp.mtpEmbed, 0);
            mtp.kvUpdateInfo.set(0, startPosition - 1);
            mtp.kvUpdateInfo.set(1, 1);
            mtp.kvUpdateInfo.set(2, 0);
            mtp.kvUpdateInfo.set(3, 0);
            syncMtpKv(plan.executeExtraGraph(graphs.kvUpdateIdx()), mtp);
            mtp.mtpKvFilledUpTo = startPosition;
            draftCacheValid = true;
        } else if (mtp.mtpKvFilledUpTo == startPosition) {
            draftCacheValid = true;
        } else {
            draftCacheValid = false;
            mtp.hasPendingHcResidual = false;
            mtp.pendingHcPos = -1;
            LOGGER.log(
                    System.Logger.Level.DEBUG,
                    "qwen4exp MTP draft cache trails startPosition ({0} vs {1}, e.g. after"
                            + " sampler fallback); disabling speculation until sequence reset",
                    mtp.mtpKvFilledUpTo,
                    startPosition);
        }

        int prefillCount = Math.max(0, Math.min(prefillTokenCount, actualMaxTokens - pos));
        for (int off = 0; off < prefillCount; off += batchSize) {
            int size = Math.min(batchSize, prefillCount - off);
            int chunkStartPos = pos + off;
            int[] chunk = Arrays.copyOfRange(prefillSeq, off, off + size);
            TornadoBatchPrefillPass.batchPrefill(model, state, chunk, chunkStartPos, size, plan);
            plan.awaitBatchPrefill();

            if (draftCacheValid) {
                // Populate blk.40 KV cache for [chunkStartPos .. chunkStartPos + size - 1] in tiny
                // maxVerifyRows slices directly from wrapHcResidualBatch (zero host HC transfer).
                for (int r = 0; r < size; r += mtp.maxVerifyRows) {
                    int cnt = Math.min(mtp.maxVerifyRows, size - r);
                    mtp.copyHcInfo.set(0, r);
                    mtp.copyHcInfo.set(1, cnt);
                    plan.executeExtraGraph(graphs.copyPrefillHcIdx());

                    for (int k = 0; k < cnt; k++) {
                        int seqIdx = off + r + k;
                        int nextTok =
                                seqIdx + 1 < prefillTokenCount
                                        ? prefillSeq[seqIdx + 1]
                                        : finalPromptToken;
                        decodeRowToFloatArray(embTable, nextTok, dim, mtp.mtpEmbed, k * dim);
                    }
                    mtp.kvUpdateInfo.set(0, chunkStartPos + r);
                    mtp.kvUpdateInfo.set(1, cnt);
                    mtp.kvUpdateInfo.set(2, 0);
                    mtp.kvUpdateInfo.set(3, 0);
                    // Wait for both copyPrefillHc and kvUpdate to consume copyHcInfo /
                    // kvUpdateInfo / mtpEmbed before the next slice overwrites host staging.
                    syncMtpKv(plan.executeExtraGraph(graphs.kvUpdateIdx()), mtp);
                }
                mtp.mtpKvFilledUpTo = chunkStartPos + size;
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

        currentToken = finalPromptToken;
        pos = startPosition + prefillCount;
        cursor.advance(currentToken);

        long decodeStartNanos = System.nanoTime();
        MtpStats stats = new MtpStats();

        boolean greedy = sampler == Sampler.TENSOR_ARGMAX;
        float temperature = 0.0f;
        float topP = 0.0f;
        SplittableRandom rng = null;
        if (!greedy) {
            Sampler.TemperatureTopPSampler ts = (Sampler.TemperatureTopPSampler) sampler;
            temperature = ts.temperature();
            topP = ts.topP();
            rng = rngFor(ts);
        }

        // ── 2. First generated token via 1-row target verify (captures hcResidual at pos) ──
        if (pos < actualMaxTokens && generatedTokens.size() < generatedTokenBudget) {
            int[] singleTok = {currentToken};
            TornadoExecutionResult res =
                    runTargetVerify(
                            plan, graphs, mtp, state, weights, hp, embTable, singleTok, 1, pos);
            state.recordKvWriteEnd(pos + 1);

            int firstGen;
            if (greedy) {
                firstGen = mtp.verifyArgmax.get(0);
            } else {
                float[][] logits = readVerifyLogits(res, mtp, 1, vocabSize);
                float[] probs = new float[vocabSize];
                SpeculativeVerifier.computeTargetProbs(logits[0], temperature, topP, probs);
                firstGen = sampleCategorical(probs, rng);
            }

            if (draftCacheValid) {
                // Copy verifyHcResidual[0] -> mtpHIn[0] to seed draft step 0 (or next turn).
                mtp.copyHcInfo.set(0, 0);
                mtp.copyHcInfo.set(1, 1);
                syncMtpHIn(plan.executeExtraGraph(graphs.copyVerifyHcIdx()), mtp);
                mtp.hasPendingHcResidual = true;
                mtp.pendingHcPos = pos;
            }

            EmitOutcome firstOut =
                    emitTokens(
                            new int[] {firstGen},
                            generatedTokens,
                            generatedTokenBudget,
                            stopTokens,
                            cursor,
                            model,
                            echoSink,
                            onTokenGenerated);
            pos++;
            if (firstOut.stopped()) {
                finishMetrics(
                        promptSize, startNanos, decodeStartNanos, generatedTokens.size(), stats);
                return generatedTokens;
            }
            currentToken = firstGen;
        }

        // ── 3. Native GPU MTP draft -> parallel target verify -> rollback/catch-up loop ──
        int[] verifyTokens = new int[mtp.maxVerifyRows];
        float[] draftProbsBuf = greedy ? null : new float[vocabSize];
        float[] draftLogitsHost = greedy ? null : new float[vocabSize];

        while (pos < actualMaxTokens && generatedTokens.size() < generatedTokenBudget) {
            int remainingCtx = actualMaxTokens - pos;
            int remainingBudget = generatedTokenBudget - generatedTokens.size();
            int remaining = Math.min(remainingCtx, remainingBudget);
            int nDraft = draftCacheValid ? Math.min(mtp.draftTokens, remaining - 1) : 0;

            if (nDraft <= 0) {
                verifyTokens[0] = currentToken;
                TornadoExecutionResult res =
                        runTargetVerify(
                                plan,
                                graphs,
                                mtp,
                                state,
                                weights,
                                hp,
                                embTable,
                                verifyTokens,
                                1,
                                pos);
                state.recordKvWriteEnd(pos + 1);
                int lastTok;
                if (greedy) {
                    lastTok = mtp.verifyArgmax.get(0);
                } else {
                    float[][] logits = readVerifyLogits(res, mtp, 1, vocabSize);
                    SpeculativeVerifier.computeTargetProbs(
                            logits[0], temperature, topP, draftProbsBuf);
                    lastTok = sampleCategorical(draftProbsBuf, rng);
                }
                if (draftCacheValid) {
                    // Flush the pending pos - 1 row into blk.40 KV (and indexer) before overwriting
                    // mtpHIn[0] with verifyHcResidual[0] at pos so multi-turn continuations have no
                    // gap when a turn ends on a 1-token tail step.
                    if (mtp.hasPendingHcResidual && mtp.pendingHcPos == pos - 1) {
                        decodeRowToFloatArray(embTable, currentToken, dim, mtp.mtpEmbed, 0);
                        mtp.kvUpdateInfo.set(0, pos - 1);
                        mtp.kvUpdateInfo.set(1, 1);
                        mtp.kvUpdateInfo.set(2, 0);
                        mtp.kvUpdateInfo.set(3, 0);
                        syncMtpKv(plan.executeExtraGraph(graphs.kvUpdateIdx()), mtp);
                        mtp.mtpKvFilledUpTo = pos;
                    }
                    mtp.copyHcInfo.set(0, 0);
                    mtp.copyHcInfo.set(1, 1);
                    syncMtpHIn(plan.executeExtraGraph(graphs.copyVerifyHcIdx()), mtp);
                    mtp.hasPendingHcResidual = true;
                    mtp.pendingHcPos = pos;
                }
                EmitOutcome singleOut =
                        emitTokens(
                                new int[] {lastTok},
                                generatedTokens,
                                generatedTokenBudget,
                                stopTokens,
                                cursor,
                                model,
                                echoSink,
                                onTokenGenerated);
                pos++;
                if (singleOut.stopped()) {
                    break;
                }
                currentToken = lastTok;
                continue;
            }

            // (a) Autoregressive GPU MTP draft of nDraft tokens via blk.40.
            long t0 = System.nanoTime();
            int[] drafted = new int[nDraft];
            int[][] candIds = greedy ? null : new int[nDraft][];
            float[][] candProbs = greedy ? null : new float[nDraft][];

            for (int j = 0; j < nDraft; j++) {
                int tokForMtp = (j == 0) ? currentToken : drafted[j - 1];
                int mtpPos = (pos - 1) + j;
                decodeRowToFloatArray(embTable, tokForMtp, dim, mtp.mtpEmbed, 0);
                mtp.draftInfo.set(0, mtpPos);
                mtp.draftInfo.set(1, 1);
                // draftStep == 0 is the committed anchor (updates committed blk.40 indexer ring);
                // draftStep > 0 is speculative and updates only the draft scratch ring.
                mtp.draftInfo.set(2, j);
                mtp.draftInfo.set(3, 0);
                TornadoExecutionResult draftRes = plan.executeExtraGraph(graphs.draftIdx());

                if (greedy) {
                    drafted[j] = mtp.mtpArgmax.get(0);
                } else {
                    draftRes.transferToHost(new DataRange(mtp.mtpLogits).withSize(vocabSize));
                    for (int v = 0; v < vocabSize; v++) {
                        draftLogitsHost[v] = mtp.mtpLogits.get(v);
                    }
                    SpeculativeVerifier.computeTargetProbs(
                            draftLogitsHost, temperature, topP, draftProbsBuf);
                    drafted[j] = sampleCategorical(draftProbsBuf, rng);
                    SparseProbs sp = packNonZeroProbs(draftProbsBuf);
                    candIds[j] = sp.ids();
                    candProbs[j] = sp.probs();
                }

                if (j + 1 < nDraft) {
                    plan.executeExtraGraph(graphs.chainHcIdx());
                }
            }
            long t1 = System.nanoTime();

            // (b) Parallel target verification of [currentToken, drafted[0..nDraft-1]].
            int verifyLen = nDraft + 1;
            verifyTokens[0] = currentToken;
            System.arraycopy(drafted, 0, verifyTokens, 1, nDraft);

            TornadoExecutionResult verifyRes =
                    runTargetVerify(
                            plan,
                            graphs,
                            mtp,
                            state,
                            weights,
                            hp,
                            embTable,
                            verifyTokens,
                            verifyLen,
                            pos);
            long t2 = System.nanoTime();

            // (c) Lossless verification (greedy exact match or Leviathan rejection sampling).
            SpeculativeVerifier.VerificationResult vr;
            if (greedy) {
                int[] targetArgmax = new int[verifyLen];
                for (int r = 0; r < verifyLen; r++) {
                    targetArgmax[r] = mtp.verifyArgmax.get(r);
                }
                vr = SpeculativeVerifier.verifyGreedy(drafted, targetArgmax);
            } else {
                DraftProposal proposal = new DraftProposal(drafted, candIds, candProbs);
                float[][] logitsRows = readVerifyLogits(verifyRes, mtp, verifyLen, vocabSize);
                vr =
                        SpeculativeVerifier.verifyStochastic(
                                proposal, logitsRows, temperature, topP, rng);
            }

            // (d) Deliver accepted tokens sequentially.
            EmitOutcome outcome =
                    emitTokens(
                            vr.emittedTokens(),
                            generatedTokens,
                            generatedTokenBudget,
                            stopTokens,
                            cursor,
                            model,
                            echoSink,
                            onTokenGenerated);
            int committedRows = outcome.emittedCount();

            // (e) O(1) GPU rollback of recurrent state whenever committedRows < verifyLen,
            // pipelined asynchronously with NextN KV catch-up and drained by syncMtpHIn below.
            long t3 = System.nanoTime();
            boolean rolledBack = false;
            if (committedRows > 0 && committedRows < verifyLen) {
                mtp.checkpoints.setRollbackSlot(committedRows - 1);
                plan.executeExtraGraph(graphs.rollbackIdx());
                rolledBack = true;
            }

            // (f) Keep blk.40 KV cache 100% exact on accepted positions + seed next mtpHIn[0].
            if (committedRows > 1) {
                int catchupRows = committedRows - 1;
                mtp.copyHcInfo.set(0, 0);
                mtp.copyHcInfo.set(1, catchupRows);
                plan.executeExtraGraph(graphs.copyVerifyHcIdx());
                for (int k = 0; k < catchupRows; k++) {
                    decodeRowToFloatArray(
                            embTable, vr.emittedTokens()[k], dim, mtp.mtpEmbed, k * dim);
                }
                mtp.kvUpdateInfo.set(0, pos);
                mtp.kvUpdateInfo.set(1, catchupRows);
                mtp.kvUpdateInfo.set(2, 0);
                mtp.kvUpdateInfo.set(3, 0);
                // Sync before reusing copyHcInfo / mtpEmbed in the subsequent copyVerifyHc or
                // draft call.
                syncMtpKv(plan.executeExtraGraph(graphs.kvUpdateIdx()), mtp);
            }
            if (committedRows > 0) {
                mtp.mtpKvFilledUpTo = pos + committedRows - 1;
                mtp.copyHcInfo.set(0, committedRows - 1);
                mtp.copyHcInfo.set(1, 1);
                syncMtpHIn(plan.executeExtraGraph(graphs.copyVerifyHcIdx()), mtp);
                mtp.hasPendingHcResidual = true;
                mtp.pendingHcPos = pos + committedRows - 1;
                // qwen4exp uses linear (non-ring) full-attention KV caches and step (e) rolled all
                // recurrent buffers back to the exact committed boundary, so record pos +
                // committedRows to preserve multi-turn prefix reuse after EOS/max-token rollback.
                state.recordKvWriteEnd(pos + committedRows);
            } else {
                // Nothing committed and rollback did not run: recurrent state advanced across
                // verifyLen, so record the full speculative range to force reset on next turn.
                state.recordKvWriteEnd(pos + verifyLen);
            }
            long t4 = System.nanoTime();

            int acceptedDrafts = Math.min(vr.matchedDrafts(), committedRows);
            stats.recordRound(
                    nDraft, acceptedDrafts, committedRows, rolledBack, t1 - t0, t2 - t1, t4 - t3);

            pos += committedRows;
            if (outcome.stopped()) {
                break;
            }
            currentToken = vr.emittedTokens()[committedRows - 1];
        }

        finishMetrics(promptSize, startNanos, decodeStartNanos, generatedTokens.size(), stats);
        return generatedTokens;
    }

    /**
     * Runs small-batch parallel target verification for {@code activeRows} tokens at {@code pos0}.
     */
    public static TornadoExecutionResult runTargetVerify(
            TornadoVMMasterPlanBatchPrefillDecode plan,
            Qwen4ExpMtpGraphs graphs,
            Qwen4ExpMtpWorkspace mtp,
            Qwen4ExpState state,
            Qwen4ExpTornadoWeights weights,
            Qwen4ExpHyperparameters hp,
            FloatTensor embTable,
            int[] tokens,
            int activeRows,
            int pos0) {
        int dim = mtp.dim;
        for (int r = 0; r < activeRows; r++) {
            state.tokenHistory[pos0 + r] = tokens[r];
            decodeRowToFloatArray(embTable, tokens[r], dim, mtp.verifyX, r * dim);
        }
        if (hp.hasPle() && weights.ple != null) {
            Qwen4ExpDeviceStaging.gatherBatch(
                    state, weights.ple, hp, tokens, pos0, activeRows, mtp.verifyPleEmbedding);
        }
        if (state.workspace.wrapIndexDenseRows != null) {
            int dense = Math.max(0, Math.min(activeRows, hp.indexerTopK() - pos0));
            state.workspace.wrapIndexDenseRows.set(0, pos0);
            state.workspace.wrapIndexDenseRows.set(1, dense);
            state.workspace.wrapIndexDenseRows.set(2, state.kvSlot);
        }
        mtp.verifyInfo.set(0, pos0);
        mtp.verifyInfo.set(1, activeRows);
        mtp.verifyInfo.set(2, state.kvSlot);
        mtp.verifyInfo.set(3, mtp.draftTokens);

        int start = graphs.verifyGroupStartIdx();
        int count = graphs.verifyGroupCount();
        for (int g = 0; g < count; g++) {
            plan.executeExtraGraph(start + g);
        }
        return plan.executeExtraGraph(graphs.verifyLogitsIdx());
    }

    private static float[][] readVerifyLogits(
            TornadoExecutionResult res, Qwen4ExpMtpWorkspace mtp, int activeRows, int vocabSize) {
        res.transferToHost(new DataRange(mtp.verifyLogits).withSize(activeRows * vocabSize));
        float[][] out = new float[activeRows][vocabSize];
        for (int r = 0; r < activeRows; r++) {
            int off = r * vocabSize;
            for (int v = 0; v < vocabSize; v++) {
                out[r][v] = mtp.verifyLogits.get(off + v);
            }
        }
        return out;
    }

    private record EmitOutcome(int emittedCount, boolean stopped) {}

    private static EmitOutcome emitTokens(
            int[] batch,
            List<Integer> generatedTokens,
            int budget,
            Set<Integer> stopTokens,
            GenerationCursor cursor,
            Model model,
            Consumer<String> echoSink,
            IntConsumer onTokenGenerated) {
        int emitted = 0;
        for (int tok : batch) {
            if (generatedTokens.size() >= budget) {
                return new EmitOutcome(emitted, true);
            }
            generatedTokens.add(tok);
            emitted++;
            boolean isStop = !IGNORE_EOS && stopTokens.contains(tok);
            if (!isStop) {
                cursor.advance(tok);
            }
            if (echoSink != null) {
                echoSink.accept(
                        Tokenizer.replaceControlCharacters(model.tokenizer().decode(List.of(tok))));
            }
            if (onTokenGenerated != null) {
                onTokenGenerated.accept(tok);
            }
            if (isStop) {
                return new EmitOutcome(emitted, true);
            }
            if (onTokenGenerated instanceof CancellableTokenConsumer c
                    && c.cancellationRequested()) {
                return new EmitOutcome(emitted, true);
            }
        }
        return new EmitOutcome(emitted, generatedTokens.size() >= budget);
    }

    private static void finishMetrics(
            int promptSize,
            long startNanos,
            long decodeStartNanos,
            int generatedCount,
            MtpStats stats) {
        long endNanos = System.nanoTime();
        RunMetrics.setInferenceMetrics(
                promptSize,
                decodeStartNanos - startNanos,
                generatedCount,
                endNanos - decodeStartNanos,
                endNanos - startNanos);
        RunMetrics.setHasPrefillPhase(true);
        lastStats = stats;
        if (MtpOptions.statsEnabled()) {
            LOGGER.log(System.Logger.Level.INFO, "{0}", stats.summary());
        }
    }

    private record SparseProbs(int[] ids, float[] probs) {}

    private static SparseProbs packNonZeroProbs(float[] probs) {
        int count = 0;
        for (float p : probs) {
            if (p > 0.0f) {
                count++;
            }
        }
        int[] ids = new int[count];
        float[] vals = new float[count];
        int k = 0;
        for (int i = 0; i < probs.length; i++) {
            if (probs[i] > 0.0f) {
                ids[k] = i;
                vals[k] = probs[i];
                k++;
            }
        }
        return new SparseProbs(ids, vals);
    }

    /** Waits for {@code kvUpdateIdx} (and any preceding stream copy) to finish consuming inputs. */
    static void syncMtpKv(TornadoExecutionResult res, Qwen4ExpMtpWorkspace mtp) {
        if (res != null) {
            res.transferToHost(new DataRange(mtp.mtpKeyCache).withSize(1));
        }
    }

    /** Waits for {@code copyVerifyHcIdx} to finish consuming {@code copyHcInfo}. */
    static void syncMtpHIn(TornadoExecutionResult res, Qwen4ExpMtpWorkspace mtp) {
        if (res != null) {
            res.transferToHost(new DataRange(mtp.mtpHIn).withSize(1));
        }
    }

    public static int sampleCategorical(float[] probs, SplittableRandom rng) {
        double total = 0.0;
        int lastPositive = 0;
        for (int i = 0; i < probs.length; i++) {
            float p = probs[i];
            if (p > 0.0f) {
                total += p;
                lastPositive = i;
            }
        }
        if (total <= 0.0) {
            return 0;
        }
        double u = rng.nextDouble() * total;
        double cdf = 0.0;
        for (int i = 0; i < probs.length; i++) {
            float p = probs[i];
            if (p > 0.0f) {
                cdf += p;
                if (u < cdf) {
                    return i;
                }
            }
        }
        return lastPositive;
    }

    /**
     * Wraps the model's quantized or FP16 token embedding table for fast single-row host lookup.
     */
    public static FloatTensor wrapEmbeddingTensor(Qwen4ExpTornadoWeights weights) {
        var emb = weights.tokenEmbeddingTable;
        return switch (emb.dataType()) {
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
            case Q4_K -> {
                MemorySegment seg = emb.asByteArray().getSegment();
                yield new Q4_KFloatTensor((int) (seg.byteSize() / 144 * 256), seg);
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
                            "Unsupported qwen4exp MTP token_embd type: " + emb.dataType());
        };
    }

    public static void decodeRowToFloatArray(
            FloatTensor embTable, int tokenId, int dim, FloatArray dst, int dstOffset) {
        int srcOff = tokenId * dim;
        for (int i = 0; i < dim; i++) {
            dst.set(dstOffset + i, embTable.getFloat(srcOff + i));
        }
    }
}

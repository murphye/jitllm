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

import java.util.List;
import java.util.Set;
import java.util.function.Consumer;
import java.util.function.IntConsumer;
import org.beehive.jitllm.inference.GenerationCursor;
import org.beehive.jitllm.inference.sampler.Sampler;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;

/**
 * Model- and drafter-neutral speculative decoding runner invoked by {@code TokenGenerationLoop}
 * when a batched execution plan carries an active speculative extension.
 */
public interface SpeculativeDecoder {

    /**
     * Whether this speculative decoder can verify {@code sampler} losslessly under {@code
     * samplingResidency}. When {@code false}, {@code TokenGenerationLoop} falls back cleanly to
     * standard single-token decode.
     */
    boolean supportsSampler(Sampler sampler, ExecutionPolicy.SamplingResidency samplingResidency);

    /**
     * Runs prompt ingestion followed by speculative draft-and-verify decoding until {@code
     * stopTokens}, {@code maxTokens}, cancellation, or context exhaustion.
     *
     * @param model target model
     * @param state session execution state (updated with {@link State#recordKvWriteEnd(int)} for
     *     any speculative lookahead written into the target KV cache)
     * @param cursor sequence seed cursor
     * @param startPosition starting sequence position for this turn
     * @param promptTokens prompt token IDs to ingest
     * @param stopTokens terminal stop token IDs
     * @param maxTokens total context/token bound matching {@code TokenGenerationLoop}
     * @param sampler caller's sampler (verified by {@link #supportsSampler})
     * @param echoSink optional prompt-echo text consumer, or {@code null}
     * @param onTokenGenerated optional per-token streaming callback (may implement {@code
     *     CancellableTokenConsumer}), or {@code null}
     * @return generated token IDs (including any terminal stop token, matching standard decode)
     */
    List<Integer> generate(
            Model model,
            State state,
            GenerationCursor cursor,
            int startPosition,
            List<Integer> promptTokens,
            Set<Integer> stopTokens,
            int maxTokens,
            Sampler sampler,
            Consumer<String> echoSink,
            IntConsumer onTokenGenerated);

    /**
     * Overload preserving the caller's prompt-accounting mode ({@code promptChargedInFull}) from
     * {@code TokenGenerationLoop.generateWithPrefill}: when {@code false}, only prefilled positions
     * count against {@code maxTokens} (matching the non-speculative batched path).
     */
    default List<Integer> generate(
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
                onTokenGenerated);
    }
}

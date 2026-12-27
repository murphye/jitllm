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
package org.beehive.jitllm.backend.tornado.speculative;

import java.util.List;
import java.util.function.IntFunction;
import org.beehive.jitllm.backend.tornado.TornadoVMMasterPlanBatchPrefillDecode;
import org.beehive.jitllm.inference.speculative.SpeculativeDecoder;
import org.beehive.jitllm.inference.state.State;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;

/**
 * Backend plan extension that appends speculative decoding graphs (drafter forward, feature
 * injection, parallel target verification) onto a {@code BatchPrefillDecodeForwardPlan}.
 */
public interface SpeculativePlanExtension {

    /**
     * Builds the extension's task graphs and registers their worker grids on {@code scheduler}.
     *
     * @param scheduler shared grid scheduler for the enclosing plan
     * @param relativeStartIndex index of the first extension graph within the inference list
     * @return immutable task graphs to append after the core prefill, decode, logits, and reset
     *     graphs
     */
    List<ImmutableTaskGraph> buildGraphs(GridScheduler scheduler, int relativeStartIndex);

    /**
     * Returns an extension view whose graph indices are shifted to start at {@code baseGraphIndex}
     * (after any leading weight-prepacking graphs have been prepended).
     */
    SpeculativePlanExtension withBaseGraphIndex(int baseGraphIndex);

    /**
     * Warms up the extension's appended graphs once at plan startup (uploading weights, compiling
     * kernels, and optionally capturing CUDA/HIP graphs), then resets per-sequence drafter state so
     * warmup leaves no stale cache entries.
     */
    void warmUp(
            State state,
            IntFunction<TornadoExecutionResult> graphExecutor,
            boolean captureCudaGraphs);

    /** Creates the {@link SpeculativeDecoder} bound to {@code plan}. */
    SpeculativeDecoder createDecoder(TornadoVMMasterPlanBatchPrefillDecode plan);
}

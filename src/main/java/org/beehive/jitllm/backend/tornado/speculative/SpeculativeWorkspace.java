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

import java.util.Optional;

/**
 * Backend-neutral handle held by {@code TornadoWorkspace#speculative} for an active speculative
 * decoding extension.
 */
public interface SpeculativeWorkspace {

    /** Resets per-sequence drafter state (KV tracking, ring buffers, etc.) on sequence reset. */
    void resetSequenceState();

    /**
     * Optional hidden-state feature tap sink wired into batched prefill layers during plan
     * construction.
     */
    default Optional<FeatureTapSink> featureTap() {
        return Optional.empty();
    }
}

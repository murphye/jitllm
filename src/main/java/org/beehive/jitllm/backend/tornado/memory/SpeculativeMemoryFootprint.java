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
package org.beehive.jitllm.backend.tornado.memory;

/**
 * Metadata-only device memory footprint for an optional speculative drafter attached to a plan,
 * reported per plan copy in {@link TornadoMemoryModel}.
 *
 * @param label short human-readable drafter label (e.g. {@code "DFlash2"}), empty when unused
 * @param deviceWeightBytes device-resident drafter weight bytes (excluding host-only tables)
 * @param deviceWorkspaceBytes device-resident drafter KV cache, activation, and verification
 *     workspace bytes
 */
public record SpeculativeMemoryFootprint(
        String label, long deviceWeightBytes, long deviceWorkspaceBytes) {

    public static final SpeculativeMemoryFootprint NONE =
            new SpeculativeMemoryFootprint("", 0L, 0L);

    public SpeculativeMemoryFootprint {
        label = label == null ? "" : label;
        if (deviceWeightBytes < 0L || deviceWorkspaceBytes < 0L) {
            throw new IllegalArgumentException(
                    "Negative speculative device bytes: weights="
                            + deviceWeightBytes
                            + ", workspace="
                            + deviceWorkspaceBytes);
        }
    }

    /** Whether this footprint reserves any device memory. */
    public boolean isPresent() {
        return deviceWeightBytes > 0L || deviceWorkspaceBytes > 0L;
    }

    /** Display label defaulting to {@code "Speculative"} when blank. */
    public String displayLabel() {
        return label.isBlank() ? "Speculative" : label;
    }
}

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
 * What one session's batched prefill layers allocate on the device besides the staging every family
 * has: tensor-core attention operands, split-K partial products and, for a family that decodes its
 * weights to FP16 for the GEMMs, either a resident copy of every projection or one scratch decoded
 * again for each chunk.
 *
 * <p>Sized by the layer class that allocates it, from the same arithmetic its constructor uses, so
 * the prediction and the plan cannot drift apart.
 *
 * @param residentContiguousSize how many weights the resident contiguous copies would hold, 0 for a
 *     family with no choice between kept and refilled copies
 * @param residentBytes the total with every projection kept decoded
 * @param perChunkBytes the total with one per-chunk scratch instead
 */
public record BatchPrefillWorkspace(
        long residentContiguousSize,
        long residentBytes,
        long perChunkBytes,
        long stagingOverrideBytes) {

    public BatchPrefillWorkspace(
            long residentContiguousSize, long residentBytes, long perChunkBytes) {
        this(residentContiguousSize, residentBytes, perChunkBytes, -1L);
    }

    public BatchPrefillWorkspace {
        if (residentContiguousSize < 0
                || residentBytes < 0
                || perChunkBytes < 0
                || stagingOverrideBytes < -1L) {
            throw new IllegalArgumentException("workspace sizes cannot be negative");
        }
    }

    /** A family with no choice between kept and refilled copies: the same buffers either way. */
    public static BatchPrefillWorkspace withoutResidencyChoice(long bytes) {
        return new BatchPrefillWorkspace(0, bytes, bytes, -1L);
    }

    /**
     * A family with no residency choice that binds only {@code stagingBytes} of shared batch
     * staging on device (omitting unused default FP32/FP16 staging arrays).
     */
    public static BatchPrefillWorkspace withoutResidencyChoiceReplacingStaging(
            long bytes, long stagingBytes) {
        if (stagingBytes < 0) {
            throw new IllegalArgumentException("staging bytes cannot be negative");
        }
        return new BatchPrefillWorkspace(0, bytes, bytes, stagingBytes);
    }

    /** The sum of this workspace and {@code other}. */
    public BatchPrefillWorkspace plus(BatchPrefillWorkspace other) {
        long staging;
        if (stagingOverrideBytes < 0 && other.stagingOverrideBytes < 0) {
            staging = -1L;
        } else if (stagingOverrideBytes < 0) {
            staging = other.stagingOverrideBytes;
        } else if (other.stagingOverrideBytes < 0) {
            staging = stagingOverrideBytes;
        } else {
            staging = stagingOverrideBytes + other.stagingOverrideBytes;
        }
        return new BatchPrefillWorkspace(
                residentContiguousSize + other.residentContiguousSize,
                residentBytes + other.residentBytes,
                perChunkBytes + other.perChunkBytes,
                staging);
    }

    /** This workspace plus {@code bytes} that are the same whether decoded weights stay or not. */
    public BatchPrefillWorkspace plus(long bytes) {
        return plus(withoutResidencyChoice(bytes));
    }

    /** Whether this workspace explicitly specifies the device-bound batch staging bytes. */
    public boolean replacesBatchStaging() {
        return stagingOverrideBytes >= 0;
    }

    /** Device-bound batch staging bytes when {@link #replacesBatchStaging()} is {@code true}. */
    public long stagingBytes() {
        return stagingOverrideBytes;
    }

    /** Whether the family can either keep its projection copies or refill them per chunk. */
    public boolean hasResidencyChoice() {
        return residentContiguousSize > 0;
    }

    /** The bytes for the given residency. */
    public long bytes(boolean resident) {
        return resident ? residentBytes : perChunkBytes;
    }
}

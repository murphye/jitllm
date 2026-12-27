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
package org.beehive.jitllm.backend.tornado.kernels;

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/** Clears, snapshots, and restores a session's recurrent state where it lives, on the device. */
public final class RecurrentStateKernels {

    private RecurrentStateKernels() {}

    /** Sets the first {@code size} elements of {@code state} to zero, one element per thread. */
    public static void zero(KernelContext context, FloatArray state, int size) {
        int id = context.globalIdx;
        if (id < size) {
            state.set(id, 0.0f);
        }
    }

    /**
     * Copies {@code live[0 .. size-1]} into {@code checkpoints[slot * size .. (slot + 1) * size -
     * 1]} where {@code slot = slotHolder.get(0)}.
     */
    public static void snapshotSlot(
            KernelContext context,
            FloatArray live,
            FloatArray checkpoints,
            int size,
            IntArray slotHolder) {
        int id = context.globalIdx;
        if (id < size) {
            int slot = slotHolder.get(0);
            checkpoints.set(slot * size + id, live.get(id));
        }
    }

    /**
     * Restores {@code checkpoints[slot * size .. (slot + 1) * size - 1]} back into {@code live[0 ..
     * size-1]} where {@code slot = slotHolder.get(0)}. Used for O(1) lossless rollback of hybrid
     * recurrent state after partial speculative acceptance.
     */
    public static void restoreSlot(
            KernelContext context,
            FloatArray checkpoints,
            FloatArray live,
            int size,
            IntArray slotHolder) {
        int id = context.globalIdx;
        if (id < size) {
            int slot = slotHolder.get(0);
            live.set(id, checkpoints.get(slot * size + id));
        }
    }
}

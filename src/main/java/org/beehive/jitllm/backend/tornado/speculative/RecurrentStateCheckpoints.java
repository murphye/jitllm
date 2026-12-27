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

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.beehive.jitllm.backend.tornado.kernels.RecurrentStateKernels;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspaces;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Reusable on-device checkpoint ring for hybrid recurrent models ({@code qwen35}, {@code
 * qwen35moe}, {@code qwen4exp}, etc.) under speculative decoding.
 *
 * <p>During a {@code V = K + 1} parallel verification pass, each recurrent scan saves its post-step
 * state after steps {@code 0 .. K - 1} into slots {@code 0 .. K - 1}. When verification accepts
 * {@code matched < K} draft tokens (or terminates early on a stop token / cancellation), a single
 * GPU rollback graph restores slot {@code matched} into the live recurrent buffers in O(1) without
 * re-running the trunk.
 */
public final class RecurrentStateCheckpoints {

    private static final int LOCAL = 256;

    /** One checkpointed persistent device buffer and its multi-slot snapshot backing array. */
    public record Entry(String name, FloatArray live, FloatArray checkpoints, int elementCount) {}

    private final int slots;
    private final List<Entry> entries;
    private final IntArray rollbackSlot;

    public RecurrentStateCheckpoints(int slots, List<Entry> entries) {
        if (slots < 1) {
            throw new IllegalArgumentException("checkpoint slots must be >= 1, got " + slots);
        }
        this.slots = slots;
        this.entries = List.copyOf(entries);
        this.rollbackSlot = TornadoWorkspaces.ints(1);
    }

    /** Allocates a checkpoint array of {@code slots * live.getSize()} floats for {@code live}. */
    public static Entry allocate(String name, FloatArray live, int slots) {
        int size = live.getSize();
        FloatArray checkpoints = TornadoWorkspaces.floats(Math.toIntExact((long) slots * size));
        return new Entry(name, live, checkpoints, size);
    }

    /** Device bytes required for {@code slots} checkpoints of buffers totaling {@code elements}. */
    public static long bytesFor(int slots, long totalElements) {
        return (long) slots * totalElements * Float.BYTES;
    }

    public int slots() {
        return slots;
    }

    public List<Entry> entries() {
        return entries;
    }

    public IntArray rollbackSlot() {
        return rollbackSlot;
    }

    /** Sets the checkpoint slot ({@code 0 .. slots - 1}) to restore on the next rollback run. */
    public void setRollbackSlot(int slot) {
        if (slot < 0 || slot >= slots) {
            throw new IllegalArgumentException(
                    "rollback slot " + slot + " out of range [0, " + slots + ")");
        }
        rollbackSlot.set(0, slot);
    }

    /** Total device bytes held by all checkpoint arrays and the slot control buffer. */
    public long totalBytes() {
        long bytes = rollbackSlot.getNumBytesOfSegment();
        for (Entry e : entries) {
            bytes += e.checkpoints().getNumBytesOfSegment();
        }
        return bytes;
    }

    /** Returns the checkpoint backing array for {@code name}, or {@code null} if absent. */
    public FloatArray checkpointsFor(String name) {
        for (Entry e : entries) {
            if (e.name().equals(name)) {
                return e.checkpoints();
            }
        }
        return null;
    }

    /** Returns all checkpoint backing arrays for graph {@code consumeFromDevice} / transfers. */
    public Object[] checkpointArrays() {
        List<Object> arrays = new ArrayList<>(entries.size());
        for (Entry e : entries) {
            arrays.add(e.checkpoints());
        }
        return arrays.toArray();
    }

    /**
     * Builds one GPU rollback graph restoring every checkpointed buffer from {@link #rollbackSlot}
     * back into its live state array, when all checkpoint buffers share a single producer graph.
     */
    public ImmutableTaskGraph buildRollbackGraph(
            String graphName,
            String livePredecessor,
            String checkpointPredecessor,
            GridScheduler scheduler,
            KernelContext ctx) {
        Map<String, String> producers = new HashMap<>(entries.size());
        for (Entry e : entries) {
            producers.put(e.name(), checkpointPredecessor);
        }
        return buildRollbackGraph(graphName, livePredecessor, producers, scheduler, ctx);
    }

    /**
     * Builds one GPU rollback graph restoring every checkpointed buffer from {@link #rollbackSlot}
     * back into its live state array, consuming each checkpoint array from its owning producer
     * graph in {@code checkpointProducers}.
     */
    public ImmutableTaskGraph buildRollbackGraph(
            String graphName,
            String livePredecessor,
            Map<String, String> checkpointProducers,
            GridScheduler scheduler,
            KernelContext ctx) {
        TaskGraph graph = new TaskGraph(graphName);
        graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, ctx);
        graph.transferToDevice(DataTransferMode.EVERY_EXECUTION, rollbackSlot);
        for (Entry e : entries) {
            String ckProducer = checkpointProducers.get(e.name());
            if (ckProducer == null) {
                continue;
            }
            graph.consumeFromDevice(livePredecessor, e.live());
            graph.consumeFromDevice(ckProducer, e.checkpoints());
            String task = "restore_" + e.name();
            graph.task(
                    task,
                    RecurrentStateKernels::restoreSlot,
                    ctx,
                    e.checkpoints(),
                    e.live(),
                    e.elementCount(),
                    rollbackSlot);
            int global = ((e.elementCount() + LOCAL - 1) / LOCAL) * LOCAL;
            WorkerGrid1D grid = new WorkerGrid1D(Math.max(LOCAL, global));
            grid.setLocalWork(LOCAL, 1, 1);
            scheduler.addWorkerGrid(graphName + "." + task, grid);
            graph.persistOnDevice(e.live(), e.checkpoints());
        }
        return graph.snapshot();
    }
}

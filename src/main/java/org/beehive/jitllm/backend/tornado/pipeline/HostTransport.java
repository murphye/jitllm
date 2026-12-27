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
package org.beehive.jitllm.backend.tornado.pipeline;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BiConsumer;
import java.util.function.Consumer;
import java.util.function.IntConsumer;
import java.util.function.IntFunction;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoDeviceContext;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.common.TornadoDevice;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * Moves activations through host memory: the sending stage copies them into a host buffer and
 * brings that back, the next stage uploads it.
 *
 * <p>Single-token steps run stage by stage on the calling thread. Multi-chunk prefills across
 * distinct devices overlap stages on dedicated worker threads (unless {@code
 * -Djitllm.pipeline.hostOverlap=false} is set), synchronizing strictly around each boundary's
 * sending last graph and receiving first graph so stage {@code s} executes chunk {@code c + 1}
 * while stage {@code s + 1} executes chunk {@code c}. When stages share a device (for example
 * {@code 0:0,0:0} in single-GPU tests), chunked prefill stays sequential to avoid device-context
 * and native-library workspace contention.
 */
final class HostTransport implements PipelineTransport {

    /** Set to {@code false} to disable overlapped multi-thread prefill chunk execution. */
    static final String OVERLAP_PROPERTY = "jitllm.pipeline.hostOverlap";

    private static final int LOCAL_SIZE = 256;

    /** Sentinel thrown internally to unwind sibling stage threads after an abort. */
    private static final class AbortSignal extends RuntimeException {
        static final AbortSignal INSTANCE = new AbortSignal();

        private AbortSignal() {
            super(null, null, false, false);
        }
    }

    /** Per-call boundary synchronization for one overlapped {@link #executeChunks} invocation. */
    private static final class OverlapRun {
        private final CountDownLatch startGate = new CountDownLatch(1);
        private final Semaphore[] free;
        private final Semaphore[] ready;
        private final int releasePermits;
        private final Consumer<Throwable> onAbort;
        private final AtomicReference<Throwable> firstFailure = new AtomicReference<>();
        private volatile boolean aborted;

        OverlapRun(int stages, int chunks, Consumer<Throwable> onAbort) {
            int boundaries = stages - 1;
            this.free = new Semaphore[boundaries];
            this.ready = new Semaphore[boundaries];
            for (int b = 0; b < boundaries; b++) {
                this.free[b] = new Semaphore(1);
                this.ready[b] = new Semaphore(0);
            }
            this.releasePermits = Math.max(1, chunks) + 1;
            this.onAbort = onAbort;
        }

        boolean awaitStart() {
            try {
                startGate.await();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                abort(new IllegalStateException("Interrupted waiting to start host pipeline", e));
                return false;
            }
            return !aborted;
        }

        void releaseStart() {
            startGate.countDown();
        }

        boolean isAborted() {
            return aborted;
        }

        void abort(Throwable cause) {
            if (cause != null && cause != AbortSignal.INSTANCE) {
                firstFailure.compareAndSet(null, cause);
            }
            if (!aborted) {
                aborted = true;
                if (onAbort != null) {
                    try {
                        onAbort.accept(firstFailure.get());
                    } catch (Throwable ignored) {
                        // Best-effort waiter unblock; preserve the original root failure.
                    }
                }
                for (int b = 0; b < free.length; b++) {
                    free[b].release(releasePermits);
                    ready[b].release(releasePermits);
                }
            }
        }

        void acquireReady(int boundary) {
            acquire(ready[boundary]);
        }

        void releaseFree(int boundary) {
            free[boundary].release();
        }

        void acquireFree(int boundary) {
            acquire(free[boundary]);
        }

        void releaseReady(int boundary) {
            ready[boundary].release();
        }

        private void acquire(Semaphore semaphore) {
            if (aborted) {
                throw AbortSignal.INSTANCE;
            }
            try {
                semaphore.acquire();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                abort(new IllegalStateException("Interrupted during overlapped host prefill", e));
                throw AbortSignal.INSTANCE;
            }
            if (aborted) {
                throw AbortSignal.INSTANCE;
            }
        }

        Throwable failure() {
            return firstFailure.get();
        }
    }

    private final int stages;
    private final boolean canOverlap;
    private final TornadoDevice[] devices;
    private final IntFunction<ExecutorService> workerFactory;
    private final BiConsumer<Integer, Long> stageQueueReleaser;

    /** One host buffer per (sending stage, width): the decode state and a prefill chunk differ. */
    private final Map<String, FloatArray> staging = new HashMap<>();

    /** Per stage: the copy tasks added, as "graph.task" and element count, for their grids. */
    private final List<List<Map.Entry<String, Integer>>> copies = new ArrayList<>();

    /**
     * Plan IDs executed on each worker stage thread ({@code index = stage - 1}), so {@link
     * #close(Runnable)} can release per-thread backend command queues (such as TornadoVM HIP's
     * {@code ThreadCommandQueueTable} entries) on their owning worker threads before stopping them.
     */
    private final List<Set<Long>> workerExecutedPlanIds;

    /**
     * Persistent single-thread executors for stages {@code 1 .. stages - 1} (stage 0 runs on the
     * calling thread). Created lazily on the first overlapped {@link #executeChunks} call and shut
     * down in {@link #close(Runnable)} after releasing plans and worker-owned queues.
     */
    private ExecutorService[] stageWorkers;

    private volatile OverlapRun activeRun;
    private volatile boolean closed;

    /** Single-threaded transport (used by {@code NcclTransport} for single-token handoffs). */
    HostTransport(int stages) {
        this(stages, false, null, HostTransport::defaultWorkerExecutor, null);
    }

    /** Transport over {@code devices}; overlaps chunks when every stage owns a distinct device. */
    HostTransport(TornadoDevice[] devices) {
        this(
                devices.length,
                allDistinct(devices),
                devices.clone(),
                HostTransport::defaultWorkerExecutor,
                null);
    }

    HostTransport(int stages, boolean canOverlap) {
        this(stages, canOverlap, null, HostTransport::defaultWorkerExecutor, null);
    }

    HostTransport(
            int stages,
            boolean canOverlap,
            TornadoDevice[] devices,
            IntFunction<ExecutorService> workerFactory,
            BiConsumer<Integer, Long> stageQueueReleaser) {
        if (stages < 1) {
            throw new IllegalArgumentException(
                    "HostTransport needs at least 1 stage, got " + stages);
        }
        this.stages = stages;
        this.canOverlap = canOverlap && stages > 1;
        this.devices = devices;
        this.workerFactory = Objects.requireNonNull(workerFactory, "workerFactory");
        this.stageQueueReleaser =
                stageQueueReleaser != null ? stageQueueReleaser : this::releaseDeviceQueueOnThread;
        this.workerExecutedPlanIds = new ArrayList<>(Math.max(0, stages - 1));
        for (int s = 0; s < stages; s++) {
            copies.add(new ArrayList<>());
            if (s > 0) {
                workerExecutedPlanIds.add(ConcurrentHashMap.newKeySet());
            }
        }
    }

    private static ExecutorService defaultWorkerExecutor(int stage) {
        return Executors.newSingleThreadExecutor(
                r -> {
                    Thread t = new Thread(r, "jitllm-host-pipeline-stage-" + stage);
                    t.setDaemon(true);
                    return t;
                });
    }

    private void releaseDeviceQueueOnThread(int stage, long planId) {
        if (devices == null || stage < 0 || stage >= devices.length || devices[stage] == null) {
            return;
        }
        TornadoDeviceContext context = devices[stage].getDeviceContext();
        if (context != null) {
            context.reset(planId);
        }
    }

    static boolean hostOverlapEnabled() {
        return !"false".equalsIgnoreCase(System.getProperty(OVERLAP_PROPERTY));
    }

    static boolean allDistinct(TornadoDevice[] devices) {
        if (devices == null || devices.length < 2) {
            return false;
        }
        for (int i = 0; i < devices.length; i++) {
            TornadoDevice a = devices[i];
            if (a == null) {
                return false;
            }
            for (int j = i + 1; j < devices.length; j++) {
                TornadoDevice b = devices[j];
                if (b == null || Objects.equals(a, b)) {
                    return false;
                }
                if (a.getDeviceContext() != null
                        && Objects.equals(a.getDeviceContext(), b.getDeviceContext())) {
                    return false;
                }
            }
        }
        return true;
    }

    boolean overlapsChunks() {
        return canOverlap && hostOverlapEnabled();
    }

    void recordWorkerPlanId(int stage, long planId) {
        if (stage > 0 && stage < stages) {
            workerExecutedPlanIds.get(stage - 1).add(planId);
        }
    }

    private FloatArray staging(int fromStage, int width) {
        return staging.computeIfAbsent(fromStage + ":" + width, key -> new FloatArray(width));
    }

    @Override
    public void addSend(TaskGraph graph, int stage, String producer, FloatArray x, int toStage) {
        int width = x.getSize();
        FloatArray out = staging(stage, width);
        graph.consumeFromDevice(producer, x)
                .transferToDevice(DataTransferMode.FIRST_EXECUTION, out)
                .task("copyOut", PipelineKernels::copy, new KernelContext(), x, out, width)
                .transferToHost(DataTransferMode.EVERY_EXECUTION, out);
        copies.get(stage).add(Map.entry(graph.getTaskGraphName() + ".copyOut", width));
    }

    @Override
    public void addReceive(TaskGraph graph, int stage, FloatArray x, int fromStage) {
        int width = x.getSize();
        FloatArray in = staging(fromStage, width);
        graph.transferToDevice(DataTransferMode.EVERY_EXECUTION, in)
                .task("copyIn", PipelineKernels::copy, new KernelContext(), in, x, width)
                .persistOnDevice(x);
        copies.get(stage).add(Map.entry(graph.getTaskGraphName() + ".copyIn", width));
    }

    @Override
    public void updateGridScheduler(int stage, GridScheduler scheduler) {
        for (Map.Entry<String, Integer> copy : copies.get(stage)) {
            WorkerGrid worker = new WorkerGrid1D(roundUp(copy.getValue()));
            worker.setLocalWork(LOCAL_SIZE, 1, 1);
            scheduler.addWorkerGrid(copy.getKey(), worker);
        }
    }

    private static int roundUp(int n) {
        return (n + LOCAL_SIZE - 1) / LOCAL_SIZE * LOCAL_SIZE;
    }

    @Override
    public void execute(TornadoExecutionPlan[] plans) {
        // Stage s's transferToHost has completed when execute returns, so stage s + 1 uploads the
        // finished activations.
        for (TornadoExecutionPlan plan : plans) {
            plan.execute();
        }
    }

    @Override
    public void execute(TornadoExecutionPlan[] plans, int[][] graphs, boolean cudaGraphs) {
        for (int s = 0; s < plans.length; s++) {
            PipelineTransport.executeGraphs(plans[s], graphs[s], cudaGraphs);
        }
    }

    @Override
    public void executeChunks(TornadoExecutionPlan[] plans, int chunks, ChunkStep step) {
        // Legacy 3-arg callbacks may execute graphs directly without executeChunkGraphs(), so keep
        // this overload strictly sequential to preserve shared host staging handoff ordering.
        if (closed) {
            throw new IllegalStateException("HostTransport is closed");
        }
        if (chunks <= 0) {
            return;
        }
        if (plans.length != stages) {
            throw new IllegalArgumentException(
                    "Expected " + stages + " stage plans, got " + plans.length);
        }
        for (int c = 0; c < chunks; c++) {
            for (int s = 0; s < plans.length; s++) {
                step.run(s, c, plans[s]);
            }
        }
    }

    @Override
    public void executeChunks(
            TornadoExecutionPlan[] plans, int chunks, ChunkStep step, Consumer<Throwable> onAbort) {
        if (closed) {
            throw new IllegalStateException("HostTransport is closed");
        }
        if (chunks <= 0) {
            return;
        }
        if (plans.length != stages) {
            throw new IllegalArgumentException(
                    "Expected " + stages + " stage plans, got " + plans.length);
        }
        if (chunks == 1 || !overlapsChunks()) {
            PipelineTransport.super.executeChunks(plans, chunks, step, onAbort);
            return;
        }

        ExecutorService[] workers = ensureWorkers();
        OverlapRun run = new OverlapRun(stages, chunks, onAbort);
        activeRun = run;
        @SuppressWarnings("unchecked")
        Future<?>[] futures = new Future<?>[stages - 1];
        boolean started = false;
        try {
            for (int s = 1; s < stages; s++) {
                final int stage = s;
                final TornadoExecutionPlan stagePlan = plans[stage];
                final long planId = stagePlan != null ? stagePlan.getId() : Long.MIN_VALUE;
                futures[s - 1] =
                        workers[s - 1].submit(
                                () -> {
                                    try {
                                        if (!run.awaitStart()) {
                                            return;
                                        }
                                        if (stagePlan != null) {
                                            recordWorkerPlanId(stage, planId);
                                        }
                                        runStageChunks(stage, stagePlan, chunks, step, run);
                                    } catch (AbortSignal ignored) {
                                        // Another stage aborted the run; unwind quietly.
                                    } catch (Throwable t) {
                                        run.abort(t);
                                    }
                                });
            }
            started = true;
            run.releaseStart();
            runStageChunks(0, plans[0], chunks, step, run);
        } catch (Throwable t) {
            run.abort(t);
            if (!started) {
                run.releaseStart();
            }
        } finally {
            if (!started) {
                run.releaseStart();
            }
            awaitAll(futures, run);
            activeRun = null;
        }

        Throwable failure = run.failure();
        if (failure != null) {
            rethrow(failure);
        }
    }

    @Override
    public void executeChunkGraphs(
            int stage, TornadoExecutionPlan plan, int[] graphs, boolean cudaGraphs) {
        executeChunkGraphs(
                stage,
                graphs,
                graph -> {
                    TornadoExecutionPlan selected = plan.withGraph(graph);
                    if (cudaGraphs) {
                        selected.withCUDAGraph();
                    }
                    selected.execute();
                });
    }

    void executeChunkGraphs(int stage, int[] graphs, IntConsumer runGraph) {
        OverlapRun run = activeRun;
        if (run == null) {
            for (int graph : graphs) {
                runGraph.accept(graph);
            }
            return;
        }
        for (int i = 0; i < graphs.length; i++) {
            if (run.isAborted()) {
                throw AbortSignal.INSTANCE;
            }
            boolean isReceive = i == 0 && stage > 0;
            boolean isSend = i == graphs.length - 1 && stage < stages - 1;
            if (isReceive) {
                run.acquireReady(stage - 1);
            }
            if (isSend) {
                run.acquireFree(stage);
            }
            runGraph.accept(graphs[i]);
            if (isReceive) {
                run.releaseFree(stage - 1);
            }
            if (isSend) {
                run.releaseReady(stage);
            }
        }
    }

    private static void runStageChunks(
            int stage, TornadoExecutionPlan plan, int chunks, ChunkStep step, OverlapRun run) {
        try {
            for (int c = 0; c < chunks; c++) {
                if (run.isAborted()) {
                    return;
                }
                step.run(stage, c, plan);
            }
        } catch (AbortSignal ignored) {
            // Another stage aborted the run; unwind quietly so executeChunks rethrows root cause.
        } catch (Throwable t) {
            run.abort(t);
        }
    }

    private synchronized ExecutorService[] ensureWorkers() {
        if (closed) {
            throw new IllegalStateException("HostTransport is closed");
        }
        if (stageWorkers == null) {
            ExecutorService[] created = new ExecutorService[stages - 1];
            try {
                for (int s = 1; s < stages; s++) {
                    created[s - 1] = workerFactory.apply(s);
                }
            } catch (Throwable t) {
                for (ExecutorService worker : created) {
                    if (worker != null) {
                        worker.shutdownNow();
                    }
                }
                throw t;
            }
            stageWorkers = created;
        }
        return stageWorkers;
    }

    private static void awaitAll(Future<?>[] futures, OverlapRun run) {
        boolean interrupted = false;
        for (Future<?> future : futures) {
            if (future == null) {
                continue;
            }
            while (true) {
                try {
                    future.get();
                    break;
                } catch (InterruptedException e) {
                    interrupted = true;
                    run.abort(
                            new IllegalStateException(
                                    "Interrupted waiting for host pipeline stage", e));
                } catch (ExecutionException e) {
                    run.abort(e.getCause() != null ? e.getCause() : e);
                    break;
                }
            }
        }
        if (interrupted) {
            Thread.currentThread().interrupt();
        }
    }

    private static void rethrow(Throwable t) {
        if (t instanceof RuntimeException r) {
            throw r;
        }
        if (t instanceof Error e) {
            throw e;
        }
        throw new IllegalStateException(t);
    }

    private void releaseWorkerQueuesAndShutdown() {
        ExecutorService[] workers;
        synchronized (this) {
            closed = true;
            workers = stageWorkers;
            stageWorkers = null;
        }
        if (workers == null) {
            return;
        }

        Throwable firstCleanupFailure = null;
        @SuppressWarnings("unchecked")
        Future<?>[] cleanupFutures = new Future<?>[workers.length];
        for (int i = 0; i < workers.length; i++) {
            ExecutorService worker = workers[i];
            Set<Long> planIds = workerExecutedPlanIds.get(i);
            if (worker == null || planIds.isEmpty()) {
                continue;
            }
            final int stage = i + 1;
            final List<Long> snapshot = new ArrayList<>(planIds);
            planIds.clear();
            try {
                cleanupFutures[i] =
                        worker.submit(
                                () -> {
                                    for (long planId : snapshot) {
                                        stageQueueReleaser.accept(stage, planId);
                                    }
                                });
            } catch (Throwable t) {
                if (firstCleanupFailure == null) {
                    firstCleanupFailure = t;
                } else {
                    firstCleanupFailure.addSuppressed(t);
                }
            }
        }

        boolean interrupted = false;
        for (Future<?> future : cleanupFutures) {
            if (future == null) {
                continue;
            }
            while (true) {
                try {
                    future.get();
                    break;
                } catch (InterruptedException e) {
                    interrupted = true;
                } catch (ExecutionException e) {
                    Throwable cause = e.getCause() != null ? e.getCause() : e;
                    if (firstCleanupFailure == null) {
                        firstCleanupFailure = cause;
                    } else {
                        firstCleanupFailure.addSuppressed(cause);
                    }
                    break;
                }
            }
        }

        for (ExecutorService worker : workers) {
            if (worker != null) {
                worker.shutdown();
            }
        }
        for (ExecutorService worker : workers) {
            if (worker == null) {
                continue;
            }
            try {
                if (!worker.awaitTermination(5, TimeUnit.SECONDS)) {
                    worker.shutdownNow();
                }
            } catch (InterruptedException e) {
                interrupted = true;
                worker.shutdownNow();
            }
        }
        if (interrupted) {
            Thread.currentThread().interrupt();
        }
        if (firstCleanupFailure != null) {
            rethrow(firstCleanupFailure);
        }
    }

    @Override
    public void close(Runnable closePlans) {
        synchronized (this) {
            closed = true;
        }
        Throwable primary = null;
        try {
            closePlans.run();
        } catch (Throwable t) {
            primary = t;
        }
        try {
            releaseWorkerQueuesAndShutdown();
        } catch (Throwable cleanup) {
            if (primary != null) {
                primary.addSuppressed(cleanup);
            } else {
                primary = cleanup;
            }
        }
        if (primary != null) {
            rethrow(primary);
        }
    }
}

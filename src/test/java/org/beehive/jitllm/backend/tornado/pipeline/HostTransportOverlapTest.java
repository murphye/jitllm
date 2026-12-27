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

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;

/**
 * Unit tests for {@link HostTransport}'s overlapped multi-thread chunked prefill: verifies true
 * cross-stage overlap via a timed rendezvous barrier, strict mutual exclusion on the shared host
 * staging buffer between send and receive graphs, backward-compatible sequential execution on the
 * legacy 3-argument overload, sequential fallback rules, clean abort/failure propagation with zero
 * deadlocks, multi-call worker reuse, and worker-owned queue cleanup in {@link
 * HostTransport#close(Runnable)}.
 */
public class HostTransportOverlapTest {

    private String previousOverlapProperty;

    @Before
    public void saveProperty() {
        previousOverlapProperty = System.getProperty(HostTransport.OVERLAP_PROPERTY);
        System.clearProperty(HostTransport.OVERLAP_PROPERTY);
    }

    @After
    public void restoreProperty() {
        if (previousOverlapProperty == null) {
            System.clearProperty(HostTransport.OVERLAP_PROPERTY);
        } else {
            System.setProperty(HostTransport.OVERLAP_PROPERTY, previousOverlapProperty);
        }
    }

    @Test
    public void overlapsStage0Chunk1WithStage1Chunk0AndProtectsStagingSlot() {
        HostTransport transport = new HostTransport(2, true);
        TornadoExecutionPlan[] plans = new TornadoExecutionPlan[2];
        // Shared staging slot simulated by a single int: stage 0 writes chunk id during send
        // (graph 2), stage 1 reads chunk id during receive (graph 0).
        int[] stagingSlot = {-1};
        AtomicInteger boundaryActive = new AtomicInteger(0);
        AtomicBoolean stagingRaceDetected = new AtomicBoolean(false);
        // Both stage 0 (chunk 1 compute) and stage 1 (chunk 0 compute) must arrive concurrently.
        CyclicBarrier overlapBarrier = new CyclicBarrier(2);
        AtomicInteger rendezvousHits = new AtomicInteger(0);
        List<Integer> stage1Received = new ArrayList<>();

        try {
            transport.executeChunks(
                    plans,
                    4,
                    (stage, chunk, plan) -> {
                        int[] graphs = stage == 0 ? new int[] {0, 1, 2} : new int[] {0, 1};
                        transport.executeChunkGraphs(
                                stage,
                                graphs,
                                g -> {
                                    if ((stage == 0 && g == 1 && chunk == 1)
                                            || (stage == 1 && g == 1 && chunk == 0)) {
                                        try {
                                            overlapBarrier.await(2, TimeUnit.SECONDS);
                                            rendezvousHits.incrementAndGet();
                                        } catch (Exception e) {
                                            throw new AssertionError(
                                                    "Stages did not rendezvous concurrently", e);
                                        }
                                    } else if (stage == 0 && g == 2) {
                                        if (boundaryActive.incrementAndGet() != 1) {
                                            stagingRaceDetected.set(true);
                                        }
                                        stagingSlot[0] = chunk;
                                        boundaryActive.decrementAndGet();
                                    } else if (stage == 1 && g == 0) {
                                        if (boundaryActive.incrementAndGet() != 1) {
                                            stagingRaceDetected.set(true);
                                        }
                                        stage1Received.add(stagingSlot[0]);
                                        boundaryActive.decrementAndGet();
                                    }
                                });
                    },
                    null);
        } finally {
            transport.close();
        }

        assertEquals("Both stages must meet at the concurrent rendezvous", 2, rendezvousHits.get());
        assertFalse(
                "Send and receive must never touch staging concurrently",
                stagingRaceDetected.get());
        assertEquals(List.of(0, 1, 2, 3), stage1Received);
    }

    @Test
    public void legacyThreeArgExecuteChunksStaysSequentialForUnoptedCallbacks() {
        String caller = Thread.currentThread().getName();
        HostTransport transport = new HostTransport(2, true);
        assertTrue(transport.overlapsChunks());
        Set<String> threads = ConcurrentHashMap.newKeySet();
        int[] stagingSlot = {-1};
        List<Integer> received = new ArrayList<>();
        try {
            // Legacy callback does NOT call executeChunkGraphs(); must still execute sequentially
            // chunk-by-chunk so stage 0 completes before stage 1 reads staging.
            transport.executeChunks(
                    new TornadoExecutionPlan[2],
                    4,
                    (stage, chunk, plan) -> {
                        threads.add(Thread.currentThread().getName());
                        if (stage == 0) {
                            stagingSlot[0] = chunk;
                        } else {
                            received.add(stagingSlot[0]);
                        }
                    });
        } finally {
            transport.close();
        }
        assertEquals(Set.of(caller), threads);
        assertEquals(List.of(0, 1, 2, 3), received);
    }

    @Test
    public void threeStagePipelinePreservesOrderAcrossMultipleCalls() {
        HostTransport transport = new HostTransport(3, true);
        TornadoExecutionPlan[] plans = new TornadoExecutionPlan[3];
        int[] slot01 = {-1};
        int[] slot12 = {-1};
        Set<String> workerThreads = ConcurrentHashMap.newKeySet();

        try {
            for (int call = 0; call < 3; call++) {
                int base = call * 100;
                int[] stage1Local = new int[1];
                List<Integer> stage2Out = new ArrayList<>();
                transport.executeChunks(
                        plans,
                        5,
                        (stage, chunk, plan) -> {
                            workerThreads.add(Thread.currentThread().getName());
                            int[] graphs =
                                    stage == 0
                                            ? new int[] {0, 1, 2}
                                            : stage == 1 ? new int[] {0, 1, 2} : new int[] {0, 1};
                            transport.executeChunkGraphs(
                                    stage,
                                    graphs,
                                    g -> {
                                        if (stage == 0 && g == 2) {
                                            slot01[0] = base + chunk;
                                        } else if (stage == 1 && g == 0) {
                                            stage1Local[0] = slot01[0];
                                        } else if (stage == 1 && g == 2) {
                                            slot12[0] = stage1Local[0] * 10;
                                        } else if (stage == 2 && g == 0) {
                                            stage2Out.add(slot12[0]);
                                        }
                                    });
                        },
                        null);
                assertEquals(
                        List.of(
                                base * 10,
                                (base + 1) * 10,
                                (base + 2) * 10,
                                (base + 3) * 10,
                                (base + 4) * 10),
                        stage2Out);
            }
        } finally {
            transport.close();
        }

        // Persistent workers: 1 calling thread + 2 stage threads, reused across all 3 calls.
        assertEquals(3, workerThreads.size());
    }

    @Test
    public void sequentialWhenOverlapDisabledOrNotDistinctDevices() {
        String caller = Thread.currentThread().getName();
        Set<String> threads = ConcurrentHashMap.newKeySet();
        HostTransport nonDistinct = new HostTransport(2, false);
        assertFalse(nonDistinct.overlapsChunks());
        nonDistinct.executeChunks(
                new TornadoExecutionPlan[2],
                3,
                (stage, chunk, plan) -> {
                    threads.add(Thread.currentThread().getName());
                    nonDistinct.executeChunkGraphs(stage, new int[] {0, 1}, g -> {});
                },
                null);
        nonDistinct.close();
        assertEquals(Set.of(caller), threads);

        System.setProperty(HostTransport.OVERLAP_PROPERTY, "false");
        HostTransport optedOut = new HostTransport(2, true);
        assertFalse(optedOut.overlapsChunks());
        threads.clear();
        optedOut.executeChunks(
                new TornadoExecutionPlan[2],
                3,
                (stage, chunk, plan) -> {
                    threads.add(Thread.currentThread().getName());
                    optedOut.executeChunkGraphs(stage, new int[] {0, 1}, g -> {});
                },
                null);
        optedOut.close();
        assertEquals(Set.of(caller), threads);

        // Sequential fallback on the 4-arg overload must still invoke onAbort on failure.
        HostTransport sequential = new HostTransport(2, false);
        AtomicBoolean abortCalled = new AtomicBoolean(false);
        try {
            IllegalStateException thrown =
                    assertThrows(
                            IllegalStateException.class,
                            () ->
                                    sequential.executeChunks(
                                            new TornadoExecutionPlan[2],
                                            2,
                                            (stage, chunk, plan) -> {
                                                if (stage == 0 && chunk == 1) {
                                                    throw new IllegalStateException("seq boom");
                                                }
                                            },
                                            cause -> abortCalled.set(cause != null)));
            assertEquals("seq boom", thrown.getMessage());
            assertTrue("Sequential fallback must invoke onAbort", abortCalled.get());
        } finally {
            sequential.close();
        }
    }

    @Test
    public void stage0FailureUnblocksStage1WithoutDeadlock() {
        HostTransport transport = new HostTransport(2, true);
        TornadoExecutionPlan[] plans = new TornadoExecutionPlan[2];
        try {
            IllegalStateException thrown =
                    assertThrows(
                            IllegalStateException.class,
                            () ->
                                    transport.executeChunks(
                                            plans,
                                            4,
                                            (stage, chunk, plan) -> {
                                                if (stage == 0 && chunk == 1) {
                                                    throw new IllegalStateException("stage0 boom");
                                                }
                                                transport.executeChunkGraphs(
                                                        stage, new int[] {0, 1}, g -> {});
                                            },
                                            null));
            assertEquals("stage0 boom", thrown.getMessage());
        } finally {
            transport.close();
        }
    }

    @Test
    public void stage1FailureUnblocksStage0WithoutDeadlock() {
        HostTransport transport = new HostTransport(2, true);
        TornadoExecutionPlan[] plans = new TornadoExecutionPlan[2];
        try {
            IllegalStateException thrown =
                    assertThrows(
                            IllegalStateException.class,
                            () ->
                                    transport.executeChunks(
                                            plans,
                                            4,
                                            (stage, chunk, plan) -> {
                                                if (stage == 1 && chunk == 0) {
                                                    throw new IllegalStateException("stage1 boom");
                                                }
                                                transport.executeChunkGraphs(
                                                        stage, new int[] {0, 1}, g -> {});
                                            },
                                            null));
            assertEquals("stage1 boom", thrown.getMessage());
        } finally {
            transport.close();
        }
    }

    @Test
    public void threeStageMiddleFailureUnblocksFutureWaitersWithoutDeadlock() {
        HostTransport transport = new HostTransport(3, true);
        TornadoExecutionPlan[] plans = new TornadoExecutionPlan[3];
        @SuppressWarnings("unchecked")
        CompletableFuture<Integer>[] staged = new CompletableFuture[4];
        for (int c = 0; c < staged.length; c++) {
            staged[c] = new CompletableFuture<>();
        }
        try {
            IllegalStateException thrown =
                    assertThrows(
                            IllegalStateException.class,
                            () ->
                                    transport.executeChunks(
                                            plans,
                                            staged.length,
                                            (stage, chunk, plan) -> {
                                                if (stage == 0) {
                                                    staged[chunk].complete(chunk);
                                                } else {
                                                    try {
                                                        staged[chunk].join();
                                                    } catch (CompletionException e) {
                                                        if (e.getCause()
                                                                instanceof RuntimeException r) {
                                                            throw r;
                                                        }
                                                        throw e;
                                                    }
                                                }
                                                int[] graphs =
                                                        stage == 2
                                                                ? new int[] {0, 1}
                                                                : new int[] {0, 1, 2};
                                                transport.executeChunkGraphs(
                                                        stage,
                                                        graphs,
                                                        g -> {
                                                            if (stage == 1
                                                                    && chunk == 0
                                                                    && g == 1) {
                                                                throw new IllegalStateException(
                                                                        "stage1 middle boom");
                                                            }
                                                        });
                                            },
                                            cause -> {
                                                for (var f : staged) {
                                                    f.completeExceptionally(cause);
                                                }
                                            }));
            assertEquals("stage1 middle boom", thrown.getMessage());
        } finally {
            transport.close();
        }
    }

    @Test
    public void partialWorkerSubmissionFailureDoesNotDeadlockEarlierSubmittedStage() {
        AtomicBoolean stage1Entered = new AtomicBoolean(false);
        HostTransport transport =
                new HostTransport(
                        3,
                        true,
                        null,
                        stage -> {
                            if (stage == 1) {
                                return Executors.newSingleThreadExecutor();
                            }
                            ExecutorService failing = Executors.newSingleThreadExecutor();
                            failing.shutdownNow();
                            return failing;
                        },
                        null);
        TornadoExecutionPlan[] plans = new TornadoExecutionPlan[3];
        @SuppressWarnings("unchecked")
        CompletableFuture<Integer>[] staged = new CompletableFuture[2];
        staged[0] = new CompletableFuture<>();
        staged[1] = new CompletableFuture<>();
        try {
            assertThrows(
                    RejectedExecutionException.class,
                    () ->
                            transport.executeChunks(
                                    plans,
                                    2,
                                    (stage, chunk, plan) -> {
                                        if (stage == 1) {
                                            stage1Entered.set(true);
                                            staged[chunk].join();
                                        }
                                    },
                                    cause -> {
                                        for (var f : staged) {
                                            f.completeExceptionally(cause);
                                        }
                                    }));
        } finally {
            transport.close();
        }
        assertFalse(
                "Stage 1 must not enter chunk callback when stage 2 submission fails",
                stage1Entered.get());
    }

    @Test
    public void stagingFailurePreservesOriginatingExceptionInsteadOfCompletionException() {
        HostTransport transport = new HostTransport(2, true);
        TornadoExecutionPlan[] plans = new TornadoExecutionPlan[2];
        @SuppressWarnings("unchecked")
        CompletableFuture<Integer>[] staged = new CompletableFuture[2];
        staged[0] = new CompletableFuture<>();
        staged[1] = new CompletableFuture<>();
        CountDownLatch stage1Waiting = new CountDownLatch(1);
        IllegalArgumentException root = new IllegalArgumentException("bad token id");
        try {
            IllegalArgumentException thrown =
                    assertThrows(
                            IllegalArgumentException.class,
                            () ->
                                    transport.executeChunks(
                                            plans,
                                            2,
                                            (stage, chunk, plan) -> {
                                                if (stage == 0) {
                                                    try {
                                                        stage1Waiting.await(2, TimeUnit.SECONDS);
                                                    } catch (InterruptedException e) {
                                                        Thread.currentThread().interrupt();
                                                    }
                                                    staged[0].completeExceptionally(root);
                                                    staged[1].completeExceptionally(root);
                                                    // Yield so stage 1 wakes from join() first.
                                                    Thread.yield();
                                                    throw root;
                                                } else {
                                                    stage1Waiting.countDown();
                                                    try {
                                                        staged[chunk].join();
                                                    } catch (CompletionException e) {
                                                        if (e.getCause()
                                                                instanceof RuntimeException r) {
                                                            throw r;
                                                        }
                                                        throw e;
                                                    }
                                                }
                                            },
                                            cause -> {
                                                for (var f : staged) {
                                                    f.completeExceptionally(cause);
                                                }
                                            }));
            assertEquals("bad token id", thrown.getMessage());
        } finally {
            transport.close();
        }
    }

    @Test
    public void abortCallbackUnblocksPendingStagingFuturesWhenStage0FailsBeforeCompleting() {
        HostTransport transport = new HostTransport(2, true);
        TornadoExecutionPlan[] plans = new TornadoExecutionPlan[2];
        @SuppressWarnings("unchecked")
        CompletableFuture<Integer>[] staged = new CompletableFuture[2];
        staged[0] = new CompletableFuture<>();
        staged[1] = new CompletableFuture<>();
        CountDownLatch stage1Waiting = new CountDownLatch(1);
        try {
            IllegalStateException thrown =
                    assertThrows(
                            IllegalStateException.class,
                            () ->
                                    transport.executeChunks(
                                            plans,
                                            2,
                                            (stage, chunk, plan) -> {
                                                if (stage == 0) {
                                                    try {
                                                        stage1Waiting.await(2, TimeUnit.SECONDS);
                                                    } catch (InterruptedException e) {
                                                        Thread.currentThread().interrupt();
                                                    }
                                                    // Fails without completing staged[0] directly;
                                                    // onAbort callback must wake stage 1 cleanly.
                                                    throw new IllegalStateException(
                                                            "control copy OOM");
                                                } else {
                                                    stage1Waiting.countDown();
                                                    try {
                                                        staged[chunk].join();
                                                    } catch (CompletionException e) {
                                                        if (e.getCause()
                                                                instanceof RuntimeException r) {
                                                            throw r;
                                                        }
                                                        throw e;
                                                    }
                                                }
                                            },
                                            cause -> {
                                                for (var f : staged) {
                                                    f.completeExceptionally(cause);
                                                }
                                            }));
            assertEquals("control copy OOM", thrown.getMessage());
        } finally {
            transport.close();
        }
    }

    @Test
    public void closeReleasesWorkerQueuesOnOwningThreadsAfterClosePlansAndRejectsReuse() {
        List<String> events = Collections.synchronizedList(new ArrayList<>());
        HostTransport transport =
                new HostTransport(
                        2,
                        true,
                        null,
                        stage ->
                                Executors.newSingleThreadExecutor(
                                        r -> {
                                            Thread t = new Thread(r, "test-stage-" + stage);
                                            t.setDaemon(true);
                                            return t;
                                        }),
                        (stage, planId) ->
                                events.add(
                                        "release:"
                                                + stage
                                                + ":"
                                                + planId
                                                + "@"
                                                + Thread.currentThread().getName()));
        TornadoExecutionPlan[] plans = new TornadoExecutionPlan[2];
        transport.executeChunks(
                plans,
                2,
                (stage, chunk, plan) -> {
                    if (stage == 1 && chunk == 0) {
                        transport.recordWorkerPlanId(1, 42L);
                    }
                    transport.executeChunkGraphs(stage, new int[] {0, 1}, g -> {});
                },
                null);
        transport.close(() -> events.add("closePlans"));
        assertArrayEquals(
                new String[] {"closePlans", "release:1:42@test-stage-1"},
                events.toArray(new String[0]));
        assertThrows(
                IllegalStateException.class,
                () -> transport.executeChunks(plans, 2, (stage, chunk, plan) -> {}, null));
    }
}

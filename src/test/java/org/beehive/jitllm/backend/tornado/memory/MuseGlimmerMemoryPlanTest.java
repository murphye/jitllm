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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.util.Optional;
import org.beehive.jitllm.backend.tornado.layers.TensorCoreBatchAttention;
import org.beehive.jitllm.backend.tornado.layers.museglimmer.MuseGlimmerLayersBatchPrefillMMA;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.backend.Device;
import org.beehive.jitllm.runtime.backend.DeviceCapabilities;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.backend.DeviceId;
import org.beehive.jitllm.runtime.memory.BufferClass;
import org.beehive.jitllm.runtime.memory.KeyValueReservation;
import org.beehive.jitllm.runtime.memory.MemoryComponent;
import org.beehive.jitllm.runtime.memory.MemoryPlan;
import org.beehive.jitllm.runtime.memory.WeightFootprint;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.junit.Test;

/**
 * Memory prediction for Muse Glimmer 1.5 30B up to its full 1,048,576-token window: 39 sliding
 * layers in a bounded ring buffer plus 13 per-layer global FP16 caches, including the production
 * MMA batched-prefill workspace with paged attention, fit inside a 32 GB GPU (e.g. a 30 GiB
 * TornadoVM budget on a Radeon AI PRO R9700).
 */
public class MuseGlimmerMemoryPlanTest {

    private static final int ONE_MILLION = 1_048_576;

    private static final MuseGlimmerConfiguration MUSE_1M =
            new MuseGlimmerConfiguration(
                    "Q8_0",
                    6656,
                    19968,
                    52,
                    32,
                    2,
                    128,
                    202048,
                    ONE_MILLION,
                    ONE_MILLION,
                    1e-5f,
                    500000f,
                    2048,
                    4,
                    0.19611613f,
                    20f);

    /** Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf footprint (~14.61 GiB total). */
    private static final WeightFootprint Q4K_FOOTPRINT =
            new WeightFootprint(14_100_000_000L, 52 * 14, 1_586_273_440L, 3);

    private static final Device HIP_R9700 =
            new Device() {
                @Override
                public DeviceId id() {
                    return DeviceId.of(BackendId.HIP, "0");
                }

                @Override
                public DeviceCapabilities capabilities() {
                    return DeviceCapabilities.of(
                            DeviceCapability.TENSOR_CORE_MMA,
                            DeviceCapability.SPLIT_KV_ATTENTION,
                            DeviceCapability.SINGLE_PASS_RMS);
                }

                @Override
                public String displayName() {
                    return "AMD Radeon AI PRO R9700";
                }
            };

    private static long bytesOf(MemoryPlan plan, BufferClass bufferClass) {
        return plan.components().stream()
                .filter(c -> c.bufferClass() == bufferClass)
                .mapToLong(MemoryComponent::logicalBytes)
                .sum();
    }

    @Test
    public void oneMillionContextWithMmaWorkspaceFitsThirtyGiBBudget() {
        ExecutionPolicy policy =
                ExecutionPolicy.builder()
                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(512)
                        .build();
        KeyValueReservation fp16 = KeyValueReservation.singlePrivate(true);

        // Production MMA workspace under HIP paged fragment attention (skips the 1 GiB gather
        // buffers that non-paged attention allocates at 1M context).
        BatchPrefillWorkspace pagedWorkspace =
                MuseGlimmerLayersBatchPrefillMMA.workspace(
                        MUSE_1M, DataType.Q4_K, 512, policy, true);
        long pagedAttnBytes =
                TensorCoreBatchAttention.bytes(
                        MUSE_1M.queryDim(),
                        MUSE_1M.kvDim(),
                        MUSE_1M.headSize(),
                        MUSE_1M.numberOfHeads(),
                        512,
                        ONE_MILLION,
                        true);
        long gatheredAttnBytes =
                TensorCoreBatchAttention.bytes(
                        MUSE_1M.queryDim(),
                        MUSE_1M.kvDim(),
                        MUSE_1M.headSize(),
                        MUSE_1M.numberOfHeads(),
                        512,
                        ONE_MILLION,
                        false);
        assertTrue(
                "paged fragment attention must keep 1M attention scratch under 32 MiB, got "
                        + pagedAttnBytes,
                pagedAttnBytes < (32L << 20));
        assertTrue(
                "non-paged attention allocates >= 1 GiB of gather scratch at 1M, got "
                        + gatheredAttnBytes,
                gatheredAttnBytes >= (1L << 30));

        MemoryPlan plan =
                TornadoMemoryModel.predict(
                        Q4K_FOOTPRINT,
                        MUSE_1M,
                        policy,
                        HIP_R9700,
                        30L << 30,
                        fp16,
                        Optional.of(pagedWorkspace),
                        0L);

        // 13 global layers x 1,048,576 + 39 sliding layers x 2,688, x 256 kvDim x 2 (K+V) x 2 B
        long expectedKvBytes = (13L * ONE_MILLION + 39L * 2688L) * 256L * 2L * Short.BYTES;
        assertEquals(expectedKvBytes, bytesOf(plan, BufferClass.KV_CACHE));

        // Activation workspace omits the unused 128 MiB scalar wrapAtt buffer.
        long activationBytes = bytesOf(plan, BufferClass.ACTIVATION_WORKSPACE);
        assertTrue(
                "expected < 4 MiB activation workspace, got " + activationBytes,
                activationBytes < (4L << 20));

        // Complete 1M plan (weights + hybrid KV + batch staging + MMA projections & paged
        // attention scratch) fits inside a 30 GiB budget on a 32 GB Radeon AI PRO R9700.
        assertTrue(
                "expected full 1M context plan with MMA workspace to fit 30 GiB, predicted "
                        + plan.predictedBudgetBytes(),
                plan.fitsConfiguredBudget());
        assertTrue(
                "expected addressable private context >= 1M",
                MUSE_1M.largestAddressablePrivateContext(KeyValueReservation.BLOCK_SIZE_TOKENS)
                        >= ONE_MILLION);
    }

    @Test
    public void twoSessionPrivateServerChargesBothPlansAndCaches() {
        ExecutionPolicy policy =
                ExecutionPolicy.builder()
                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(512)
                        .build();
        KeyValueReservation twoPrivate =
                new KeyValueReservation(2, false, KeyValueReservation.BLOCK_SIZE_TOKENS, true);

        // OpenAIServer opens both a chat session and a DecisionSession. Because Muse Glimmer has
        // no shared KV storage, each session builds its own LegacySessionRuntime plan and uploads
        // its own weights (~29.2 GiB for two plans) plus private KV caches.
        BatchPrefillWorkspace ws1M =
                MuseGlimmerLayersBatchPrefillMMA.workspace(
                        MUSE_1M, DataType.Q4_K, 512, policy, true);
        MemoryPlan twoAt1MIn30G =
                TornadoMemoryModel.predict(
                        Q4K_FOOTPRINT,
                        MUSE_1M,
                        policy,
                        HIP_R9700,
                        30L << 30,
                        twoPrivate,
                        Optional.of(ws1M),
                        0L);
        long expectedOneSessionKv = (13L * ONE_MILLION + 39L * 2688L) * 256L * 2L * Short.BYTES;
        assertEquals(
                2L * Q4K_FOOTPRINT.perLayerBytes(),
                bytesOf(twoAt1MIn30G, BufferClass.WEIGHTS_PER_LAYER));
        assertEquals(
                2L * Q4K_FOOTPRINT.globalBytes(),
                bytesOf(twoAt1MIn30G, BufferClass.WEIGHTS_GLOBAL));
        assertEquals(2L * expectedOneSessionKv, bytesOf(twoAt1MIn30G, BufferClass.KV_CACHE));
        assertFalse(
                "two 1M private sessions must not fit in 30 GiB",
                twoAt1MIn30G.fitsConfiguredBudget());
        assertTrue(
                "conservative admission lower bound must reject two 1M sessions in 30 GiB",
                twoAt1MIn30G.exceedsConfiguredBudgetAtLowerBound());

        // Even at 512K, two independent 14.6 GiB legacy plans (~29.2 GiB weights + ~13.2 GiB KV +
        // workspace) cannot both execute in 30 GiB, but they do fit in a 48 GiB budget while 1M
        // (~56.6 GiB) still does not.
        MuseGlimmerConfiguration muse512K =
                new MuseGlimmerConfiguration(
                        "Q8_0",
                        6656,
                        19968,
                        52,
                        32,
                        2,
                        128,
                        202048,
                        ONE_MILLION,
                        524_288,
                        1e-5f,
                        500000f,
                        2048,
                        4,
                        0.19611613f,
                        20f);
        BatchPrefillWorkspace ws512K =
                MuseGlimmerLayersBatchPrefillMMA.workspace(
                        muse512K, DataType.Q4_K, 512, policy, true);
        MemoryPlan twoAt512KIn30G =
                TornadoMemoryModel.predict(
                        Q4K_FOOTPRINT,
                        muse512K,
                        policy,
                        HIP_R9700,
                        30L << 30,
                        twoPrivate,
                        Optional.of(ws512K),
                        0L);
        assertFalse(
                "two 512K private legacy plans (~43.6 GiB) must not fit in 30 GiB",
                twoAt512KIn30G.fitsConfiguredBudget());
        assertTrue(
                "lower bound must reject two 512K private legacy plans in 30 GiB",
                twoAt512KIn30G.exceedsConfiguredBudgetAtLowerBound());

        MemoryPlan twoAt1MIn48G =
                TornadoMemoryModel.predict(
                        Q4K_FOOTPRINT,
                        MUSE_1M,
                        policy,
                        HIP_R9700,
                        48L << 30,
                        twoPrivate,
                        Optional.of(ws1M),
                        0L);
        assertTrue(
                "two 1M private legacy plans (~56.6 GiB) exceed 48 GiB at lower bound",
                twoAt1MIn48G.exceedsConfiguredBudgetAtLowerBound());

        MemoryPlan twoAt512KIn48G =
                TornadoMemoryModel.predict(
                        Q4K_FOOTPRINT,
                        muse512K,
                        policy,
                        HIP_R9700,
                        48L << 30,
                        twoPrivate,
                        Optional.of(ws512K),
                        0L);
        assertTrue(
                "two 512K private legacy plans (~43.6 GiB) should fit 48 GiB, predicted "
                        + twoAt512KIn48G.predictedBudgetBytes(),
                twoAt512KIn48G.fitsConfiguredBudget());
    }

    @Test
    public void pooledKvWithoutSharedPlanSeparatesDuplicationAndFallsBackWhenUnaddressable() {
        ExecutionPolicy policy =
                ExecutionPolicy.builder()
                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(512)
                        .build();
        // Addressable pooled context: 52 layers x 256 kvDim x (2*16_384 + 16) <= Integer.MAX_VALUE.
        MuseGlimmerConfiguration muse16K =
                new MuseGlimmerConfiguration(
                        "Q8_0",
                        6656,
                        19968,
                        52,
                        32,
                        2,
                        128,
                        202048,
                        ONE_MILLION,
                        16_384,
                        1e-5f,
                        500000f,
                        2048,
                        4,
                        0.19611613f,
                        20f);
        KeyValueReservation pooledTwo =
                new KeyValueReservation(2, true, KeyValueReservation.BLOCK_SIZE_TOKENS, true);
        BatchPrefillWorkspace ws16K =
                MuseGlimmerLayersBatchPrefillMMA.workspace(
                        muse16K, DataType.Q4_K, 512, policy, true);

        MemoryPlan unsharedPlans =
                TornadoMemoryModel.predict(
                        Q4K_FOOTPRINT,
                        muse16K,
                        policy,
                        HIP_R9700,
                        48L << 30,
                        pooledTwo,
                        Optional.of(ws16K),
                        0L,
                        false);
        MemoryPlan sharedPlan =
                TornadoMemoryModel.predict(
                        Q4K_FOOTPRINT,
                        muse16K,
                        policy,
                        HIP_R9700,
                        48L << 30,
                        pooledTwo,
                        Optional.of(ws16K),
                        0L,
                        true);

        assertEquals(
                2L * Q4K_FOOTPRINT.perLayerBytes(),
                bytesOf(unsharedPlans, BufferClass.WEIGHTS_PER_LAYER));
        assertEquals(
                Q4K_FOOTPRINT.perLayerBytes(), bytesOf(sharedPlan, BufferClass.WEIGHTS_PER_LAYER));
        // Pooled KV keeps logical storage counted once while multiplicity reports the per-plan
        // device duplication for unshared legacy plans.
        MemoryComponent sharedKv =
                sharedPlan.components().stream()
                        .filter(c -> c.bufferClass() == BufferClass.KV_CACHE)
                        .findFirst()
                        .orElseThrow();
        MemoryComponent unsharedKv =
                unsharedPlans.components().stream()
                        .filter(c -> c.bufferClass() == BufferClass.KV_CACHE)
                        .findFirst()
                        .orElseThrow();
        assertEquals(sharedKv.logicalBytes(), unsharedKv.logicalBytes());
        assertEquals(1, sharedKv.multiplicity());
        assertEquals(2, unsharedKv.multiplicity());
        assertEquals(sharedKv.logicalBytes(), unsharedKv.duplicationBytes());
        assertEquals(2L * sharedKv.predictedBytes(), unsharedKv.predictedBytes());

        // When the requested pool exceeds int-indexed capacity (1M x 2 sessions), DelegatingModel
        // deterministically falls back to private caches, so preflight charges private KV (not 2x
        // an unallocatable pool) and defaults the 8-arg overload to independent plans.
        BatchPrefillWorkspace ws1M =
                MuseGlimmerLayersBatchPrefillMMA.workspace(
                        MUSE_1M, DataType.Q4_K, 512, policy, true);
        MemoryPlan fallbackPlan =
                TornadoMemoryModel.predict(
                        Q4K_FOOTPRINT,
                        MUSE_1M,
                        policy,
                        HIP_R9700,
                        48L << 30,
                        pooledTwo,
                        Optional.of(ws1M),
                        0L);
        MemoryComponent fallbackKv =
                fallbackPlan.components().stream()
                        .filter(c -> c.bufferClass() == BufferClass.KV_CACHE)
                        .findFirst()
                        .orElseThrow();
        long expectedOneSessionKv = (13L * ONE_MILLION + 39L * 2688L) * 256L * 2L * Short.BYTES;
        assertEquals(2L * expectedOneSessionKv, fallbackKv.logicalBytes());
        assertEquals(1, fallbackKv.multiplicity());
        MemoryComponent wsComponent =
                fallbackPlan.components().stream()
                        .filter(c -> c.name().startsWith("batched prefill workspace"))
                        .findFirst()
                        .orElseThrow();
        assertEquals(2, wsComponent.multiplicity());
    }
}

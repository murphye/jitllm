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
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import java.util.Optional;
import org.beehive.jitllm.backend.tornado.Fp16KeyValueSupport.Combination;
import org.beehive.jitllm.backend.tornado.plan.ExecutionMode;
import org.beehive.jitllm.backend.tornado.plan.LlamaPlanProvider;
import org.beehive.jitllm.backend.tornado.plan.Qwen35PlanProvider;
import org.beehive.jitllm.backend.tornado.plan.Qwen4ExpPlanProvider;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspaces;
import org.beehive.jitllm.inference.state.Qwen35State;
import org.beehive.jitllm.inference.state.Qwen4ExpState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.backend.Device;
import org.beehive.jitllm.runtime.backend.DeviceCapabilities;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.backend.DeviceId;
import org.beehive.jitllm.runtime.memory.KeyValueReservation;
import org.beehive.jitllm.runtime.memory.MemoryPlan;
import org.beehive.jitllm.runtime.memory.WeightFootprint;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.policy.StorageOptions;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

/**
 * Class A tests for {@code qwen4exp} 1M-context hardening: tiled indexer score scratch, per-layer
 * Q8_0 / FP16 KV storage, stage-scoped KV layer allocation, and {@link TornadoMemoryModel}
 * preflight accounting.
 */
public class Qwen4ExpLongContextPreflightTest {

    private String prevFp32;
    private String prevFp16;
    private String prevQ8;

    @Before
    public void saveSystemProperties() {
        prevFp32 = System.getProperty(StorageOptions.FP32_PROPERTY);
        prevFp16 = System.getProperty(StorageOptions.LEGACY_FP16_PROPERTY);
        prevQ8 = System.getProperty(StorageOptions.Q8_0_PROPERTY);
    }

    @After
    public void restoreSystemProperties() {
        restore(StorageOptions.FP32_PROPERTY, prevFp32);
        restore(StorageOptions.LEGACY_FP16_PROPERTY, prevFp16);
        restore(StorageOptions.Q8_0_PROPERTY, prevQ8);
    }

    private static void restore(String key, String value) {
        if (value == null) {
            System.clearProperty(key);
        } else {
            System.setProperty(key, value);
        }
    }

    /** Exact geometry of Qwen4-35B-A3B at 1M context (40 trunk layers, 10 attention layers). */
    private static Qwen35Configuration qwen435bConfig(int context) {
        return new Qwen35Configuration(
                        "Q8_0",
                        2048,
                        512,
                        40,
                        0,
                        16,
                        2,
                        256,
                        256,
                        4,
                        4,
                        128,
                        16,
                        32,
                        4096,
                        64,
                        248320,
                        1_048_576,
                        context,
                        1e-6f,
                        10_000_000f)
                .withDenseAttentionLimit(2048);
    }

    private static Qwen4ExpHyperparameters qwen435bHp() {
        int[] ratios = new int[40];
        for (int l = 0; l < 40; l++) {
            ratios[l] = (l + 1) % 4 == 0 ? 4 : 0;
        }
        return new Qwen4ExpHyperparameters(
                4,
                256,
                4,
                128,
                2048,
                ratios,
                1,
                3,
                2,
                4,
                0,
                128,
                new long[] {1, 2, 3},
                new long[] {0, 10, 20, 30},
                new long[] {10, 10, 10, 10});
    }

    @Test
    public void storageOptionsParsesQ8AndRejectsConflicts() {
        prevFp32 = System.getProperty(StorageOptions.FP32_PROPERTY);
        prevFp16 = System.getProperty(StorageOptions.LEGACY_FP16_PROPERTY);
        prevQ8 = System.getProperty(StorageOptions.Q8_0_PROPERTY);

        System.clearProperty(StorageOptions.FP32_PROPERTY);
        System.clearProperty(StorageOptions.LEGACY_FP16_PROPERTY);
        System.setProperty(StorageOptions.Q8_0_PROPERTY, "true");

        StorageOptions opts = StorageOptions.fromSystemProperties();
        assertEquals(DataType.Q8_0, opts.keyValueRepresentation());
        assertTrue(opts.usesQ8_0KeyValueCache());
        assertFalse(opts.usesFp16KeyValueCache());

        System.setProperty(StorageOptions.FP32_PROPERTY, "true");
        boolean threw = false;
        try {
            StorageOptions.fromSystemProperties();
        } catch (IllegalArgumentException expected) {
            threw = true;
        }
        assertTrue("conflicting fp32 + q8_0 properties must throw", threw);
    }

    @Test
    public void tiledIndexerScoreScratchCapsAt64RowsAndPreventsOverflow() {
        Qwen35Configuration cfg = qwen435bConfig(1_048_576);
        Qwen4ExpHyperparameters hp = qwen435bHp();
        int blocks = hp.indexBlocks(40, 1_048_576);
        assertEquals(262_145, blocks);

        // At batch=2048, untiled scoresBatch would be 2048 * 262,145 * 4 = 2.0 GiB;
        // at batch=8192 it would overflow int32. Tiling caps at 64 rows = 64 MiB.
        assertEquals(
                TornadoWorkspaces.QWEN4_INDEX_SCORE_TILE_ROWS * blocks,
                TornadoWorkspaces.qwen4IndexScoresElements(2048, blocks));
        assertEquals(
                TornadoWorkspaces.QWEN4_INDEX_SCORE_TILE_ROWS * blocks,
                TornadoWorkspaces.qwen4IndexScoresElements(8192, blocks));
        assertEquals(32 * blocks, TornadoWorkspaces.qwen4IndexScoresElements(32, blocks));
    }

    @Test
    public void stageScopedPerLayerQ8KvAllocatesOnlyStageLayers() {
        // Use a compact context so the unit test allocates < 20 MiB while exercising the exact
        // per-layer Q8_0 allocation and stage KV-layer range slicing.
        Qwen35Configuration cfg = qwen435bConfig(4096);
        Qwen35Experts experts = new Qwen35Experts(256, 8, 512, 512);
        Qwen4ExpHyperparameters hp = qwen435bHp();

        Qwen4ExpState stage0 =
                State.withStorageOptions(
                        StorageOptions.q8_0(),
                        () ->
                                State.withKeyValueLayerRange(
                                        0,
                                        20,
                                        () ->
                                                State.withPrefillBatchSize(
                                                        128,
                                                        () ->
                                                                Qwen35State.withDeviceArrays(
                                                                        true,
                                                                        () ->
                                                                                new Qwen4ExpState(
                                                                                        cfg,
                                                                                        experts, hp,
                                                                                        128)))));
        assertTrue(stage0.usesQ8_0KeyValueCache());
        assertTrue(stage0.usesPerLayerKeyValueCache());
        assertFalse(stage0.usesFp16KeyValueCache());
        assertNull(stage0.workspace.wrapKeyCache);
        assertNull(stage0.workspace.wrapKeyCacheFP16);
        assertEquals(10, stage0.workspace.wrapKeyCacheQ8PerLayer.length);
        // Layers 0..19 contain 5 attention layers (kvLayer 0..4); 5..9 stay null on stage 0.
        for (int kv = 0; kv < 5; kv++) {
            assertNotNull(
                    "stage 0 must own kv layer " + kv, stage0.workspace.wrapKeyCacheQ8PerLayer[kv]);
            assertEquals(
                    4096 * (512 / 32) * 34, stage0.workspace.wrapKeyCacheQ8PerLayer[kv].getSize());
        }
        for (int kv = 5; kv < 10; kv++) {
            assertNull(
                    "stage 0 must not allocate kv layer " + kv,
                    stage0.workspace.wrapKeyCacheQ8PerLayer[kv]);
        }
        // Tiled scores batch must be 64 * blocks (not 128 * blocks).
        int blocks = hp.indexBlocks(40, 4096);
        assertEquals(64 * blocks, stage0.workspace.wrapIndexScoresBatch.getSize());
        // Host keyCache is skipped on device sessions.
        assertNull(stage0.keyCache[3]);
    }

    @Test
    public void memoryModelAccountsFor1MQwen4IndexerWorkspaceAndQ8VsFp16Kv() {
        Qwen35Configuration cfg = qwen435bConfig(1_048_576);
        Qwen4ExpHyperparameters hp = qwen435bHp();
        WeightFootprint weights = new WeightFootprint(19_500_000_000L, 40 * 16, 1_200_000_000L, 3);
        ExecutionPolicy policy =
                ExecutionPolicy.builder()
                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(2048)
                        .build();
        Device device =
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

        long extraState = Qwen4ExpPlanProvider.deviceStateBytes(cfg, hp);
        // wrapIndexBlockKeys alone at 1M ctx is 10 * 262,145 * 128 * 4 = 1,342,182,400 bytes (~1.25
        // GiB).
        assertTrue(
                "extra device state must include 1.25 GiB index block keys",
                extraState > 1_340_000_000L);

        BatchPrefillWorkspace ws =
                Qwen4ExpPlanProvider.batchPrefillWorkspace(cfg, hp, DataType.IQ4_XS, 2048, policy);
        // Tiled score scratch (~64 MiB) + HC/PLE chunk buffers (~535 MiB) stay ~603 MB, vs >2.6 GiB
        // untiled.
        assertTrue(
                "tiled batch workspace should include 64 MiB score tile",
                ws.perChunkBytes() > 67_000_000L);
        assertTrue(
                "tiled batch workspace should stay well below untiled 2.15 GB score buffer",
                ws.perChunkBytes() < 700_000_000L);

        KeyValueReservation fp16Kv = KeyValueReservation.singlePrivate(DataType.F16);
        KeyValueReservation q8Kv = KeyValueReservation.singlePrivate(DataType.Q8_0);

        // 10 KV layers * 1,048,576 * 512 = 5,368,709,120 elements per array.
        long elements = cfg.keyValueElements(fp16Kv, 2048);
        assertEquals(20L * (1L << 30), fp16Kv.keyAndValueBytes(elements));
        assertEquals(10L * (1L << 30) + 640L * (1L << 20), q8Kv.keyAndValueBytes(elements));

        MemoryPlan planFp16 =
                TornadoMemoryModel.predict(
                        weights,
                        cfg,
                        policy,
                        device,
                        64L << 30,
                        fp16Kv,
                        Optional.of(ws),
                        0L,
                        false,
                        SpeculativeMemoryFootprint.NONE,
                        extraState);
        MemoryPlan planQ8 =
                TornadoMemoryModel.predict(
                        weights,
                        cfg,
                        policy,
                        device,
                        32L << 30,
                        q8Kv,
                        Optional.of(ws),
                        0L,
                        false,
                        SpeculativeMemoryFootprint.NONE,
                        extraState);

        assertTrue(planFp16.assumptions().contains("kv FP16"));
        assertTrue(planQ8.assumptions().contains("kv Q8_0"));
        long expectedKvDelta = fp16Kv.keyAndValueBytes(elements) - q8Kv.keyAndValueBytes(elements);
        long expectedBatchDelta =
                cfg.additionalBatchWorkspaceBytes(2048, DataType.F16)
                        - cfg.additionalBatchWorkspaceBytes(2048, DataType.Q8_0);
        assertTrue("Q8_0 preflight must omit FP16 attention scratch", expectedBatchDelta > 0);
        assertEquals(
                expectedKvDelta + expectedBatchDelta,
                planFp16.predictedBudgetBytes() - planQ8.predictedBudgetBytes());
        // Representation-aware addressing lifts the flat-array 419k ceiling to >1M for FP16/Q8_0.
        assertTrue(cfg.largestAddressablePrivateContext(16, 2048, DataType.F16) >= 1_048_576);
        assertTrue(cfg.largestAddressablePrivateContext(16, 2048, DataType.Q8_0) >= 1_048_576);
        assertEquals(419_424, cfg.largestAddressablePrivateContext(16, 2048, DataType.F32));
        assertTrue(
                planQ8.components().stream()
                        .anyMatch(
                                c ->
                                        c.name().contains("indexer")
                                                && c.predictedBytes() == extraState));
    }

    @Test
    public void q8KvAdmissionAllowsQwen35AndQwen4ExpOnWarpShuffleGpuBackendsOnly() {
        Combination qwen4 =
                new Combination(
                        "qwen4exp",
                        DataType.IQ4_XS,
                        ExecutionMode.BATCH_PREFILL_DECODE,
                        BackendId.of("hip"),
                        true,
                        true,
                        true);
        Combination qwen35 =
                new Combination(
                        "qwen35",
                        DataType.Q8_0,
                        ExecutionMode.BATCH_PREFILL_DECODE,
                        BackendId.of("hip"),
                        true,
                        true,
                        true);
        Combination qwen35OpenCl =
                new Combination(
                        "qwen35",
                        DataType.Q8_0,
                        ExecutionMode.STANDARD,
                        BackendId.OPENCL,
                        false,
                        false,
                        false);
        Combination qwen4Cpu =
                new Combination(
                        "qwen4exp",
                        DataType.IQ4_XS,
                        ExecutionMode.STANDARD,
                        BackendId.CPU,
                        false,
                        false,
                        false);
        Combination llama =
                new Combination(
                        "llama",
                        DataType.Q8_0,
                        ExecutionMode.BATCH_PREFILL_DECODE,
                        BackendId.of("hip"),
                        true,
                        true,
                        true);
        assertTrue(new Qwen4ExpPlanProvider().q8_0KeyValueUnsupported(qwen4).isEmpty());
        assertTrue(new Qwen35PlanProvider().q8_0KeyValueUnsupported(qwen35).isEmpty());
        assertTrue(new Qwen35PlanProvider().q8_0KeyValueUnsupported(qwen35OpenCl).isPresent());
        assertTrue(new Qwen4ExpPlanProvider().q8_0KeyValueUnsupported(qwen4Cpu).isPresent());
        assertTrue(new LlamaPlanProvider().q8_0KeyValueUnsupported(llama).isPresent());
    }

    @Test
    public void q8KvAllocationRejectsUnsupportedHeadWidths() {
        // Two 80-wide heads give kvDim=160 (multiple of 32), but headSize=80 is not a multiple of
        // 32.
        Qwen35Configuration badHead =
                new Qwen35Configuration(
                        "Q8_0", 256, 256, 4, 0, 4, 2, 80, 80, 4, 4, 64, 4, 4, 256, 32, 256, 128,
                        128, 1e-6f, 10000f);
        boolean threw = false;
        try {
            State.withStorageOptions(
                    StorageOptions.q8_0(),
                    () -> Qwen35State.withDeviceArrays(true, () -> new Qwen35State(badHead, 1)));
        } catch (IllegalArgumentException expected) {
            threw = true;
        }
        assertTrue("headSize=80 must be rejected for Q8_0 KV", threw);
    }

    @Test
    public void stageScopedIndexerAllocatesOnlyStageSparseLayers() {
        Qwen35Configuration cfg = qwen435bConfig(4096);
        Qwen4ExpHyperparameters hp = qwen435bHp();
        Qwen35Experts experts = new Qwen35Experts(8, 2, 512, 512);
        Qwen4ExpState stage0 =
                State.withKeyValueLayerRange(
                        0,
                        20,
                        () ->
                                Qwen35State.withDeviceArrays(
                                        true, () -> new Qwen4ExpState(cfg, experts, hp, 1)));
        Qwen4ExpState stage1 =
                State.withKeyValueLayerRange(
                        20,
                        40,
                        () ->
                                Qwen35State.withDeviceArrays(
                                        true, () -> new Qwen4ExpState(cfg, experts, hp, 1)));
        Qwen4ExpState noSparse =
                State.withKeyValueLayerRange(
                        0,
                        3,
                        () ->
                                Qwen35State.withDeviceArrays(
                                        true, () -> new Qwen4ExpState(cfg, experts, hp, 1)));
        int blocks = hp.indexBlocks(40, 4096);
        assertTrue(blocks > 0);
        int ratio = hp.largestCompressRatio(40);
        // 40 layers / 4 = 10 sparse layers total -> 5 per stage, not 10!
        assertEquals(
                5 * blocks * hp.indexerHeadDim(), stage0.workspace.wrapIndexBlockKeys.getSize());
        assertEquals(
                5 * blocks * hp.indexerHeadDim(), stage1.workspace.wrapIndexBlockKeys.getSize());
        assertEquals(5 * ratio * hp.indexerHeadDim(), stage0.workspace.wrapIndexRing.getSize());
        assertEquals(5 * ratio * hp.indexerHeadDim(), stage1.workspace.wrapIndexRing.getSize());
        assertNull(noSparse.workspace.wrapIndexBlockKeys);
        assertNull(noSparse.workspace.wrapIndexRing);
    }

    @Test
    public void denseQwen35Fp16BoundedByBatchedAttentionScoreCapacity() {
        // Dense Qwen3.8-27B geometry (24 heads, denseAttentionLimit = MAX_VALUE):
        // at batch=512, 24*512 = 12,288 rows -> max score keys = 174,720 < 262,144.
        Qwen35Configuration dense27b =
                new Qwen35Configuration(
                        "Q4_0",
                        5120,
                        17408,
                        64,
                        0,
                        24,
                        4,
                        256,
                        256,
                        4,
                        4,
                        128,
                        16,
                        48,
                        6144,
                        64,
                        248320,
                        262_144,
                        262_144,
                        1e-6f,
                        10_000_000f);
        int singleFp16 = dense27b.largestAddressablePrivateContext(16, 1, DataType.F16);
        int batchFp16 = dense27b.largestAddressablePrivateContext(16, 512, DataType.F16);
        int batchQ8 = dense27b.largestAddressablePrivateContext(16, 512, DataType.Q8_0);
        assertTrue("single-token FP16 reaches 262k: " + singleFp16, singleFp16 >= 262_144);
        assertTrue(
                "dense batch=512 FP16 must be bounded by score array (<262k), got " + batchFp16,
                batchFp16 < 262_144 && batchFp16 == 174_720);
        assertTrue(
                "Q8_0 streams attention without score matrix (>=262k): " + batchQ8,
                batchQ8 >= 262_144);

        // Sparse Qwen4-35B (denseAttentionLimit=2048) stays >= 1M even at batch=512!
        Qwen35Configuration sparse4 = qwen435bConfig(1_048_576);
        assertTrue(sparse4.largestAddressablePrivateContext(16, 512, DataType.F16) >= 1_048_576);
    }

    @Test
    public void perLayerKvElementsExcludeUnusedNextnBlocks() {
        // 40 trunk layers (10 attending) + 1 unused NextN/MTP block -> 11 total keyValueLayerCount,
        // but per-layer FP16 (at 1M) and Q8_0 allocate only the 10 trunk attention layers.
        Qwen35Configuration withMtp1M =
                new Qwen35Configuration(
                                "Q8_0",
                                2048,
                                512,
                                40,
                                1,
                                16,
                                2,
                                256,
                                256,
                                4,
                                4,
                                128,
                                16,
                                32,
                                4096,
                                64,
                                248320,
                                1_048_576,
                                1_048_576,
                                1e-6f,
                                10_000_000f)
                        .withDenseAttentionLimit(2048);
        assertEquals(10, withMtp1M.numberOfAttentionLayers());
        assertEquals(11, withMtp1M.keyValueLayerCount());
        long expectedTrunkElems = 1_048_576L * 10L * 512L;
        KeyValueReservation fp16Res =
                new KeyValueReservation(
                        1, false, KeyValueReservation.BLOCK_SIZE_TOKENS, DataType.F16);
        KeyValueReservation q8Res =
                new KeyValueReservation(
                        1, false, KeyValueReservation.BLOCK_SIZE_TOKENS, DataType.Q8_0);
        assertEquals(expectedTrunkElems, withMtp1M.keyValueElements(fp16Res, 512));
        assertEquals(expectedTrunkElems, withMtp1M.keyValueElements(q8Res, 512));

        // At short context (8192), flat FP16 keeps all 11 layers via fillKvFields.
        Qwen35Configuration withMtp8k =
                new Qwen35Configuration(
                                "Q8_0",
                                2048,
                                512,
                                40,
                                1,
                                16,
                                2,
                                256,
                                256,
                                4,
                                4,
                                128,
                                16,
                                32,
                                4096,
                                64,
                                248320,
                                1_048_576,
                                8192,
                                1e-6f,
                                10_000_000f)
                        .withDenseAttentionLimit(2048);
        assertEquals(8192L * 11L * 512L, withMtp8k.keyValueElements(fp16Res, 512));
        assertEquals(8192L * 10L * 512L, withMtp8k.keyValueElements(q8Res, 512));
    }

    @Test
    public void hybridQwen4FragmentWeightCountMatchesActualLayers() {
        Qwen35Configuration cfg = qwen435bConfig(1_048_576);
        Qwen4ExpHyperparameters hp = qwen435bHp();
        long hybrid = Qwen4ExpPlanProvider.hybridQ8FragmentWeights(cfg, hp);
        assertTrue("hybrid trunk/HC weight count must be positive", hybrid > 0L);
        assertTrue(
                "hybrid weight count ("
                        + hybrid
                        + ") must reflect hybrid layers, not dense formula ("
                        + cfg.projectionWeights()
                        + ")",
                hybrid != cfg.projectionWeights());
    }

    @Test
    public void continuousBatchingRejectsQ8_0KeyValueCache() {
        System.setProperty(StorageOptions.Q8_0_PROPERTY, "true");
        boolean rejected = false;
        try {
            new org.beehive.jitllm.server.EngineInferenceService(null, 4, 16, 4096, 0, null);
        } catch (IllegalArgumentException e) {
            assertTrue(
                    "expected GPUL-CFG-002 message, got: " + e.getMessage(),
                    e.getMessage().contains("continuous batching"));
            rejected = true;
        }
        assertTrue("EngineInferenceService must refuse Q8_0 KV cache", rejected);
    }
}

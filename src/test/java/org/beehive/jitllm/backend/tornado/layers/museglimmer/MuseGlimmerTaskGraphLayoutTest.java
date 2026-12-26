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
package org.beehive.jitllm.backend.tornado.layers.museglimmer;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.layers.PrefillFamily;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.tensor.Q4_KTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensorLoader;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.MuseGlimmerLayerWeights;
import org.beehive.jitllm.inference.weights.tornado.MuseGlimmerTornadoWeights;
import org.beehive.jitllm.model.loader.RopeFrequencies;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.backend.Device;
import org.beehive.jitllm.runtime.backend.DeviceCapabilities;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.backend.DeviceId;
import org.beehive.jitllm.runtime.kv.KvCacheManager;
import org.beehive.jitllm.runtime.kv.KvLease;
import org.beehive.jitllm.runtime.kv.KvStorage;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.policy.StorageOptions;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.junit.Test;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;

/**
 * Verifies Muse Glimmer's split sliding-ring + per-layer global KV state allocation and TaskGraph
 * wiring (single-token, batched prefill MMA and SIMD-group with {@link PrefillFamily} narrowing,
 * decode activation, decode layers, and decode logits) without requiring an accelerator.
 */
public class MuseGlimmerTaskGraphLayoutTest {

    private static final Device SIMULATED_GPU =
            new Device() {
                @Override
                public DeviceId id() {
                    return DeviceId.of(BackendId.CUDA, "0");
                }

                @Override
                public DeviceCapabilities capabilities() {
                    return DeviceCapabilities.of(
                            DeviceCapability.TENSOR_CORE_MMA,
                            DeviceCapability.SHUFFLE_REDUCED_FP16_GEMV,
                            DeviceCapability.SPLIT_KV_ATTENTION,
                            DeviceCapability.SINGLE_PASS_RMS);
                }

                @Override
                public String displayName() {
                    return "simulated tensor-core GPU";
                }
            };

    private static final int DIM = 256;
    private static final int HIDDEN = 256;
    private static final int LAYERS = 8; // 6 sliding + 2 global
    private static final int HEADS = 2;
    private static final int KV_HEADS = 1;
    private static final int HEAD_SIZE = 128;
    private static final int VOCAB = 256;
    private static final int WINDOW = 32;
    private static final int CONTEXT = 512;

    private static MuseGlimmerConfiguration config() {
        return new MuseGlimmerConfiguration(
                "Q8_0", DIM, HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_SIZE, VOCAB, CONTEXT, CONTEXT,
                1e-5f, 500000f, WINDOW, 4, 0.25f, 20f);
    }

    private static TornadoTensor f32(int size) {
        return TornadoTensorLoader.fromFloats(new float[size]);
    }

    private static TornadoTensor q4k(int size) {
        return new Q4_KTornadoTensor(
                new ByteArray((size / Q4_KTornadoTensor.QK_K) * Q4_KTornadoTensor.BLOCK_BYTES),
                Shape.of(size));
    }

    private static TornadoTensor[] f32Layers(int size) {
        TornadoTensor[] out = new TornadoTensor[LAYERS];
        for (int i = 0; i < LAYERS; i++) {
            out[i] = f32(size);
        }
        return out;
    }

    private static TornadoTensor[] q4kLayers(int size) {
        TornadoTensor[] out = new TornadoTensor[LAYERS];
        for (int i = 0; i < LAYERS; i++) {
            out[i] = q4k(size);
        }
        return out;
    }

    private static MuseGlimmerTornadoWeights dummyWeights(MuseGlimmerConfiguration c) {
        int qDim = c.queryDim();
        int kvDim = c.kvDim();
        MuseGlimmerLayerWeights<TornadoTensor> extra =
                new MuseGlimmerLayerWeights<>(
                        q4kLayers(qDim * DIM),
                        f32Layers(HEAD_SIZE),
                        f32Layers(HEAD_SIZE),
                        f32Layers(DIM),
                        f32Layers(DIM));
        return new MuseGlimmerTornadoWeights(
                q4k(VOCAB * DIM),
                f32Layers(DIM),
                q4kLayers(qDim * DIM),
                q4kLayers(kvDim * DIM),
                q4kLayers(kvDim * DIM),
                q4kLayers(DIM * qDim),
                f32Layers(DIM),
                q4kLayers(HIDDEN * DIM),
                q4kLayers(DIM * HIDDEN),
                q4kLayers(HIDDEN * DIM),
                extra,
                f32(DIM),
                TornadoTensorLoader.fromFloats(
                        RopeFrequencies.precomputeInverseFrequencies(HEAD_SIZE, c.ropeTheta())),
                f32(1),
                q4k(VOCAB * DIM),
                DataType.Q4_K);
    }

    @Test
    public void deviceStateSkipsHostCachesAndSplitsSlidingFromGlobalCaches() {
        MuseGlimmerConfiguration c = config();
        MuseGlimmerState state =
                State.withStorageOptions(
                        StorageOptions.fp16(),
                        () ->
                                State.withPrefillBatchSize(
                                        256,
                                        () ->
                                                MuseGlimmerState.withDeviceArrays(
                                                        true, () -> new MuseGlimmerState(c, -1))));
        assertTrue(state.usesFp16KeyValueCache());
        assertNull(state.keyCache);
        assertNull(state.valueCache);
        assertNull(state.att);
        assertNull(state.workspace.wrapAtt);
        assertNull(state.workspace.wrapKeyCacheFP16);

        var hybrid = state.workspace.hybridKv;
        assertNotNull(hybrid);
        assertNotNull(hybrid.slidingKeyCacheFP16());
        assertNotNull(hybrid.slidingValueCacheFP16());
        assertNotNull(hybrid.slidingBlockTable());
        assertEquals(2, hybrid.globalKeyCachesFP16().length);
        assertEquals(2, hybrid.globalValueCachesFP16().length);
        assertNotNull(state.workspace.wrapBlockTable);

        // Ring table wraps modulo ringBlocks; global table is identity.
        int blockSize = c.privateBlockSize();
        int ringBlocks = c.deviceSlidingCacheCapacity(256, blockSize) / blockSize;
        int totalBlocks = CONTEXT / blockSize;
        assertEquals(totalBlocks, state.workspace.wrapBlockTable.getSize());
        assertEquals(totalBlocks, hybrid.slidingBlockTable().getSize());
        for (int b = 0; b < totalBlocks; b++) {
            assertEquals(b, state.workspace.wrapBlockTable.get(b));
            assertEquals(b % ringBlocks, hybrid.slidingBlockTable().get(b));
        }

        // FP32 KV request leaves FP16 device arrays null so layers refuse clearly.
        MuseGlimmerState fp32 =
                State.withStorageOptions(
                        StorageOptions.fp32(),
                        () ->
                                MuseGlimmerState.withDeviceArrays(
                                        true, () -> new MuseGlimmerState(c, -1)));
        assertFalse(fp32.usesFp16KeyValueCache());

        // Host-only CPU states report their actual host tensor precision (FP16 vs FP32).
        MuseGlimmerState cpuFp16 =
                State.withStorageOptions(
                        StorageOptions.fp16(),
                        () ->
                                MuseGlimmerState.withDeviceArrays(
                                        false, () -> new MuseGlimmerState(c, -1)));
        assertNull(cpuFp16.workspace.wrapX);
        assertTrue(cpuFp16.usesFp16KeyValueCache());

        MuseGlimmerState cpuFp32 =
                State.withStorageOptions(
                        StorageOptions.fp32(),
                        () ->
                                MuseGlimmerState.withDeviceArrays(
                                        false, () -> new MuseGlimmerState(c, -1)));
        assertNull(cpuFp32.workspace.wrapX);
        assertFalse(cpuFp32.usesFp16KeyValueCache());
    }

    @Test(expected = UnsupportedOperationException.class)
    public void stateRejectsStorageBackedPooledKvLease() {
        MuseGlimmerConfiguration c = config();
        try (KvCacheManager manager = KvCacheManager.sizedFor(2, CONTEXT, 16, 1024)) {
            manager.attach(
                    new KvStorage() {
                        @Override
                        public void publishBlockTable(int[] blockTable) {}

                        @Override
                        public int blockSizeTokens() {
                            return 16;
                        }

                        @Override
                        public int blocksPerSlot() {
                            return CONTEXT / 16;
                        }

                        @Override
                        public long bytesPerBlock() {
                            return 1024L;
                        }

                        @Override
                        public void close() {}
                    });
            try (KvLease lease = manager.acquire(CONTEXT)) {
                MuseGlimmerState.withDeviceArrays(true, () -> new MuseGlimmerState(c, -1, lease));
            }
        }
    }

    @Test(expected = UnsupportedOperationException.class)
    public void mmaPrefillRejectsFp32KvBeforeAssemblingGraphs() {
        TornadoDevices.building(
                SIMULATED_GPU,
                () -> {
                    MuseGlimmerConfiguration c = config();
                    MuseGlimmerTornadoWeights weights = dummyWeights(c);
                    MuseGlimmerState fp32 =
                            State.withStorageOptions(
                                    StorageOptions.fp32(),
                                    () ->
                                            State.withPrefillBatchSize(
                                                    256,
                                                    () ->
                                                            MuseGlimmerState.withDeviceArrays(
                                                                    true,
                                                                    () ->
                                                                            new MuseGlimmerState(
                                                                                    c, -1))));
                    PrefillFamily.primary()
                            .build(
                                    fp32.workspace,
                                    () ->
                                            new MuseGlimmerLayersBatchPrefillMMA(
                                                    fp32, weights, c, 256));
                    return null;
                });
    }

    @Test
    public void singleTokenAndBatchedPrefillDecodeGraphsAssembleCleanlyIncludingNarrowFamily() {
        TornadoDevices.building(
                SIMULATED_GPU,
                () -> {
                    MuseGlimmerConfiguration c = config();
                    MuseGlimmerTornadoWeights weights = dummyWeights(c);
                    ExecutionPolicy policy =
                            ExecutionPolicy.builder()
                                    .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                                    .prefillBatchSize(256)
                                    .build();

                    MuseGlimmerState state =
                            State.withStorageOptions(
                                    StorageOptions.fp16(),
                                    () ->
                                            State.withPrefillBatchSize(
                                                    256,
                                                    () ->
                                                            MuseGlimmerState.withDeviceArrays(
                                                                    true,
                                                                    () ->
                                                                            new MuseGlimmerState(
                                                                                    c, -1))));
                    state.resolveExecutionPolicy(policy);

                    // Single-token plan graphs + grids
                    GridScheduler singleScheduler = new GridScheduler();
                    MuseGlimmerActivation singleAct =
                            MuseGlimmerActivation.single(state, weights, c);
                    singleAct.updateGridScheduler(singleScheduler);
                    MuseGlimmerLayers singleLayers =
                            new MuseGlimmerLayers(state, weights, c, SchedulerType.NVIDIA);
                    singleLayers.updateGridScheduler(singleScheduler);
                    MuseGlimmerLogits.Single singleLogits =
                            new MuseGlimmerLogits.Single(
                                    state,
                                    weights,
                                    c,
                                    singleLayers.getLastFFNLayerTaskGraphID(),
                                    SchedulerType.NVIDIA);
                    singleLogits.updateGridScheduler(singleScheduler);
                    assertFalse(singleLayers.getFFNLayerImmutableTaskGraphs().isEmpty());

                    // Metal/SIMD-group batched prefill (primary + narrow)
                    GridScheduler batchScheduler = new GridScheduler();
                    PrefillFamily primary = PrefillFamily.primary();
                    MuseGlimmerLayersBatchPrefill primaryPrefill =
                            primary.build(
                                    state.workspace,
                                    () ->
                                            new MuseGlimmerLayersBatchPrefill(
                                                    state, weights, c, 256));
                    primaryPrefill.updateGridScheduler(batchScheduler);
                    assertEquals(LAYERS, primaryPrefill.getLayerImmutableTaskGraphs().size());

                    PrefillFamily narrow = primary.narrow(128, primaryPrefill);
                    MuseGlimmerLayersBatchPrefill narrowPrefill =
                            narrow.build(
                                    state.workspace,
                                    () ->
                                            new MuseGlimmerLayersBatchPrefill(
                                                    state, weights, c, 128));
                    narrowPrefill.updateGridScheduler(batchScheduler);
                    assertEquals(LAYERS, narrowPrefill.getLayerImmutableTaskGraphs().size());
                    assertEquals(0, narrow.ownArrays());

                    // Tensor-core / HIP MMA batched prefill (primary + narrow) + decode chain
                    GridScheduler mmaScheduler = new GridScheduler();
                    PrefillFamily mmaPrimary = PrefillFamily.primary();
                    MuseGlimmerLayersBatchPrefillMMA primaryMma =
                            mmaPrimary.build(
                                    state.workspace,
                                    () ->
                                            new MuseGlimmerLayersBatchPrefillMMA(
                                                    state, weights, c, 256));
                    primaryMma.updateGridScheduler(mmaScheduler);
                    assertEquals(LAYERS, primaryMma.getLayerImmutableTaskGraphs().size());

                    PrefillFamily mmaNarrow = mmaPrimary.narrow(128, primaryMma);
                    MuseGlimmerLayersBatchPrefillMMA narrowMma =
                            mmaNarrow.build(
                                    state.workspace,
                                    () ->
                                            new MuseGlimmerLayersBatchPrefillMMA(
                                                    state, weights, c, 128));
                    narrowMma.updateGridScheduler(mmaScheduler);
                    assertEquals(LAYERS, narrowMma.getLayerImmutableTaskGraphs().size());
                    assertEquals(0, mmaNarrow.ownArrays());

                    MuseGlimmerActivation decodeAct =
                            MuseGlimmerActivation.afterPrefill(
                                    state, weights, c, primaryMma.getLastLayerTaskGraphID());
                    decodeAct.updateGridScheduler(mmaScheduler);
                    MuseGlimmerLayersDecode decodeLayers =
                            new MuseGlimmerLayersDecode(state, weights, c, SchedulerType.NVIDIA);
                    decodeLayers.updateGridScheduler(mmaScheduler);
                    MuseGlimmerLogits.Decode decodeLogits =
                            new MuseGlimmerLogits.Decode(
                                    state,
                                    weights,
                                    c,
                                    decodeLayers.getLastFFNLayerTaskGraphID(),
                                    SchedulerType.NVIDIA);
                    decodeLogits.updateGridScheduler(mmaScheduler);
                    assertNotNull(decodeLogits.getImmutableTaskGraph());
                    return null;
                });
    }
}

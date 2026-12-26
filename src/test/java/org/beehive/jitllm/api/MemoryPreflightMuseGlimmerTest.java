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
package org.beehive.jitllm.api;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.lowering.LoweredPlanSelection;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.backend.Device;
import org.beehive.jitllm.runtime.backend.DeviceCapabilities;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.backend.DeviceId;
import org.beehive.jitllm.runtime.memory.BufferClass;
import org.beehive.jitllm.runtime.memory.ContextFit;
import org.beehive.jitllm.runtime.memory.MemoryPlan;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.policy.StorageOptions;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.junit.Test;

/**
 * End-to-end facade preflight tests for {@code muse-glimmer} Q4_K files: verifies descriptor-based
 * weight type resolution, MMA workspace inclusion, two-session lower-bound budget admission, and
 * batch-width sliding-ring addressability rejection when selecting a default policy.
 */
public class MemoryPreflightMuseGlimmerTest {

    private static final int ONE_MILLION = 1_048_576;
    private static final int UINT32 = 4;
    private static final int FLOAT32 = 6;
    private static final int STRING = 8;
    private static final int ARRAY = 9;
    private static final int GGML_TYPE_F16 = 1;
    private static final int GGML_TYPE_Q4_K = 12;
    private static final int GGML_TYPE_Q6_K = 14;
    private static final int GGML_TYPE_BF16 = 30;

    private static final Device SIMULATED_CUDA =
            new Device() {
                @Override
                public DeviceId id() {
                    return DeviceId.of(BackendId.CUDA, "0");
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
                    return "simulated tensor-core GPU";
                }
            };

    private static Path writeSyntheticMuseGlimmerGguf(int slidingWindow) throws IOException {
        return writeSyntheticMuseGlimmerGguf(slidingWindow, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K);
    }

    private static Path writeSyntheticMuseGlimmerGguf(
            int slidingWindow, int attnType, int ffnType) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        u32(out, 0x46554747); // GGUF magic
        u32(out, 3); // version
        // 3 tensor descriptors: embedding + one attention projection + one FFN projection.
        u64(out, 3);
        // 15 metadata KV pairs.
        u64(out, 15);

        kvString(out, "general.architecture", "muse-glimmer");
        kvU32(out, "general.file_type", 15); // Q4_K_M
        kvU32(out, "muse-glimmer.block_count", 52);
        kvU32(out, "muse-glimmer.embedding_length", 6656);
        kvU32(out, "muse-glimmer.feed_forward_length", 19968);
        kvU32(out, "muse-glimmer.attention.head_count", 32);
        kvU32(out, "muse-glimmer.attention.head_count_kv", 2);
        kvU32(out, "muse-glimmer.attention.key_length", 128);
        kvU32(out, "muse-glimmer.context_length", ONE_MILLION);
        kvF32(out, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
        kvF32(out, "muse-glimmer.rope.freq_base", 500000f);
        kvU32(out, "muse-glimmer.attention.sliding_window", slidingWindow);
        kvU32(out, "muse-glimmer.attention.sliding_window_pattern", 4);
        kvF32(out, "muse-glimmer.logit_scale", 0.25f);
        kvStringArray(out, "tokenizer.ggml.tokens", new String[] {"<bos>", "<eos>", "a", "b"});

        // Tensor 0: token_embd.weight [6656, 202048] Q4_K (~756 MiB)
        tensorInfo(out, "token_embd.weight", new long[] {6656, 202048}, GGML_TYPE_Q4_K, 0);
        // Tensor 1: blk.0.attn_q.weight [6656, 4096]
        tensorInfo(out, "blk.0.attn_q.weight", new long[] {6656, 4096}, attnType, 0);
        // Tensor 2: blk.0.ffn_gate.weight [6656, 19968]
        tensorInfo(out, "blk.0.ffn_gate.weight", new long[] {6656, 19968}, ffnType, 0);
        out.writeBytes(new byte[64]);

        Path file = Files.createTempFile("muse-glimmer-preflight-", ".gguf");
        file.toFile().deleteOnExit();
        Files.write(file, out.toByteArray());
        return file;
    }

    @Test
    public void describeWeightTypeFollowsKeptTypeRulesForMixedAndBf16Projections()
            throws Exception {
        // Mixed F16 attention + Q4_K FFN matches ModelLoader.keptType -> Q4_K (not F16).
        Path mixed = writeSyntheticMuseGlimmerGguf(2048, GGML_TYPE_F16, GGML_TYPE_Q4_K);
        assertEquals(DataType.Q4_K, ModelLoader.describe(mixed, -1).weightType());

        // BF16 projections materialize as F16 on GPU.
        Path bf16 = writeSyntheticMuseGlimmerGguf(2048, GGML_TYPE_BF16, GGML_TYPE_BF16);
        assertEquals(DataType.F16, ModelLoader.describe(bf16, -1).weightType());

        // Mixed Q4_K / Q6_K resolves to Q4_K weightType but fails uniform layer projection check
        // so preflight selects MMA rather than uniform-Q4_K hipBLASLt.
        Path pureQ4k = writeSyntheticMuseGlimmerGguf(2048, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K);
        Path mixedQ4kQ6k = writeSyntheticMuseGlimmerGguf(2048, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K);
        assertEquals(DataType.Q4_K, ModelLoader.describe(mixedQ4kQ6k, -1).weightType());
        assertTrue(ModelLoader.allLayerProjectionsHaveType(pureQ4k, DataType.Q4_K));
        assertFalse(ModelLoader.allLayerProjectionsHaveType(mixedQ4kQ6k, DataType.Q4_K));
        var mixedCfg = ModelLoader.describe(mixedQ4kQ6k, 4096).configuration();
        TornadoDevices.building(
                SIMULATED_CUDA,
                () -> {
                    ExecutionPolicy nativeBatched =
                            ExecutionPolicy.builder()
                                    .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                                    .prefillBatchSize(512)
                                    .nativeLibraries(true)
                                    .build();
                    var provider =
                            new org.beehive.jitllm.backend.tornado.plan.MuseGlimmerPlanProvider();
                    var nonUniform =
                            provider.batchPrefillWorkspace(
                                    DataType.Q4_K, false, mixedCfg, 512, nativeBatched, true);
                    assertTrue(nonUniform.isPresent());
                    assertFalse(
                            "mixed Q4_K/Q6_K must not select hipBLASLt staging override",
                            nonUniform.get().replacesBatchStaging());
                    return null;
                });
    }

    @Test
    public void q4kPreflightResolvesWeightTypeIncludesWorkspaceAndCapsTwoSessionServer()
            throws Exception {
        Path gguf = writeSyntheticMuseGlimmerGguf(2048);
        assertEquals(DataType.Q4_K, ModelLoader.describe(gguf, -1).weightType());

        ExecutionPolicy batched =
                ExecutionPolicy.builder()
                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(512)
                        .build();
        ModelOptions oneSession =
                ModelOptions.builder().maxConcurrentSessions(1).executionPolicy(batched).build();
        ModelOptions twoSessions =
                ModelOptions.builder().maxConcurrentSessions(2).executionPolicy(batched).build();

        String prevBudget = System.getProperty("tornado.device.memory");
        System.setProperty("tornado.device.memory", "20GB");
        try {
            TornadoDevices.building(
                    SIMULATED_CUDA,
                    () -> {
                        try {
                            MemoryPlan onePlan =
                                    MemoryPreflight.plan(gguf, ONE_MILLION, oneSession);
                            MemoryPlan plan =
                                    MemoryPreflight.plan(gguf, ONE_MILLION, twoSessions);
                            // Q4_K workspace (decoded projections + attention scratch) is charged.
                            assertTrue(
                                    "expected batched prefill workspace for Q4_K file",
                                    plan.components().stream()
                                            .anyMatch(
                                                    c ->
                                                            c.name()
                                                                    .startsWith(
                                                                            "batched prefill"
                                                                                + " workspace")));
                            // Private legacy sessions each upload their own plan's weights and KV.
                            assertEquals(2L * weightBytes(onePlan), weightBytes(plan));
                            // Two 1M private caches (~26.2 GiB) exceed a 20 GiB budget even at
                            // the conservative lower bound, so fits() rejects and search shrinks.
                            assertFalse(
                                    MemoryPreflight.fits(gguf, ONE_MILLION, twoSessions, batched));
                            ContextFit fit =
                                    MemoryPreflight.largestFittingContext(gguf, twoSessions);
                            assertEquals(ContextFit.Limit.MEMORY_BUDGET, fit.limitedBy());
                            assertTrue(fit.contextLength() < ONE_MILLION);
                            assertTrue(
                                    plan.components().stream()
                                                    .filter(
                                                            c ->
                                                                    c.bufferClass()
                                                                            == BufferClass.KV_CACHE)
                                                    .mapToLong(c -> c.logicalBytes())
                                                    .sum()
                                            > (25L << 30));
                            return null;
                        } catch (IOException e) {
                            throw new RuntimeException(e);
                        }
                    });
        } finally {
            if (prevBudget == null) {
                System.clearProperty("tornado.device.memory");
            } else {
                System.setProperty("tornado.device.memory", prevBudget);
            }
        }
    }

    @Test
    public void fitsRejectsBatchedCandidateWhenSlidingRingWouldOverflowEvenWithoutBudget()
            throws Exception {
        // 39 sliding layers x 256 kvDim x (214_528 + 512 + 128) > Integer.MAX_VALUE at batch 512,
        // while single-token (batch 1) still fits.
        Path gguf = writeSyntheticMuseGlimmerGguf(214_528);
        ExecutionPolicy single = ExecutionPolicy.builder().prefillBatchSize(1).build();
        ExecutionPolicy batched =
                ExecutionPolicy.builder()
                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(512)
                        .build();
        ModelOptions options = ModelOptions.builder().build();

        String prevBudget = System.getProperty("tornado.device.memory");
        System.clearProperty("tornado.device.memory");
        try {
            TornadoDevices.building(
                    SIMULATED_CUDA,
                    () -> {
                        assertTrue(MemoryPreflight.fits(gguf, ONE_MILLION, options, single));
                        assertFalse(MemoryPreflight.fits(gguf, ONE_MILLION, options, batched));
                        return null;
                    });
        } finally {
            if (prevBudget != null) {
                System.setProperty("tornado.device.memory", prevBudget);
            }
        }
    }

    @Test
    public void weightFootprintExcludesHostOnlyPerLayerTokenEmbeddings() throws Exception {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        u32(out, 0x46554747);
        u32(out, 3);
        u64(out, 2);
        u64(out, 2);
        kvString(out, "general.architecture", "gemma4");
        kvU32(out, "general.file_type", 15);
        // Host-only 4 GiB PLE table that Gemma 4 never uploads to the GPU.
        tensorInfo(
                out, "per_layer_token_embd.weight", new long[] {262144, 8192}, GGML_TYPE_F16, 0);
        // Real device global weight (16 MiB F16).
        tensorInfo(out, "output.weight", new long[] {4096, 2048}, GGML_TYPE_F16, 0);
        out.writeBytes(new byte[64]);

        Path file = Files.createTempFile("gemma4-ple-footprint-", ".gguf");
        file.toFile().deleteOnExit();
        Files.write(file, out.toByteArray());

        var footprint = ModelLoader.weightFootprint(file);
        assertEquals(1, footprint.globalTensors());
        assertEquals(4096L * 2048L * Short.BYTES, footprint.globalBytes());
    }

    @Test
    public void largestFittingContextHandlesNonMonotonicPoolFallbackAndRounding() throws Exception {
        // Qwen3 36 layers, kvDim 1024, 2 sessions, FP16 pooled KV (unshared legacy plans):
        // poolLimit = 29,104 tokens. Context 29,200 falls back to private (~8 GiB KV) and fits
        // 8,400 MiB, whereas rounding down to 28,672 re-enables the duplicated pool (~15.75 GiB).
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        u32(out, 0x46554747);
        u32(out, 3);
        u64(out, 1);
        u64(out, 13);
        kvString(out, "general.architecture", "qwen3");
        kvU32(out, "general.file_type", 1); // F16
        kvU32(out, "qwen3.block_count", 36);
        kvU32(out, "qwen3.embedding_length", 4096);
        kvU32(out, "qwen3.feed_forward_length", 11008);
        kvU32(out, "qwen3.attention.head_count", 32);
        kvU32(out, "qwen3.attention.head_count_kv", 8);
        kvU32(out, "qwen3.attention.key_length", 128);
        kvU32(out, "qwen3.attention.value_length", 128);
        kvU32(out, "qwen3.context_length", 58_000);
        kvF32(out, "qwen3.attention.layer_norm_rms_epsilon", 1e-5f);
        kvF32(out, "qwen3.rope.freq_base", 500000f);
        kvStringArray(out, "tokenizer.ggml.tokens", new String[] {"<bos>", "<eos>", "a", "b"});
        tensorInfo(out, "blk.0.attn_q.weight", new long[] {4096, 4096}, GGML_TYPE_F16, 0);
        out.writeBytes(new byte[64]);

        Path file = Files.createTempFile("qwen3-pool-fallback-", ".gguf");
        file.toFile().deleteOnExit();
        Files.write(file, out.toByteArray());

        ExecutionPolicy single = ExecutionPolicy.builder().prefillBatchSize(1).build();
        StorageOptions pooledFp16 = new StorageOptions(DataType.F16, true);
        ModelOptions options =
                ModelOptions.builder()
                        .maxConcurrentSessions(2)
                        .executionPolicy(single)
                        .storageOptions(pooledFp16)
                        .build();

        String prevBudget = System.getProperty("tornado.device.memory");
        String prevLowering = System.getProperty(LoweredPlanSelection.ENABLE_PROPERTY);
        // With an 8,400 MiB budget, private contexts up to ~29,500 fit (> 29,104), while rounding
        // down to 28,672 would cross below poolLimit into the 15.75 GiB duplicated legacy pool.
        System.setProperty("tornado.device.memory", "8400MB");
        System.setProperty(LoweredPlanSelection.ENABLE_PROPERTY, "off");
        try {
            TornadoDevices.building(
                    SIMULATED_CUDA,
                    () -> {
                        try {
                            ContextFit fit = MemoryPreflight.largestFittingContext(file, options);
                            assertEquals(ContextFit.Limit.MEMORY_BUDGET, fit.limitedBy());
                            assertTrue(
                                    "expected private-fallback context > 29,104, got "
                                            + fit.contextLength(),
                                    fit.contextLength() > 29_104);
                            assertTrue(
                                    "chosen context must actually fit the budget",
                                    MemoryPreflight.fits(
                                            file, fit.contextLength(), options, single));
                            assertFalse(
                                    "28,672 re-enables duplicated pool and must not fit 8,400 MiB",
                                    MemoryPreflight.fits(file, 28_672, options, single));
                            return null;
                        } catch (IOException e) {
                            throw new RuntimeException(e);
                        }
                    });
        } finally {
            if (prevBudget == null) System.clearProperty("tornado.device.memory");
            else System.setProperty("tornado.device.memory", prevBudget);
            if (prevLowering == null) System.clearProperty(LoweredPlanSelection.ENABLE_PROPERTY);
            else System.setProperty(LoweredPlanSelection.ENABLE_PROPERTY, prevLowering);
        }
    }

    private static long weightBytes(MemoryPlan plan) {
        return plan.components().stream()
                .filter(
                        c ->
                                c.bufferClass() == BufferClass.WEIGHTS_PER_LAYER
                                        || c.bufferClass() == BufferClass.WEIGHTS_GLOBAL)
                .mapToLong(c -> c.logicalBytes())
                .sum();
    }

    private static void u32(ByteArrayOutputStream out, int v) {
        out.writeBytes(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array());
    }

    private static void u64(ByteArrayOutputStream out, long v) {
        out.writeBytes(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v).array());
    }

    private static void str(ByteArrayOutputStream out, String s) {
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
        u64(out, bytes.length);
        out.writeBytes(bytes);
    }

    private static void kvString(ByteArrayOutputStream out, String k, String v) {
        str(out, k);
        u32(out, STRING);
        str(out, v);
    }

    private static void kvU32(ByteArrayOutputStream out, String k, int v) {
        str(out, k);
        u32(out, UINT32);
        u32(out, v);
    }

    private static void kvF32(ByteArrayOutputStream out, String k, float v) {
        str(out, k);
        u32(out, FLOAT32);
        u32(out, Float.floatToRawIntBits(v));
    }

    private static void kvStringArray(ByteArrayOutputStream out, String k, String[] vals) {
        str(out, k);
        u32(out, ARRAY);
        u32(out, STRING);
        u64(out, vals.length);
        for (String v : vals) {
            str(out, v);
        }
    }

    private static void tensorInfo(
            ByteArrayOutputStream out, String name, long[] dims, int type, long offset) {
        str(out, name);
        u32(out, dims.length);
        for (long d : dims) {
            u64(out, d);
        }
        u32(out, type);
        u64(out, offset);
    }
}

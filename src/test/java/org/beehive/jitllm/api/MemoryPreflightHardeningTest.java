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
 * End-to-end preflight tests covering descriptor-based projection weight-type resolution, host-only
 * PLE exclusion, independent legacy-plan duplication across concurrent sessions, and non-monotonic
 * pooled-KV fallback search.
 */
public class MemoryPreflightHardeningTest {

    private static final int UINT32 = 4;
    private static final int FLOAT32 = 6;
    private static final int STRING = 8;
    private static final int ARRAY = 9;
    private static final int GGML_TYPE_F16 = 1;
    private static final int GGML_TYPE_Q4_K = 12;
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

    private static Path writeSyntheticQwen3Gguf(
            int contextLength, int fileType, int attnType, int ffnType) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        u32(out, 0x46554747);
        u32(out, 3);
        u64(out, 2);
        u64(out, 13);
        kvString(out, "general.architecture", "qwen3");
        kvU32(out, "general.file_type", fileType);
        kvU32(out, "qwen3.block_count", 36);
        kvU32(out, "qwen3.embedding_length", 4096);
        kvU32(out, "qwen3.feed_forward_length", 11008);
        kvU32(out, "qwen3.attention.head_count", 32);
        kvU32(out, "qwen3.attention.head_count_kv", 8);
        kvU32(out, "qwen3.attention.key_length", 128);
        kvU32(out, "qwen3.attention.value_length", 128);
        kvU32(out, "qwen3.context_length", contextLength);
        kvF32(out, "qwen3.attention.layer_norm_rms_epsilon", 1e-5f);
        kvF32(out, "qwen3.rope.freq_base", 500000f);
        kvStringArray(out, "tokenizer.ggml.tokens", new String[] {"<bos>", "<eos>", "a", "b"});
        tensorInfo(out, "blk.0.attn_q.weight", new long[] {4096, 4096}, attnType, 0);
        tensorInfo(out, "blk.0.ffn_gate.weight", new long[] {4096, 11008}, ffnType, 0);
        out.writeBytes(new byte[64]);

        Path file = Files.createTempFile("qwen3-preflight-", ".gguf");
        file.toFile().deleteOnExit();
        Files.write(file, out.toByteArray());
        return file;
    }

    @Test
    public void describeWeightTypeFollowsKeptTypeRulesForMixedAndBf16Projections()
            throws Exception {
        // Mixed F16 attention + Q4_K FFN matches ModelLoader.keptType -> Q4_K (not F16).
        Path mixed = writeSyntheticQwen3Gguf(8192, 15, GGML_TYPE_F16, GGML_TYPE_Q4_K);
        assertEquals(DataType.Q4_K, ModelLoader.describe(mixed, -1).weightType());

        // BF16 projections materialize as F16 on GPU.
        Path bf16 = writeSyntheticQwen3Gguf(8192, 30, GGML_TYPE_BF16, GGML_TYPE_BF16);
        assertEquals(DataType.F16, ModelLoader.describe(bf16, -1).weightType());
    }

    @Test
    public void privateLegacySessionsChargeWeightsAndKvPerIndependentPlan() throws Exception {
        Path gguf = writeSyntheticQwen3Gguf(16_384, 15, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K);
        ExecutionPolicy single = ExecutionPolicy.builder().prefillBatchSize(1).build();
        ModelOptions oneSession =
                ModelOptions.builder().maxConcurrentSessions(1).executionPolicy(single).build();
        ModelOptions twoSessions =
                ModelOptions.builder().maxConcurrentSessions(2).executionPolicy(single).build();

        String prevBudget = System.getProperty("tornado.device.memory");
        System.setProperty("tornado.device.memory", "20GB");
        try {
            TornadoDevices.building(
                    SIMULATED_CUDA,
                    () -> {
                        try {
                            MemoryPlan one = MemoryPreflight.plan(gguf, 16_384, oneSession);
                            MemoryPlan two = MemoryPreflight.plan(gguf, 16_384, twoSessions);
                            assertEquals(2L * weightBytes(one), weightBytes(two));
                            assertEquals(2L * kvBytes(one), kvBytes(two));
                            return null;
                        } catch (IOException e) {
                            throw new RuntimeException(e);
                        }
                    });
        } finally {
            if (prevBudget == null) System.clearProperty("tornado.device.memory");
            else System.setProperty("tornado.device.memory", prevBudget);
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
        tensorInfo(out, "per_layer_token_embd.weight", new long[] {262144, 8192}, GGML_TYPE_F16, 0);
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
        // 8,600 MiB, whereas rounding down to 28,672 re-enables the duplicated pool (~15.75 GiB).
        Path file = writeSyntheticQwen3Gguf(58_000, 1, GGML_TYPE_F16, GGML_TYPE_F16);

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
        System.setProperty("tornado.device.memory", "8600MB");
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
                                    "28,672 re-enables duplicated pool and must not fit 8,600 MiB",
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

    private static long kvBytes(MemoryPlan plan) {
        return plan.components().stream()
                .filter(c -> c.bufferClass() == BufferClass.KV_CACHE)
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

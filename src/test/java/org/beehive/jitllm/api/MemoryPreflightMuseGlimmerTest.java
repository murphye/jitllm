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
import org.beehive.jitllm.runtime.tensor.DataType;
import org.junit.Test;

/**
 * End-to-end preflight tests for {@code muse-glimmer} hybrid 1M-context Q4_K files: verifies MMA
 * workspace inclusion, two-session lower-bound budget admission, and batch-width sliding-ring
 * addressability rejection.
 */
public class MemoryPreflightMuseGlimmerTest {

    private static final int ONE_MILLION = 1_048_576;
    private static final int UINT32 = 4;
    private static final int FLOAT32 = 6;
    private static final int STRING = 8;
    private static final int ARRAY = 9;
    private static final int GGML_TYPE_Q4_K = 12;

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

    private static Path writeSyntheticMuseGlimmerGguf(int slidingWindow, int attnType, int ffnType)
            throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        u32(out, 0x46554747);
        u32(out, 3);
        u64(out, 3);
        u64(out, 15);

        kvString(out, "general.architecture", "muse-glimmer");
        kvU32(out, "general.file_type", 15);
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

        tensorInfo(out, "token_embd.weight", new long[] {6656, 202048}, GGML_TYPE_Q4_K, 0);
        tensorInfo(out, "blk.0.attn_q.weight", new long[] {6656, 4096}, attnType, 0);
        tensorInfo(out, "blk.0.ffn_gate.weight", new long[] {6656, 19968}, ffnType, 0);
        out.writeBytes(new byte[64]);

        Path file = Files.createTempFile("muse-glimmer-preflight-", ".gguf");
        file.toFile().deleteOnExit();
        Files.write(file, out.toByteArray());
        return file;
    }

    @Test
    public void mixedQ4kAndQ6kProjectionsFailUniformCheckAndAvoidLtStagingOverride()
            throws Exception {
        int ggmlQ6K = 14;
        Path pureQ4k = writeSyntheticMuseGlimmerGguf(2048, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K);
        Path mixedQ4kQ6k = writeSyntheticMuseGlimmerGguf(2048, GGML_TYPE_Q4_K, ggmlQ6K);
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
                            "mixed Q4_K/Q6_K must not select BLASLt staging override",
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
                            MemoryPlan plan = MemoryPreflight.plan(gguf, ONE_MILLION, twoSessions);
                            assertTrue(
                                    "expected batched prefill workspace for Q4_K file",
                                    plan.components().stream()
                                            .anyMatch(
                                                    c ->
                                                            c.name()
                                                                    .startsWith(
                                                                            "batched prefill"
                                                                                    + " workspace")));
                            assertEquals(2L * weightBytes(onePlan), weightBytes(plan));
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

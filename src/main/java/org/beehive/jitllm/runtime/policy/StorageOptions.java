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
package org.beehive.jitllm.runtime.policy;

import java.util.Objects;
import org.beehive.jitllm.api.Experimental;
import org.beehive.jitllm.runtime.tensor.DataType;

/**
 * How a model's key/value storage is shaped: the choices that are <b>not</b> execution policy.
 *
 * @param keyValueRepresentation how key/value entries are stored: {@link DataType#F32}, {@link
 *     DataType#F16}, or {@link DataType#Q8_0}
 * @param sharedKeyValuePool whether standalone sessions address one shared pool rather than each
 *     allocating their own cache. Applies to standalone sessions only: engine-batched execution
 *     <i>is</i> the shared pool, so there is no engine setting to make
 */
@Experimental
public record StorageOptions(DataType keyValueRepresentation, boolean sharedKeyValuePool) {

    public StorageOptions {
        Objects.requireNonNull(keyValueRepresentation, "keyValueRepresentation");
        if (keyValueRepresentation != DataType.F32
                && keyValueRepresentation != DataType.F16
                && keyValueRepresentation != DataType.Q8_0) {
            throw new IllegalArgumentException(
                    "key/value storage is F32, F16, or Q8_0, not " + keyValueRepresentation);
        }
    }

    /**
     * The name of the property that selects an FP32 key/value cache instead of the FP16 default.
     */
    public static final String FP32_PROPERTY = "jitllm.kvcache.fp32";

    /**
     * The earlier spelling, which selected FP16 when FP32 was the default. Still honoured when set:
     * {@code true} is the default now, and {@code false} asks for FP32.
     */
    public static final String LEGACY_FP16_PROPERTY = "jitllm.kvcache.fp16";

    /**
     * Opt-in 8-bit block-quantized (Q8_0, 34 bytes per 32 elements) key/value storage for families
     * that support it (such as {@code qwen35}, {@code qwen35moe}, and {@code qwen4exp}). Halves
     * long-context KV memory relative to FP16 (~10.6 GiB vs 20.0 GiB at 1M context on Qwen4-35B).
     */
    public static final String Q8_0_PROPERTY = "jitllm.kvcache.q8_0";

    /** Half-precision key/value storage, each session with its own cache — the default. */
    public static StorageOptions fp16() {
        return new StorageOptions(DataType.F16, false);
    }

    /** Single-precision key/value storage: the compatibility and numerical-reference choice. */
    public static StorageOptions fp32() {
        return new StorageOptions(DataType.F32, false);
    }

    /** Q8_0 block-quantized key/value storage (34 bytes per 32 elements). */
    public static StorageOptions q8_0() {
        return new StorageOptions(DataType.Q8_0, false);
    }

    /**
     * The defaults this build runs with, from the {@code jitllm.*} system properties.
     *
     * <p>FP16 unless {@value #FP32_PROPERTY} is {@code true}, {@value #Q8_0_PROPERTY} is {@code
     * true}, or the legacy {@value #LEGACY_FP16_PROPERTY} is {@code false}. Setting conflicting
     * properties is refused rather than resolved by precedence.
     *
     * <p>Read per call rather than folded into a constant, for the reason {@link
     * ExecutionPolicy#fromSystemProperties()} gives: a constant is the defect being removed.
     * Nothing calls this in a loop — a model resolves it once, at load.
     */
    public static StorageOptions fromSystemProperties() {
        boolean fp32 = Boolean.getBoolean(FP32_PROPERTY);
        boolean q8 = Boolean.getBoolean(Q8_0_PROPERTY);
        String legacy = System.getProperty(LEGACY_FP16_PROPERTY);
        if (fp32 && Boolean.parseBoolean(legacy)) {
            throw new IllegalArgumentException(
                    "-D"
                            + FP32_PROPERTY
                            + "=true and -D"
                            + LEGACY_FP16_PROPERTY
                            + "=true ask for different key/value caches; FP16 is the default, so"
                            + " drop "
                            + LEGACY_FP16_PROPERTY
                            + " and keep "
                            + FP32_PROPERTY
                            + " only if you want FP32");
        }
        if (q8 && (fp32 || legacy != null)) {
            throw new IllegalArgumentException(
                    "-D"
                            + Q8_0_PROPERTY
                            + "=true cannot be combined with "
                            + FP32_PROPERTY
                            + " or "
                            + LEGACY_FP16_PROPERTY);
        }
        boolean useFp32 = fp32 || (legacy != null && !Boolean.parseBoolean(legacy));
        DataType repr = q8 ? DataType.Q8_0 : (useFp32 ? DataType.F32 : DataType.F16);
        return new StorageOptions(repr, Boolean.getBoolean("jitllm.kv.sharedPool"));
    }

    /** Whether key/value entries are half precision. */
    public boolean usesFp16KeyValueCache() {
        return keyValueRepresentation == DataType.F16;
    }

    /** Whether key/value entries are Q8_0 block-quantized. */
    public boolean usesQ8_0KeyValueCache() {
        return keyValueRepresentation == DataType.Q8_0;
    }
}

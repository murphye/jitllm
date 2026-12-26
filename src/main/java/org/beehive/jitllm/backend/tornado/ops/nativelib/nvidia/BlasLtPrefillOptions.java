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
package org.beehive.jitllm.backend.tornado.ops.nativelib.nvidia;

/**
 * Runtime switches for cuBLASLt / hipBLASLt batched prefill (FP16 and opt-in OCP FP8 E4M3FN).
 *
 * <p>Architecture-neutral properties ({@value #ENABLED_PROPERTY}, {@value #FP8_PROPERTY}) apply
 * across every model family that lowers through {@code backend.tornado.ops} or a BLASLt prefill
 * specialization; the legacy {@code jitllm.museglimmer.prefill.*} aliases are honored when the
 * neutral property is unset.
 */
public final class BlasLtPrefillOptions {

    /** Set {@code -Djitllm.prefill.blasLt=false} to disable cuBLASLt/hipBLASLt prefill paths. */
    public static final String ENABLED_PROPERTY = "jitllm.prefill.blasLt";

    /** Set {@code -Djitllm.prefill.fp8=true} to opt into hardware OCP FP8 E4M3FN prefill GEMMs. */
    public static final String FP8_PROPERTY = "jitllm.prefill.fp8";

    /** Legacy Muse Glimmer alias for {@link #ENABLED_PROPERTY}. */
    public static final String LEGACY_MUSE_ENABLED_PROPERTY = "jitllm.museglimmer.prefill.lt";

    /** Legacy Muse Glimmer alias for {@link #FP8_PROPERTY}. */
    public static final String LEGACY_MUSE_FP8_PROPERTY = "jitllm.museglimmer.prefill.fp8";

    private BlasLtPrefillOptions() {}

    /** Whether cuBLASLt/hipBLASLt batched prefill is enabled (default {@code true}). */
    public static boolean enabled() {
        String neutral = System.getProperty(ENABLED_PROPERTY);
        if (neutral != null) {
            return !"false".equalsIgnoreCase(neutral.trim());
        }
        String legacy = System.getProperty(LEGACY_MUSE_ENABLED_PROPERTY);
        return legacy == null || !"false".equalsIgnoreCase(legacy.trim());
    }

    /** Whether opt-in OCP FP8 E4M3FN prefill GEMMs are enabled (default {@code false}). */
    public static boolean fp8Enabled() {
        String neutral = System.getProperty(FP8_PROPERTY);
        if (neutral != null) {
            return Boolean.parseBoolean(neutral.trim());
        }
        return Boolean.getBoolean(LEGACY_MUSE_FP8_PROPERTY);
    }
}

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
package org.beehive.jitllm.backend.tornado.scheduling;

import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.runtime.backend.DeviceCapabilities;
import org.beehive.jitllm.runtime.backend.DeviceCapability;

// @formatter:off
/**
 * Threads per workgroup of the Q8_0 vocabulary projection, which runs one workgroup per vocabulary
 * row and reduces it through a shared-memory tree.
 *
 * <p>A preference, not a support question: the kernel computes the same result for any power-of-two
 * workgroup. The default, 256, comes from CUDA. On Apple GPUs it is the slowest choice measured:
 * with a 1024-wide row each thread loads four values and then spends eight barrier-separated steps
 * reducing them, for every one of the ~152k rows. Measured on an M4 Pro, Qwen3-0.6B Q8_0 decode
 * (tg64, tok/s): 256 threads 161.3, 128 179.1, 64 186.4, 32 189.0. On AMD RDNA4 wave32 (HIP gfx12),
 * a single 32-lane wavefront per row also avoids cross-wave shared-memory reduction across ~200k
 * rows (measured on a Radeon AI PRO R9700, Muse-Glimmer-1.5-30B Q4_K tg128: 32.97 to 33.19 tok/s).
 * Selecting by {@link DeviceCapability#SUBGROUP_SHUFFLE_32} activates 32 threads on Metal and
 * verified wave32 HIP architectures while keeping 256 on CUDA, OpenCL, and wave64 AMD GPUs.
 */
// @formatter:on
public final class LogitsWorkgroupPolicy {

    /** The workgroup the Q8_0 vocabulary projection was written and tuned for. */
    public static final int DEFAULT_Q8_THREADS = 256;

    /** One 32-lane SIMD group / wavefront: the fastest measured on Metal and RDNA4 HIP. */
    public static final int METAL_Q8_THREADS = 32;

    private LogitsWorkgroupPolicy() {}

    /** Threads per workgroup of the Q8_0 vocabulary projection on the active device. */
    public static int q8Threads() {
        return q8Threads(TornadoDevices.current().capabilities());
    }

    static int q8Threads(DeviceCapabilities capabilities) {
        return capabilities.supports(DeviceCapability.SUBGROUP_SHUFFLE_32)
                ? METAL_Q8_THREADS
                : DEFAULT_Q8_THREADS;
    }
}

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

import static org.junit.Assert.assertEquals;

import org.beehive.jitllm.runtime.backend.DeviceCapabilities;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.junit.Test;

/** Workgroup width of the vocabulary projection per device capability. */
public class LogitsWorkgroupPolicyTest {

    @Test
    public void wave32CapableDevicesUse32ThreadsWhileOthersKeepDefault() {
        DeviceCapabilities metalOrRdna4 =
                DeviceCapabilities.of(
                        DeviceCapability.SUBGROUP_SHUFFLE_32, DeviceCapability.SPLIT_KV_ATTENTION);
        DeviceCapabilities cuda =
                DeviceCapabilities.of(
                        DeviceCapability.TENSOR_CORE_MMA,
                        DeviceCapability.SHUFFLE_REDUCED_FP16_GEMV,
                        DeviceCapability.PACKED_INTEGER_DOT);
        DeviceCapabilities wave64OrOpenCl =
                DeviceCapabilities.of(DeviceCapability.SPLIT_KV_ATTENTION);

        assertEquals(32, LogitsWorkgroupPolicy.q8Threads(metalOrRdna4));
        assertEquals(256, LogitsWorkgroupPolicy.q8Threads(cuda));
        assertEquals(256, LogitsWorkgroupPolicy.q8Threads(wave64OrOpenCl));
    }
}

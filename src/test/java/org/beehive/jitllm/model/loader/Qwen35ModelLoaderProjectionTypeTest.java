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
package org.beehive.jitllm.model.loader;

import static org.junit.Assert.assertEquals;

import java.lang.foreign.MemorySegment;
import java.util.HashMap;
import java.util.Map;
import org.beehive.jitllm.format.GGMLTensorEntry;
import org.beehive.jitllm.format.GGMLType;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.junit.Test;

/**
 * Class A test ensuring {@link Qwen35ModelLoader#projectionType} inspects only trunk layers ({@code
 * 0 .. numberOfLayers - 1}) and ignores NextN/MTP blocks (such as {@code blk.40.*} stored as {@code
 * Q4_0} in {@code Qwen4-35B-A3B-IQ4_XS.gguf}).
 */
public class Qwen35ModelLoaderProjectionTypeTest {

    @Test
    public void projectionTypeIgnoresNextnBlockQuantization() {
        Qwen35Configuration cfg =
                new Qwen35Configuration(
                        "Q8_0", 256, 256, 4, 1, 2, 1, 256, 256, 4, 4, 64, 4, 4, 256, 64, 256, 256,
                        256, 1e-6f, 10000f);
        Map<String, GGMLTensorEntry> entries = new HashMap<>();
        // Trunk layers 0..3: Q8_0
        for (int l = 0; l < 4; l++) {
            if (cfg.isRecurrentLayer(l)) {
                entries.put(
                        "blk." + l + ".attn_qkv.weight",
                        dummy("blk." + l + ".attn_qkv.weight", GGMLType.Q8_0));
                entries.put(
                        "blk." + l + ".attn_gate.weight",
                        dummy("blk." + l + ".attn_gate.weight", GGMLType.Q8_0));
            } else {
                for (String k : new String[] {"attn_q", "attn_k", "attn_v", "attn_output"}) {
                    entries.put(
                            "blk." + l + "." + k + ".weight",
                            dummy("blk." + l + "." + k + ".weight", GGMLType.Q8_0));
                }
            }
        }
        // NextN/MTP layer 4: Q4_0 (must not override trunk Q8_0 type)
        for (String k : new String[] {"attn_q", "attn_k", "attn_v", "attn_output"}) {
            entries.put("blk.4." + k + ".weight", dummy("blk.4." + k + ".weight", GGMLType.Q4_0));
        }

        assertEquals(DataType.Q8_0, Qwen35ModelLoader.projectionType(entries, cfg, false));
    }

    private static GGMLTensorEntry dummy(String name, GGMLType type) {
        return new GGMLTensorEntry(null, name, type, new int[] {256, 256}, MemorySegment.NULL);
    }
}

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
package org.beehive.jitllm.model.provider;

import org.beehive.jitllm.format.ModelSource;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.beehive.jitllm.model.loader.Qwen4ExpModelLoader;
import org.beehive.jitllm.runtime.tensor.DataType;

/**
 * The {@code qwen4exp} architecture (Qwen4): the {@code qwen35moe} hybrid stack with
 * hyper-connections, block-sparse attention and a PLE n-gram embedding layer.
 */
public final class Qwen4ExpProvider extends FamilyProvider {

    private static final String[] TRUNK_ROLES = {
        "attn_qkv_gate.weight",
        "attn_qkv.weight",
        "attn_gate.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight"
    };

    public Qwen4ExpProvider() {
        super("qwen4exp");
    }

    @Override
    protected Qwen4ExpModelLoader loader(
            ModelSource source, int contextLength, boolean useTornadovm) {
        return new Qwen4ExpModelLoader(
                source.gguf().getFileChannel(), source.gguf(), contextLength, useTornadovm);
    }

    @Override
    public DataType projectionDataType(ModelSource source, Configuration config) {
        return ModelLoader.keptTypeFromDescriptors(
                source.gguf(), config.numberOfLayers(), TRUNK_ROLES);
    }
}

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
package org.beehive.jitllm.inference.speculative.dflash;

import java.lang.foreign.MemorySegment;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.beehive.jitllm.tensor.standard.FloatTensor;

/**
 * Host-side weights of a DFlash2 drafter, carrying both the {@link FloatTensor} view (for CPU
 * execution, selector codebooks, and parity tests) and the underlying {@link MemorySegment} +
 * {@link DataType} + {@link Shape} so the GPU backend can wrap weights directly without importing
 * GGUF format types.
 */
public final class DFlash2StandardWeights {

    /** One loaded weight tensor in host and raw-segment form. */
    public record LoadedTensor(
            FloatTensor host, MemorySegment rawSegment, DataType dataType, Shape shape) {}

    /** Per-layer DFlash2 draft weights. */
    public record LayerWeights(
            LoadedTensor attnNorm,
            LoadedTensor attnConvBase,
            LoadedTensor attnConvProj,
            LoadedTensor wq,
            LoadedTensor wk,
            LoadedTensor wv,
            LoadedTensor wo,
            LoadedTensor attnQNorm,
            LoadedTensor attnKNorm,
            LoadedTensor ffnNorm,
            LoadedTensor ffnConvBase,
            LoadedTensor ffnConvProj,
            LoadedTensor w1,
            LoadedTensor w2,
            LoadedTensor w3) {}

    public final LoadedTensor fc;
    public final LoadedTensor encOutputNorm;
    public final LoadedTensor outputNorm;
    public final LoadedTensor selectorHidden;
    public final LoadedTensor selectorPredecessor;
    public final LoadedTensor selectorSuccessor;
    public final LayerWeights[] layers;
    public final float[] ropeInvFreq;

    public DFlash2StandardWeights(
            LoadedTensor fc,
            LoadedTensor encOutputNorm,
            LoadedTensor outputNorm,
            LoadedTensor selectorHidden,
            LoadedTensor selectorPredecessor,
            LoadedTensor selectorSuccessor,
            LayerWeights[] layers,
            float[] ropeInvFreq) {
        this.fc = fc;
        this.encOutputNorm = encOutputNorm;
        this.outputNorm = outputNorm;
        this.selectorHidden = selectorHidden;
        this.selectorPredecessor = selectorPredecessor;
        this.selectorSuccessor = selectorSuccessor;
        this.layers = layers.clone();
        this.ropeInvFreq = ropeInvFreq.clone();
    }
}

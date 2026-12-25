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
package org.beehive.jitllm.backend.tornado.dflash;

import org.beehive.jitllm.backend.tornado.tensor.FP16TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.FP32TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.Q4_KTornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensorLoader;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2StandardWeights;
import org.beehive.jitllm.inference.speculative.dflash.DFlash2StandardWeights.LoadedTensor;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/**
 * Device-side weights of a DFlash2 drafter.
 *
 * <p>{@code Q4_K} and {@code F32} tensors wrap their memory-mapped GGUF segments directly (zero
 * copy on host); {@code BF16} projections ({@code attn_conv_proj}, {@code ffn_conv_proj}, {@code
 * selector_hidden}) are narrowed once at load to IEEE FP16 for GPU execution. The large {@code
 * selector_predecessor} and {@code selector_successor} codebooks (~206 MB) remain on the host where
 * only 15 predecessor rows and 240 successor rows are touched per round.
 */
public final class DFlash2TornadoWeights {

    public record LayerWeights(
            FloatArray attnNorm,
            FloatArray attnConvBase,
            HalfFloatArray attnConvProj,
            ByteArray wq,
            ByteArray wk,
            ByteArray wv,
            ByteArray wo,
            FloatArray attnQNorm,
            FloatArray attnKNorm,
            FloatArray ffnNorm,
            FloatArray ffnConvBase,
            HalfFloatArray ffnConvProj,
            ByteArray w1,
            ByteArray w2,
            ByteArray w3) {}

    public final ByteArray fc;
    public final FloatArray encOutputNorm;
    public final FloatArray outputNorm;
    public final HalfFloatArray selectorHidden;
    public final FloatArray ropeInvFreq;
    public final LayerWeights[] layers;

    /** Kept host-resident (~103 MB each); read sparsely during the CPU selector walk. */
    public final FloatTensor selectorPredecessorHost;

    public final FloatTensor selectorSuccessorHost;

    private DFlash2TornadoWeights(
            ByteArray fc,
            FloatArray encOutputNorm,
            FloatArray outputNorm,
            HalfFloatArray selectorHidden,
            FloatArray ropeInvFreq,
            LayerWeights[] layers,
            FloatTensor selectorPredecessorHost,
            FloatTensor selectorSuccessorHost) {
        this.fc = fc;
        this.encOutputNorm = encOutputNorm;
        this.outputNorm = outputNorm;
        this.selectorHidden = selectorHidden;
        this.ropeInvFreq = ropeInvFreq;
        this.layers = layers;
        this.selectorPredecessorHost = selectorPredecessorHost;
        this.selectorSuccessorHost = selectorSuccessorHost;
    }

    public static DFlash2TornadoWeights fromStandard(DFlash2StandardWeights std) {
        int nl = std.layers.length;
        LayerWeights[] gpuLayers = new LayerWeights[nl];
        for (int i = 0; i < nl; i++) {
            var sl = std.layers[i];
            gpuLayers[i] =
                    new LayerWeights(
                            toFloatArray(sl.attnNorm()),
                            toFloatArray(sl.attnConvBase()),
                            toHalfFloatArray(sl.attnConvProj()),
                            toQ4KByteArray(sl.wq()),
                            toQ4KByteArray(sl.wk()),
                            toQ4KByteArray(sl.wv()),
                            toQ4KByteArray(sl.wo()),
                            toFloatArray(sl.attnQNorm()),
                            toFloatArray(sl.attnKNorm()),
                            toFloatArray(sl.ffnNorm()),
                            toFloatArray(sl.ffnConvBase()),
                            toHalfFloatArray(sl.ffnConvProj()),
                            toQ4KByteArray(sl.w1()),
                            toQ4KByteArray(sl.w2()),
                            toQ4KByteArray(sl.w3()));
        }
        return new DFlash2TornadoWeights(
                toQ4KByteArray(std.fc),
                toFloatArray(std.encOutputNorm),
                toFloatArray(std.outputNorm),
                toHalfFloatArray(std.selectorHidden),
                TornadoTensorLoader.fromFloats(std.ropeInvFreq).asFloatArray(),
                gpuLayers,
                std.selectorPredecessor.host(),
                std.selectorSuccessor.host());
    }

    private static ByteArray toQ4KByteArray(LoadedTensor t) {
        if (t.dataType() != DataType.Q4_K) {
            throw new UnsupportedOperationException(
                    "Experimental GPU DFlash2 currently requires Q4_K draft projections, got "
                            + t.dataType());
        }
        return Q4_KTornadoTensor.fromTornadoMemorySegment(t.rawSegment(), t.shape()).asByteArray();
    }

    private static FloatArray toFloatArray(LoadedTensor t) {
        if (t.dataType() == DataType.F32 && t.rawSegment() != null) {
            return FP32TornadoTensor.fromTornadoMemorySegment(t.rawSegment(), t.shape())
                    .asFloatArray();
        }
        int n = t.host().size();
        float[] copy = new float[n];
        for (int i = 0; i < n; i++) {
            copy[i] = t.host().getFloat(i);
        }
        return TornadoTensorLoader.fromFloats(copy).asFloatArray();
    }

    private static HalfFloatArray toHalfFloatArray(LoadedTensor t) {
        if (t.dataType() == DataType.F16 && t.rawSegment() != null) {
            return FP16TornadoTensor.fromTornadoMemorySegment(t.rawSegment(), t.shape())
                    .asHalfFloatArray();
        }
        return TornadoTensorLoader.convertBF16ToFP16(t.host(), t.shape()).asHalfFloatArray();
    }
}

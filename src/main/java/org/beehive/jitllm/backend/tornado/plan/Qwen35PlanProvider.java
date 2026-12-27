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
package org.beehive.jitllm.backend.tornado.plan;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Optional;
import java.util.Set;
import org.beehive.jitllm.backend.tornado.Fp16KeyValueSupport.Combination;
import org.beehive.jitllm.backend.tornado.TensorCoreSupport;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.layers.FP16Projections;
import org.beehive.jitllm.backend.tornado.layers.PrefillFragments;
import org.beehive.jitllm.backend.tornado.layers.Qwen35BatchPrefillLayers;
import org.beehive.jitllm.backend.tornado.lowering.TornadoSupportSets;
import org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace;
import org.beehive.jitllm.backend.tornado.ops.Target;
import org.beehive.jitllm.backend.tornado.ops.nativelib.nvidia.BlasLtPrefillOptions;
import org.beehive.jitllm.backend.tornado.ops.nativelib.nvidia.NativePrefillSupport;
import org.beehive.jitllm.backend.tornado.plan.components.Qwen35PlanComponents;
import org.beehive.jitllm.backend.tornado.plan.components.SingleTokenForwardPlanComponents;
import org.beehive.jitllm.backend.tornado.scheduling.BatchPrefillGemmPolicy;
import org.beehive.jitllm.inference.state.Qwen35State;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.loader.Qwen35ModelLoader;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.model.ArchitectureId;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;

// @formatter:off
/**
 * The {@code qwen35} plan components — single-token decode, and a mixed model underneath.
 *
 * <p>{@link #supportedDataTypes()} is admission: the representation the model <b>reports</b> for
 * its trunk projections. The layer, activation and logits graphs read each tensor <b>by its own
 * type</b>, as the file stores it, so a K-quant mix (Q4_K_M) runs as a uniform file does.
 *
 * <p>All three modes. Sequential prefill is the same layer computation with the logits graph
 * skipped; batched prefill has its own layer graphs, because a chunk of prompt tokens is not a
 * token and this family's recurrence has to be scanned in order inside the kernel.
 */
// @formatter:on
public final class Qwen35PlanProvider implements TornadoPlanProvider {

    private static final ArchitectureId ID = ArchitectureId.of("qwen35");

    @Override
    public ArchitectureId architecture() {
        return ID;
    }

    @Override
    public Set<DataType> supportedDataTypes() {
        return TornadoSupportSets.F16_AND_NATIVE_QUANTIZED;
    }

    /** Every qwen35 path reads its Q8_0 and Q4_0 projections prepacked. */
    @Override
    public Set<DataType> prepackableTypes(ExecutionPolicy policy) {
        return Set.of(DataType.Q8_0, DataType.Q4_0);
    }

    @Override
    public Set<ExecutionMode> supportedModes() {
        return Set.of(ExecutionMode.values());
    }

    @Override
    public SingleTokenForwardPlanComponents components(DataType weights, State state, Model model) {
        Qwen35State typed = PlanStates.expect(Qwen35State.class, state, ID);
        return new Qwen35PlanComponents(typed, model);
    }

    /** The layers index the caches and recurrent state by absolute layer. */
    @Override
    public boolean stageCacheHoldsOnlyItsLayers() {
        return false;
    }

    /** Every stage's layers are built from a range, single-token and batched alike. */
    @Override
    public Optional<String> splitUnsupported(DataType weights, ExecutionPolicy policy, int stages) {
        return Optional.empty();
    }

    // @formatter:off
    /**
     * Refused on OpenCL: the scalar batched projections ({@code matrixVectorTiledBatchQ4_0} and its
     * Q4_1/Q5_K siblings) do not compile on TornadoVM's OpenCL backend. A guard the compiler can
     * prove true after the kernel's early return becomes a {@code LogicConstantNode} once a
     * constant-trip loop is unrolled, and the OpenCL LIR builder has no rule for it ({@code
     * OCLNodeLIRBuilder.emitLogicNode}). That is a compiler defect, reproduced by a ten-line
     * kernel, and it is refused here until TornadoVM fixes it rather than worked around in kernels
     * CUDA shares.
     */
    // @formatter:on
    @Override
    public Optional<String> batchPrefillUnsupported(Combination c) {
        return batchPrefillOn(c);
    }

    static Optional<String> batchPrefillOn(Combination c) {
        return BackendId.OPENCL.equals(c.backend())
                ? Optional.of(
                        "the qwen35 batched prefill projections do not compile on the"
                                + " OpenCL backend (TornadoVM OpenCL code generation"
                                + " fails with 'logic node (LogicConstantNode)')")
                : Optional.empty();
    }

    /**
     * FP16 writers and readers in every mode, including batched prefill. On CUDA the split-KV and
     * tensor-core attention read it; on OpenCL (an NVIDIA-class device) the single-workgroup FP16
     * kernel does.
     */
    @Override
    public Optional<String> fp16KeyValueUnsupported(Combination c) {
        return Optional.empty();
    }

    @Override
    public Optional<String> q8_0KeyValueUnsupported(Combination c) {
        return q8_0KeyValueOn(c);
    }

    static Optional<String> q8_0KeyValueOn(Combination c) {
        if (BackendId.CPU.equals(c.backend())) {
            return Optional.of("Q8_0 key/value caches are implemented on GPU backends only");
        }
        if (BackendId.OPENCL.equals(c.backend())) {
            return Optional.of(
                    "Q8_0 key/value kernels use warp-shuffle reductions that OpenCL does not"
                            + " reliably support");
        }
        return Optional.empty();
    }

    @Override
    public Optional<String> metalFp16KeyValueUnsupported(Combination c) {
        return Optional.empty();
    }

    @Override
    public boolean metalBatchedPrefillDefault(DataType weights) {
        return true;
    }

    /**
     * Batched-prefill workspace accounting: when {@code cuBLASLt} / {@code hipBLASLt} FP16 or FP8
     * runs on this configuration, accounts for the shared weight/activation/scale/output scratch
     * plus the 32 MiB library workspace and omits displaced per-layer resident FP16 fragment
     * copies. Otherwise, on HIP with matrix fragments, accounts for resident Q8_0 decoded FP16
     * projections.
     */
    @Override
    public Optional<BatchPrefillWorkspace> batchPrefillWorkspace(
            DataType weights,
            Configuration config,
            int batchSize,
            ExecutionPolicy policy,
            boolean fp16Cache) {
        return batchPrefillWorkspace(weights, true, config, batchSize, policy, fp16Cache);
    }

    @Override
    public Optional<BatchPrefillWorkspace> batchPrefillWorkspace(
            DataType weights,
            boolean uniformLayerProjections,
            Configuration config,
            int batchSize,
            ExecutionPolicy policy,
            boolean fp16Cache) {
        if (config instanceof Qwen35Configuration q35) {
            boolean allWeightsF16 = weights == DataType.F16 && uniformLayerProjections;
            Optional<BatchPrefillWorkspace> blasLt =
                    blasLtPrefillWorkspace(q35, batchSize, policy, true, allWeightsF16);
            if (blasLt.isPresent()) {
                return blasLt;
            }
            Optional<BatchPrefillWorkspace> cublasQ8 =
                    q8CublasFallbackWorkspace(q35, weights, batchSize, policy, true);
            if (cublasQ8.isPresent()) {
                return cublasQ8;
            }
        }
        if (weights != DataType.Q8_0 || !PrefillFragments.enabled() || batchSize % 128 != 0) {
            return Optional.empty();
        }
        long projections = config.projectionWeights();
        return Optional.of(
                new BatchPrefillWorkspace(
                        projections, FP16Projections.residentBytes(projections), 0));
    }

    @Override
    public Optional<BatchPrefillWorkspace> batchPrefillWorkspace(
            DataType weights,
            boolean uniformLayerProjections,
            Configuration config,
            Path modelFile,
            int batchSize,
            ExecutionPolicy policy,
            boolean fp16Cache)
            throws IOException {
        if (config instanceof Qwen35Configuration q35) {
            boolean allWeightsF16 =
                    modelFile != null
                            ? Qwen35ModelLoader.allTrunkProjectionsHaveType(
                                    modelFile, q35, true, DataType.F16)
                            : (weights == DataType.F16 && uniformLayerProjections);
            Optional<BatchPrefillWorkspace> blasLt =
                    blasLtPrefillWorkspace(q35, batchSize, policy, true, allWeightsF16);
            if (blasLt.isPresent()) {
                return blasLt;
            }
            Optional<BatchPrefillWorkspace> cublasQ8 =
                    q8CublasFallbackWorkspace(q35, weights, batchSize, policy, true);
            if (cublasQ8.isPresent()) {
                return cublasQ8;
            }
        }
        if (weights == null) {
            return Optional.empty();
        }
        return batchPrefillWorkspace(
                weights, uniformLayerProjections, config, batchSize, policy, fp16Cache);
    }

    /**
     * Widest trunk projection matrix (in elements) for {@code qwen35} ({@code denseFfn == true}) or
     * MoE/hybrid trunk ({@code denseFfn == false}).
     */
    static long widestTrunkWeights(Qwen35Configuration config, boolean denseFfn) {
        long dim = config.dim();
        long widestW =
                Math.max(
                        Math.max(
                                (long) config.queryGateDim() * dim,
                                (long) config.deltaNetConvDim() * dim),
                        Math.max(
                                (long) config.deltaNetValueDim() * dim,
                                (long)
                                                Math.max(
                                                        config.attentionOutputInputDim(),
                                                        config.deltaNetValueDim())
                                        * dim));
        if (denseFfn) {
            widestW = Math.max(widestW, (long) config.hiddenDim() * dim);
        }
        return widestW;
    }

    /**
     * FP32 weight-dequantization scratch ({@code wrapDequantScratchF32}) allocated by {@link
     * Qwen35BatchPrefillLayers} when Q8_0 projections fall back to cuBLAS/hipBLAS TF32/FP32 GEMM
     * instead of BLASLt or matrix fragments.
     */
    public static Optional<BatchPrefillWorkspace> q8CublasFallbackWorkspace(
            Qwen35Configuration config,
            DataType weights,
            int batchSize,
            ExecutionPolicy policy,
            boolean denseFfn) {
        long scratchBytes =
                q8CublasFallbackScratchBytes(config, weights, batchSize, policy, denseFfn);
        if (scratchBytes <= 0L) {
            return Optional.empty();
        }
        return Optional.of(BatchPrefillWorkspace.withoutResidencyChoice(scratchBytes));
    }

    /** Pure bytes formula for {@link #q8CublasFallbackWorkspace}, shared with {@code qwen4exp}. */
    static long q8CublasFallbackScratchBytes(
            Qwen35Configuration config,
            DataType weights,
            int batchSize,
            ExecutionPolicy policy,
            boolean denseFfn) {
        if (batchSize <= 1
                || !policy.nativeLibraries()
                || weights != DataType.Q8_0
                || BatchPrefillGemmPolicy.simdgroup()) {
            return 0L;
        }
        return q8CublasFallbackScratchBytes(
                config, batchSize, denseFfn, TensorCoreSupport.isInt8MmaCapable());
    }

    /** Pure rule for {@link #q8CublasFallbackScratchBytes}, factored for Class A unit tests. */
    public static long q8CublasFallbackScratchBytes(
            Qwen35Configuration config, int batchSize, boolean denseFfn, boolean int8MmaCapable) {
        boolean int8Tiles = int8MmaCapable && Qwen35Configuration.dequantGemmWidth(batchSize);
        long widest =
                int8Tiles
                        ? (long) config.numberOfValueHeads() * config.dim()
                        : widestTrunkWeights(config, denseFfn);
        return widest * Float.BYTES;
    }

    /**
     * Shared BLASLt prefill workspace estimate for {@code qwen35} ({@code denseFfn == true}) and
     * {@code qwen35moe} ({@code denseFfn == false}), matching {@link Qwen35BatchPrefillLayers}'s
     * allocation rules and displacing resident FP16 fragment projection copies when active.
     */
    public static Optional<BatchPrefillWorkspace> blasLtPrefillWorkspace(
            Qwen35Configuration config,
            int batchSize,
            ExecutionPolicy policy,
            boolean denseFfn,
            boolean allWeightsF16) {
        if (batchSize <= 1
                || !Qwen35BatchPrefillLayers.tensorCoresEnabled()
                || BatchPrefillGemmPolicy.simdgroup()) {
            return Optional.empty();
        }
        Target target = Target.of(policy);
        boolean blasLtFp8 = target.fp8BlasLt() && batchSize % 16 == 0;
        boolean blasLtFp16 =
                !blasLtFp8
                        && target.blasLt()
                        && !TensorCoreSupport.isInt8MmaCapable()
                        && Qwen35Configuration.dequantGemmWidth(batchSize);
        if (!blasLtFp8 && !blasLtFp16) {
            return Optional.empty();
        }
        return Optional.of(
                blasLtPrefillWorkspace(config, batchSize, denseFfn, blasLtFp8, allWeightsF16));
    }

    /** Pure formula for {@link #blasLtPrefillWorkspace}, factored for Class A unit tests. */
    public static BatchPrefillWorkspace blasLtPrefillWorkspace(
            Qwen35Configuration config,
            int batchSize,
            boolean denseFfn,
            boolean fp8,
            boolean allWeightsF16) {
        long dim = config.dim();
        long widestW = widestTrunkWeights(config, denseFfn);
        long widestIn =
                Math.max(
                        dim, Math.max(config.attentionOutputInputDim(), config.deltaNetValueDim()));
        long widestOut =
                Math.max(
                        Math.max(config.queryGateDim(), config.deltaNetConvDim()),
                        Math.max(dim, config.deltaNetValueDim()));
        if (denseFfn) {
            long hidden = config.hiddenDim();
            widestIn = Math.max(widestIn, hidden);
            widestOut = Math.max(widestOut, hidden);
        }
        long elemBytes = fp8 ? 1L : Short.BYTES;
        // FP16 BLASLt reuses wrapDequantScratchFP16 (when present) and reads F16 weights directly
        // in
        // place without allocating a decode buffer.
        long weightDecodeBytes = (!fp8 && allWeightsF16) ? 0L : widestW * elemBytes;
        long bytes =
                weightDecodeBytes
                        + (long) batchSize * widestIn * elemBytes
                        + (long) batchSize * Float.BYTES
                        + (long) batchSize * widestOut * Short.BYTES
                        + (32L << 20);
        return BatchPrefillWorkspace.withoutResidencyChoice(bytes);
    }

    /**
     * On HIP with matrix fragments, chunks of 2048 for the weights the fragment GEMMs decode again
     * for every chunk (K-quants and IQ4_XS): the decode is a fixed cost per chunk, and a wider
     * chunk spreads it. R9700, Qwen3.8-27B UD-Q4_K_M: pp2048 924 to 1231 tok/s, pp512 932 to 919.
     */
    @Override
    public int defaultPrefillBatch(DataType weights, BackendId backend, int fallback) {
        boolean decodedPerChunk =
                weights == DataType.Q4_K
                        || weights == DataType.Q5_K
                        || weights == DataType.Q6_K
                        || weights == DataType.IQ4_XS;
        return BackendId.of("hip").equals(backend) && PrefillFragments.enabled() && decodedPerChunk
                ? 2048
                : fallback;
    }

    static final Set<DataType> CUBLAS_FALLBACK_WEIGHTS = Set.of(DataType.Q8_0, DataType.F16);

    static final Set<DataType> BLAS_LT_WEIGHTS =
            Set.of(
                    DataType.F16,
                    DataType.Q8_0,
                    DataType.Q4_0,
                    DataType.Q4_1,
                    DataType.Q4_K,
                    DataType.Q5_K,
                    DataType.Q6_K,
                    DataType.IQ4_XS);

    /**
     * Pure, device-independent backend support declaration (never probes native libraries so the
     * CUDA {@code libcublasLt.so.12} resolution guard and backend-independent tests stay intact).
     * Active device capabilities, BLASLt availability, and prefill chunk width are verified at
     * runtime in {@link #nativeLibraryRuntimeUnsupportedFor}.
     */
    static Set<DataType> nativeLibraryWeightsFor(BackendId backend) {
        if (BackendId.HIP.equals(backend)) {
            return BLAS_LT_WEIGHTS;
        }
        if (BackendId.CUDA.equals(backend)) {
            return BlasLtPrefillOptions.fp8Enabled() ? BLAS_LT_WEIGHTS : CUBLAS_FALLBACK_WEIGHTS;
        }
        return Set.of();
    }

    /**
     * Runtime native-library admission check matching {@link Qwen35BatchPrefillLayers} BLASLt and
     * cuBLAS/hipBLAS dispatch rules, evaluated only after static backend/mode checks and library
     * resolution guards pass.
     */
    static Optional<String> nativeLibraryRuntimeUnsupportedFor(
            Combination c, ExecutionPolicy policy) {
        return nativeLibraryRuntimeUnsupportedFor(
                c.backend(),
                c.weights(),
                policy.prefillBatchSize(),
                Qwen35BatchPrefillLayers.tensorCoresEnabled(),
                BlasLtPrefillOptions.enabled(),
                BlasLtPrefillOptions.fp8Enabled(),
                TornadoDevices.target().capabilities().supports(DeviceCapability.FP8_MATRIX_CORES),
                NativePrefillSupport.blasLtAvailable(),
                NativePrefillSupport.fp8BlasLtAvailable(),
                TensorCoreSupport.isInt8MmaCapable());
    }

    /** Pure rule for {@link #nativeLibraryRuntimeUnsupportedFor}, factored for Class A tests. */
    public static Optional<String> nativeLibraryRuntimeUnsupportedFor(
            BackendId backend,
            DataType weights,
            int batchSize,
            boolean tensorCoresEnabled,
            boolean blasLtEnabled,
            boolean fp8Enabled,
            boolean fp8Capable,
            boolean blasLtAvailable,
            boolean fp8BlasLtAvailable,
            boolean int8MmaCapable) {
        if (weights == DataType.Q8_0) {
            // Q8_0 always has CublasLayerProjections (cuBLAS / hipBLAS) even if BLASLt cannot run
            // at this width or capability.
            return Optional.empty();
        }
        if (weights == DataType.F16) {
            // F16 cuBLAS/hipBLAS form in Qwen35BatchPrefillLayers.cublasForm requires tensorCores.
            if (tensorCoresEnabled) {
                return Optional.empty();
            }
            return Optional.of(
                    "native F16 prefill requires -Djitllm.qwen35.tensorCores=true on " + backend);
        }
        boolean blasLtFp8Usable =
                tensorCoresEnabled
                        && blasLtEnabled
                        && fp8Enabled
                        && batchSize % 16 == 0
                        && fp8Capable
                        && fp8BlasLtAvailable;
        boolean blasLtFp16Usable =
                tensorCoresEnabled
                        && blasLtEnabled
                        && blasLtAvailable
                        && !int8MmaCapable
                        && Qwen35Configuration.dequantGemmWidth(batchSize);
        if (blasLtFp8Usable || blasLtFp16Usable) {
            return Optional.empty();
        }
        return Optional.of(
                "BLASLt prefill is not available for "
                        + weights
                        + " on "
                        + backend
                        + " at batch width "
                        + batchSize
                        + " on this device");
    }

    /** Intersects {@link #nativeLibraryWeightsFor(BackendId)} with a provider's supported types. */
    static Set<DataType> nativeLibraryWeightsFor(BackendId backend, Set<DataType> supported) {
        Set<DataType> base = nativeLibraryWeightsFor(backend);
        if (base.isEmpty()) {
            return Set.of();
        }
        java.util.EnumSet<DataType> filtered = java.util.EnumSet.noneOf(DataType.class);
        for (DataType dt : base) {
            if (supported.contains(dt)) {
                filtered.add(dt);
            }
        }
        return java.util.Collections.unmodifiableSet(filtered);
    }

    @Override
    public Set<DataType> nativeLibraryWeights(BackendId backend) {
        return nativeLibraryWeightsFor(backend, supportedDataTypes());
    }

    @Override
    public Optional<String> nativeLibraryRuntimeUnsupported(
            Combination combination, ExecutionPolicy policy) {
        return nativeLibraryRuntimeUnsupportedFor(combination, policy);
    }
}

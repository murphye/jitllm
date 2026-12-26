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
package org.beehive.jitllm.backend.tornado.layers.museglimmer;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.IntStream;
import org.beehive.jitllm.backend.tornado.dflash.DFlash2Kernels;
import org.beehive.jitllm.backend.tornado.dflash.DFlash2Workspace;
import org.beehive.jitllm.backend.tornado.kernels.FragmentAttentionKernels;
import org.beehive.jitllm.backend.tornado.kernels.MuseGlimmerPrefillKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ4_K;
import org.beehive.jitllm.backend.tornado.kernels.WindowAttentionKernels;
import org.beehive.jitllm.backend.tornado.layers.BatchPrefillTransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.layers.PrefillFamily;
import org.beehive.jitllm.backend.tornado.layers.TensorCoreBatchAttention;
import org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace;
import org.beehive.jitllm.backend.tornado.ops.nativelib.nvidia.NativePrefillSupport;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspaces;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.weights.MuseGlimmerLayerWeights;
import org.beehive.jitllm.inference.weights.tornado.MuseGlimmerTornadoWeights;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.cublas.CuBlasLt;

/**
 * Fused AMD HIP {@code hipBLASLt} batched prefill for Meta Muse Glimmer 1.5 Q4_K.
 *
 * <p>Supports two precision modes over the exact same fused layer pipeline, both using per-matrix
 * static Q4_K weight bounds and dynamic per-row activation scaling so neither FP16 activations nor
 * FP16 GEMM outputs can overflow (strict output bound {@code <= 32,768 < 65,504}):
 *
 * <ul>
 *   <li><b>FP16 (default):</b> {@code CuBlasLt::ltMatmulFP16} (FP16→FP16 with 32 MiB hipBLASLt
 *       workspace), fusing {@code Q|K|V|Gate} into one GEMM, aliasing disjoint GEMM outputs, and
 *       fusing Muse Glimmer's per-layer norms, RoPE+Q16, gated attention combine, SwiGLU, and
 *       residual updates.
 *   <li><b>FP8 E4M3 ({@code -Djitllm.museglimmer.prefill.fp8=true}):</b> {@code
 *       CuBlasLt::ltMatmulFP8} (OCP FP8 E4M3→FP16) unlocking RDNA 4's 2× FP8 WMMA rate and halving
 *       Q4_K dequantization scratch bandwidth.
 * </ul>
 *
 * <p>Preserves exact per-layer graph naming ({@code batchPrefillLayer_0 .. N-1}) and weight/KV
 * ownership so {@link MuseGlimmerLayersDecode}, {@link MuseGlimmerActivation}, {@link
 * PrefillFamily} narrow chunks, and experimental DFlash2 taps compose without modification.
 */
public final class MuseGlimmerLayersBatchPrefillLt
        implements BatchPrefillTransformerLayerTaskGraphs {

    /** Set {@code -Djitllm.museglimmer.prefill.lt=false} to fall back to generic hipBLAS FP32. */
    public static final String ENABLED_PROPERTY = "jitllm.museglimmer.prefill.lt";

    /** Set {@code -Djitllm.museglimmer.prefill.fp8=true} to use hipBLASLt OCP FP8 E4M3 GEMMs. */
    public static final String FP8_PROPERTY = "jitllm.museglimmer.prefill.fp8";

    /** Upper bound on every FP16 GEMM output element (strictly below FP16 max 65,504). */
    static final float FP16_SAFE_DOT_BOUND = 32768.0f;

    private static final int TILE = 128;
    private static final int TARGET_ATTN_GROUPS =
            Integer.getInteger("jitllm.prefill.attentionGroups", 512);
    private static final int MAX_ATTN_SPLITS = 16;
    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfInt LE_INT =
            ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private final MuseGlimmerState state;
    private final MuseGlimmerTornadoWeights weights;
    private final MuseGlimmerConfiguration config;
    private final KernelContext context;
    private final PrefillFamily family;
    private final int batchSize;
    private final int paddedBatch;
    private final boolean fp8;
    private final int splits;

    // Shared device intermediates (owned by primary, reused by narrow family).
    private final HalfFloatArray gemmOut16;
    private final HalfFloatArray queries16;
    private final FloatArray partialO;
    private final FloatArray partialML;
    private final HalfFloatArray weightScratch16; // non-null when !fp8
    private final ByteArray weightScratch8; // non-null when fp8
    private final ByteArray actIn8; // non-null when fp8
    private final FloatArray rowScale;
    private final FloatArray qkvRowScale;

    // Per-layer Q4_K header weight amax bounds (computed once on primary for both FP16 and FP8).
    private final float[] amaxQkvGate;
    private final float[] amaxWo;
    private final float[] amaxGateUp;
    private final float[] amaxW2;

    private final List<ImmutableTaskGraph> layerITGs;
    private String lastLayerTaskGraphID;

    public static boolean fp8Enabled() {
        return Boolean.getBoolean(FP8_PROPERTY);
    }

    public static boolean enabledByProperty() {
        return !"false".equalsIgnoreCase(System.getProperty(ENABLED_PROPERTY));
    }

    /**
     * Output scale factor restoring exact FP32 magnitudes after bounded-output FP16/FP8 GEMM.
     * Paired with {@link #gemmAlpha(float, int, boolean)}, guarantees every FP16 GEMM output sits
     * within {@code [-32768, +32768]}.
     */
    public static float gemmOutScale(float amaxW, int k) {
        float safeAmax = Math.max(amaxW, 1e-6f);
        float kBound = Math.max(1.0f, k / FP16_SAFE_DOT_BOUND);
        return safeAmax * kBound;
    }

    /** {@code alpha} passed to {@code ltMatmulFP16} or {@code ltMatmulFP8} matching {@link #gemmOutScale}. */
    public static float gemmAlpha(float amaxW, int k, boolean fp8) {
        float kBound = Math.max(1.0f, k / FP16_SAFE_DOT_BOUND);
        if (fp8) {
            return 1.0f
                    / (MuseGlimmerPrefillKernels.FP8_E4M3_MAX
                            * MuseGlimmerPrefillKernels.FP8_E4M3_MAX
                            * kBound);
        }
        return 1.0f / (Math.max(amaxW, 1e-6f) * kBound);
    }

    /** Whether {@code hipBLASLt} fused prefill applies to this Muse Glimmer session. */
    public static boolean eligible(
            MuseGlimmerState state,
            MuseGlimmerTornadoWeights weights,
            MuseGlimmerConfiguration config,
            int batchSize) {
        if (!enabledByProperty()
                || !state.executionPolicy().nativeLibraries()
                || !state.usesFp16KeyValueCache()
                || !NativePrefillSupport.hipBlasLtAvailable()
                || !TensorCoreBatchAttention.pagedFor(config.headSize())
                || (state.kvBlockCfg & 0xFFFF) % 16 != 0) {
            return false;
        }
        int padded = (batchSize + 127) & ~127;
        if (padded % TILE != 0
                || config.dim() % 4 != 0
                || config.hiddenDim() % 4 != 0
                || config.queryDim() % 4 != 0
                || config.queryDim() > 4096) {
            return false;
        }
        return allPrefillProjectionsQ4K(weights);
    }

    /**
     * Preflight eligibility check using metadata alone (for {@link
     * org.beehive.jitllm.backend.tornado.plan.MuseGlimmerPlanProvider}). Callers must separately
     * verify that every per-layer projection tensor is uniformly Q4_K.
     */
    public static boolean eligibleForPreflight(
            DataType weightsType,
            MuseGlimmerConfiguration config,
            ExecutionPolicy policy,
            boolean fp16Cache) {
        return enabledByProperty()
                && weightsType == DataType.Q4_K
                && policy.nativeLibraries()
                && fp16Cache
                && NativePrefillSupport.hipBlasLtAvailable()
                && TensorCoreBatchAttention.pagedFor(config.headSize())
                && config.dim() % 4 == 0
                && config.hiddenDim() % 4 == 0
                && config.queryDim() % 4 == 0
                && config.queryDim() <= 4096;
    }

    /** Exact device workspace and bound staging bytes allocated by {@link MuseGlimmerLayersBatchPrefillLt}. */
    public static BatchPrefillWorkspace workspace(
            MuseGlimmerConfiguration config, int batchSize) {
        return workspace(config, batchSize, fp8Enabled());
    }

    /** Same as {@link #workspace(MuseGlimmerConfiguration, int)} with FP8 mode explicit. */
    public static BatchPrefillWorkspace workspace(
            MuseGlimmerConfiguration config, int batchSize, boolean fp8) {
        int padded = (batchSize + 127) & ~127;
        int dim = config.dim();
        int qDim = config.queryDim();
        int kvDim = config.kvDim();
        int qkvGateDim = qDim + 2 * kvDim + qDim;
        int hidden = config.hiddenDim();
        int heads = config.numberOfHeads();
        long widestWeights =
                Math.max(
                        Math.max((long) qkvGateDim * dim, (long) dim * qDim),
                        Math.max(2L * hidden * dim, (long) dim * hidden));
        long widestOut = Math.max(Math.max(qkvGateDim, dim), 2L * hidden);
        long widestAct = Math.max(Math.max(dim, hidden), qDim);
        long partialRows = partialRows(padded, heads);

        long bytes = 0L;
        // Shared FP16 GEMM output buffer (disjoint lifetimes across qkvGate, wo, gateUp, w2) +
        // queries16
        bytes += ((long) padded * (widestOut + qDim)) * Short.BYTES;
        // Attention split partials
        bytes += partialRows * (qDim + heads * 2L) * Float.BYTES;
        // Dynamic per-row activation scale arrays (rowScale + qkvRowScale)
        bytes += 2L * padded * Float.BYTES;
        if (fp8) {
            // FP8 weight scratch + shared FP8 activation carrier
            bytes += widestWeights;
            bytes += (long) padded * widestAct;
        } else {
            // FP16 weight scratch
            bytes += widestWeights * Short.BYTES;
        }
        // hipBLASLt internal 32 MiB workspace allocated by HipBlasLtLibraryProvider
        bytes += 32L << 20;

        // Shared state.workspace staging actually bound on device by BatchPrefillActivation + Lt:
        // wrapXBatch always, plus the 4 FP16 activation carriers in FP16 mode (none of the FP32
        // QKV/gate/Wo/gateUp/W2 result arrays are ever bound on device).
        long stagingBytes = (long) batchSize * dim * Float.BYTES;
        if (!fp8) {
            stagingBytes += (long) padded * (2L * dim + qDim + hidden) * Short.BYTES;
        }
        return BatchPrefillWorkspace.withoutResidencyChoiceReplacingStaging(bytes, stagingBytes);
    }

    public static boolean allPrefillProjectionsQ4K(MuseGlimmerTornadoWeights weights) {
        MuseGlimmerLayerWeights<TornadoTensor> extra = weights.layers();
        int nl = weights.wqLayered.length;
        for (int l = 0; l < nl; l++) {
            if (weights.wqLayered[l].dataType() != DataType.Q4_K
                    || weights.wkLayered[l].dataType() != DataType.Q4_K
                    || weights.wvLayered[l].dataType() != DataType.Q4_K
                    || weights.woLayered[l].dataType() != DataType.Q4_K
                    || extra.outputGate()[l].dataType() != DataType.Q4_K
                    || weights.w1Layered[l].dataType() != DataType.Q4_K
                    || weights.w2Layered[l].dataType() != DataType.Q4_K
                    || weights.w3Layered[l].dataType() != DataType.Q4_K) {
                return false;
            }
        }
        return nl > 0;
    }

    public MuseGlimmerLayersBatchPrefillLt(
            MuseGlimmerState state,
            MuseGlimmerTornadoWeights weights,
            MuseGlimmerConfiguration config,
            int batchSize) {
        MuseGlimmerLayers.requireAttention(state, config);
        this.state = state;
        this.weights = weights;
        this.config = config;
        this.batchSize = batchSize;
        this.paddedBatch = (batchSize + 127) & ~127;
        this.fp8 = fp8Enabled();
        this.family = PrefillFamily.of(state);
        this.splits = attnSplits(paddedBatch, config.numberOfHeads());

        MuseGlimmerLayersBatchPrefillLt primary =
                family.primary(MuseGlimmerLayersBatchPrefillLt.class);
        if (primary != null) {
            this.context = primary.context;
            this.gemmOut16 = primary.gemmOut16;
            this.queries16 = primary.queries16;
            this.partialO = primary.partialO;
            this.partialML = primary.partialML;
            this.weightScratch16 = primary.weightScratch16;
            this.weightScratch8 = primary.weightScratch8;
            this.actIn8 = primary.actIn8;
            this.rowScale = primary.rowScale;
            this.qkvRowScale = primary.qkvRowScale;
            this.amaxQkvGate = primary.amaxQkvGate;
            this.amaxWo = primary.amaxWo;
            this.amaxGateUp = primary.amaxGateUp;
            this.amaxW2 = primary.amaxW2;
        } else {
            this.context = new KernelContext();
            int dim = config.dim();
            int qDim = config.queryDim();
            int kvDim = config.kvDim();
            int qkvGateDim = qDim + 2 * kvDim + qDim;
            int hidden = config.hiddenDim();
            int heads = config.numberOfHeads();
            long widestWeights =
                    Math.max(
                            Math.max((long) qkvGateDim * dim, (long) dim * qDim),
                            Math.max(2L * hidden * dim, (long) dim * hidden));
            long widestOut = Math.max(Math.max(qkvGateDim, dim), 2L * hidden);
            long widestAct = Math.max(Math.max(dim, hidden), qDim);
            long pRows = partialRows(paddedBatch, heads);

            this.gemmOut16 = TornadoWorkspaces.halfFloats(Math.toIntExact(paddedBatch * widestOut));
            this.queries16 = TornadoWorkspaces.halfFloats(Math.toIntExact((long) paddedBatch * qDim));
            this.partialO = TornadoWorkspaces.floats(Math.toIntExact(pRows * qDim));
            this.partialML = TornadoWorkspaces.floats(Math.toIntExact(pRows * heads * 2L));
            this.rowScale = TornadoWorkspaces.floats(paddedBatch);
            this.qkvRowScale = TornadoWorkspaces.floats(paddedBatch);
            int nl = config.numberOfLayers();
            this.amaxQkvGate = new float[nl];
            this.amaxWo = new float[nl];
            this.amaxGateUp = new float[nl];
            this.amaxW2 = new float[nl];
            computeLayerWeightAmaxes(weights, amaxQkvGate, amaxWo, amaxGateUp, amaxW2);
            if (fp8) {
                this.weightScratch16 = null;
                this.weightScratch8 = new ByteArray(Math.toIntExact(widestWeights));
                this.actIn8 = new ByteArray(Math.toIntExact((long) paddedBatch * widestAct));
            } else {
                this.weightScratch16 = new HalfFloatArray(Math.toIntExact(widestWeights));
                this.weightScratch8 = null;
                this.actIn8 = null;
            }
        }

        this.layerITGs =
                IntStream.range(0, config.numberOfLayers())
                        .mapToObj(this::createLayerGraph)
                        .map(TaskGraph::snapshot)
                        .toList();
    }

    /** Exposed for Class A tests verifying activation buffer sizing. */
    int fp8ActivationBytes() {
        return actIn8 != null ? actIn8.getSize() : 0;
    }

    @Override
    public String describeProjections() {
        return fp8
                ? "FP8 E4M3 hipBLASLt (fused Q|K|V|Gate)"
                : "FP16 hipBLASLt (fused Q|K|V|Gate)";
    }

    @Override
    public String describeNativeLibraries() {
        return "hipBLASLt";
    }

    @Override
    public String describeAttention() {
        return "paged fragment flash attention (fused gated combine)";
    }

    private Object[] sharedBuffers() {
        var ws = state.workspace;
        if (fp8) {
            return new Object[] {
                context,
                gemmOut16,
                queries16,
                partialO,
                partialML,
                weightScratch8,
                actIn8,
                rowScale,
                qkvRowScale
            };
        }
        return new Object[] {
            context,
            ws.wrapXbFP16Batch,
            ws.attnOutFP16,
            ws.normedXFFNFP16,
            ws.wrapHbFP16Batch,
            gemmOut16,
            queries16,
            partialO,
            partialML,
            weightScratch16,
            rowScale,
            qkvRowScale
        };
    }

    private TaskGraph createLayerGraph(int l) {
        String graphName = GraphNames.batchPrefillLayer(l);
        if (l == config.numberOfLayers() - 1) {
            lastLayerTaskGraphID = graphName;
        }
        TaskGraph graph = family.taskGraph(graphName);
        var ws = state.workspace;
        MuseGlimmerLayerWeights<TornadoTensor> extra = weights.layers();

        // 1. Bind per-chunk & persistent scratch buffers.
        if (l == 0) {
            graph.transferToDevice(DataTransferMode.EVERY_EXECUTION, ws.batchStartPosHolder);
            graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, sharedBuffers());
            graph.consumeFromDevice(GraphNames.PREFILL_ACTIVATION, ws.wrapXBatch);
        } else {
            String pred = family.batchPrefillLayer(l - 1);
            graph.consumeFromDevice(pred, ws.wrapXBatch, ws.batchStartPosHolder);
            graph.consumeFromDevice(pred, sharedBuffers());
        }

        // 2. Bind split sliding/global KV caches (exact same ownership as MMA path).
        boolean sliding = config.isSlidingWindowLayer(l);
        HalfFloatArray keyCache;
        HalfFloatArray valueCache;
        IntArray blockTable;
        int cacheLayer;
        int blockCfg;
        int blockStride;
        if (sliding) {
            keyCache = ws.wrapSlidingKeyCacheFP16;
            valueCache = ws.wrapSlidingValueCacheFP16;
            blockTable = ws.wrapSlidingBlockTable;
            cacheLayer = config.slidingWindowLayerIndex(l);
            blockCfg = state.slidingKvBlockCfg;
            blockStride = state.slidingKvBlockStride;
            int prevSliding = config.previousSlidingWindowLayer(l);
            if (prevSliding < 0) {
                graph.transferToDevice(
                        DataTransferMode.FIRST_EXECUTION, keyCache, valueCache, blockTable);
            } else {
                graph.consumeFromDevice(
                        family.batchPrefillLayer(prevSliding), keyCache, valueCache, blockTable);
            }
        } else {
            int g = config.globalLayerIndex(l);
            keyCache = ws.wrapGlobalKeyCachesFP16[g];
            valueCache = ws.wrapGlobalValueCachesFP16[g];
            blockTable = ws.wrapBlockTable;
            cacheLayer = 0;
            blockCfg = state.kvBlockCfg;
            blockStride = state.kvBlockStride;
            graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, keyCache, valueCache);
            int prevGlobal = config.previousGlobalLayer(l);
            if (prevGlobal < 0) {
                graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, blockTable);
            } else {
                graph.consumeFromDevice(family.batchPrefillLayer(prevGlobal), blockTable);
            }
        }

        // 3. Upload layer weights + RoPE inverse frequencies (shared with decode and DFlash2).
        List<Object> wList = new ArrayList<>(15);
        for (Object o : MuseGlimmerLayers.layerWeights(weights, l)) {
            wList.add(o);
        }
        wList.add(weights.freq_cis_realFlat.asFloatArray());
        UnifiedMemoryWeights.upload(graph, ws, wList.toArray());

        int dim = config.dim();
        int qDim = config.queryDim();
        int kvDim = config.kvDim();
        int qkvGateDim = qDim + 2 * kvDim + qDim;
        int hidden = config.hiddenDim();
        int headSize = config.headSize();
        int heads = config.numberOfHeads();
        int kvHeads = config.numberOfKeyValueHeads();
        int kvMul = config.kvMul();
        float rmsEps = config.rmsNormEps();
        float postEps = MuseGlimmerConfiguration.POST_NORM_EPS;

        // 4. Optional DFlash2 feature tap (on layer l > 0, before attention norm; on l == 0, after
        // embedding norm below).
        DFlash2Workspace dflash = ws.dflash2;
        int tapSlot = dflash != null ? dflash.config.targetLayerSlot(l) : -1;
        if (tapSlot >= 0) {
            if (tapSlot == 0) {
                graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, dflash.prefillFeatures);
            } else {
                int prevTapLayer = dflash.config.targetLayers()[tapSlot - 1];
                graph.consumeFromDevice(
                        family.batchPrefillLayer(prevTapLayer), dflash.prefillFeatures);
            }
        }

        // 5. Layer entry: embedding norm (l == 0) + attention pre-RMSNorm -> row-scaled FP16/FP8.
        if (l == 0) {
            if (fp8) {
                graph.task(
                        "attn_rms",
                        MuseGlimmerPrefillKernels::normalizeEmbeddingThenRmsFP8,
                        context,
                        ws.batchStartPosHolder,
                        ws.wrapXBatch,
                        weights.rms_att_weightLayered[l].asFloatArray(),
                        actIn8,
                        qkvRowScale,
                        dim,
                        rmsEps);
            } else {
                graph.task(
                        "attn_rms",
                        MuseGlimmerPrefillKernels::normalizeEmbeddingThenRmsFP16,
                        context,
                        ws.batchStartPosHolder,
                        ws.wrapXBatch,
                        weights.rms_att_weightLayered[l].asFloatArray(),
                        ws.wrapXbFP16Batch,
                        qkvRowScale,
                        dim,
                        rmsEps);
            }
            if (tapSlot >= 0) {
                appendDFlashTap(graph, dflash, tapSlot);
            }
        } else {
            if (tapSlot >= 0) {
                appendDFlashTap(graph, dflash, tapSlot);
            }
            if (fp8) {
                graph.task(
                        "attn_rms",
                        MuseGlimmerPrefillKernels::rmsNormToFP8,
                        context,
                        ws.batchStartPosHolder,
                        ws.wrapXBatch,
                        weights.rms_att_weightLayered[l].asFloatArray(),
                        actIn8,
                        qkvRowScale,
                        dim,
                        rmsEps);
            } else {
                graph.task(
                        "attn_rms",
                        MuseGlimmerPrefillKernels::rmsNormToFP16,
                        context,
                        ws.batchStartPosHolder,
                        ws.wrapXBatch,
                        weights.rms_att_weightLayered[l].asFloatArray(),
                        ws.wrapXbFP16Batch,
                        qkvRowScale,
                        dim,
                        rmsEps);
            }
        }

        // 6. Fused Q | K | V | Gate projection (4 Q4_K decodes + 1 bounded-output hipBLASLt GEMM).
        float qkvAmax = amaxQkvGate[l];
        float qkvOutScale = gemmOutScale(qkvAmax, dim);
        float qkvAlpha = gemmAlpha(qkvAmax, dim, fp8);
        if (fp8) {
            float invWScale = MuseGlimmerPrefillKernels.FP8_E4M3_MAX / qkvAmax;
            decodeQ4KToFP8(graph, "qDecode", weights.wqLayered[l], 0, qDim * dim, invWScale);
            decodeQ4KToFP8(
                    graph, "kDecode", weights.wkLayered[l], qDim * dim, kvDim * dim, invWScale);
            decodeQ4KToFP8(
                    graph,
                    "vDecode",
                    weights.wvLayered[l],
                    (qDim + kvDim) * dim,
                    kvDim * dim,
                    invWScale);
            decodeQ4KToFP8(
                    graph,
                    "gateDecode",
                    extra.outputGate()[l],
                    (qDim + 2 * kvDim) * dim,
                    qDim * dim,
                    invWScale);
            graph.libraryTask(
                    "qkvGateProj",
                    CuBlasLt::ltMatmulFP8,
                    1,
                    0,
                    qkvGateDim,
                    paddedBatch,
                    dim,
                    qkvAlpha,
                    weightScratch8,
                    dim,
                    actIn8,
                    dim,
                    0.0f,
                    gemmOut16,
                    qkvGateDim);
        } else {
            decodeQ4KToFP16(graph, "qDecode", weights.wqLayered[l], 0, qDim * dim);
            decodeQ4KToFP16(graph, "kDecode", weights.wkLayered[l], qDim * dim, kvDim * dim);
            decodeQ4KToFP16(
                    graph, "vDecode", weights.wvLayered[l], (qDim + kvDim) * dim, kvDim * dim);
            decodeQ4KToFP16(
                    graph,
                    "gateDecode",
                    extra.outputGate()[l],
                    (qDim + 2 * kvDim) * dim,
                    qDim * dim);
            graph.libraryTask(
                    "qkvGateProj",
                    CuBlasLt::ltMatmulFP16,
                    1,
                    0,
                    qkvGateDim,
                    paddedBatch,
                    dim,
                    qkvAlpha,
                    weightScratch16,
                    dim,
                    ws.wrapXbFP16Batch,
                    dim,
                    0.0f,
                    gemmOut16,
                    qkvGateDim);
        }

        // 7. Fused Q/K RMSNorm + RoPE + direct FP16 queries16 + paged KV write.
        graph.task(
                "batch_rope_kv",
                MuseGlimmerPrefillKernels::normRotateCacheRowsFP16,
                context,
                ws.batchStartPosHolder,
                gemmOut16,
                qkvRowScale,
                qkvOutScale,
                queries16,
                extra.queryNorm()[l].asFloatArray(),
                extra.keyNorm()[l].asFloatArray(),
                weights.freq_cis_realFlat.asFloatArray(),
                keyCache,
                valueCache,
                heads | (kvHeads << 16),
                headSize,
                qkvGateDim,
                rmsEps,
                sliding ? 1 : 0,
                cacheLayer,
                blockTable,
                blockCfg,
                blockStride);

        // 8. Paged fragment flash attention (sliding window or global).
        graph.task(
                "attn_vtail",
                FragmentAttentionKernels::zeroPagedValueTail,
                context,
                ws.batchStartPosHolder,
                valueCache,
                cacheLayer,
                kvDim,
                blockTable,
                blockCfg,
                blockStride);
        int window = config.window(l);
        if (window > 0) {
            graph.task(
                    "attn_flash",
                    WindowAttentionKernels::prefillFragmentHead128Window,
                    context,
                    ws.batchStartPosHolder,
                    queries16,
                    keyCache,
                    valueCache,
                    partialO,
                    partialML,
                    heads,
                    kvMul,
                    qDim,
                    paddedBatch / FragmentAttentionKernels.ROWS,
                    splits,
                    (float) (1.0 / Math.sqrt(headSize)),
                    cacheLayer,
                    kvDim,
                    blockTable,
                    blockCfg,
                    blockStride,
                    window);
        } else {
            graph.task(
                    "attn_flash",
                    FragmentAttentionKernels::flashHead128Paged,
                    context,
                    ws.batchStartPosHolder,
                    queries16,
                    keyCache,
                    valueCache,
                    partialO,
                    partialML,
                    heads,
                    kvMul,
                    qDim,
                    paddedBatch / FragmentAttentionKernels.ROWS,
                    splits,
                    (float) (1.0 / Math.sqrt(headSize)),
                    cacheLayer,
                    kvDim,
                    blockTable,
                    blockCfg,
                    blockStride);
        }

        // 9. Fused split-attention combine + sigmoid(gate) -> row-scaled FP16 or FP8.
        int gateOffset = qDim + 2 * kvDim;
        if (fp8) {
            graph.task(
                    "attn_combine_gated",
                    MuseGlimmerPrefillKernels::combineGatedFP8,
                    context,
                    ws.batchStartPosHolder,
                    partialO,
                    partialML,
                    gemmOut16,
                    qkvRowScale,
                    qkvOutScale,
                    actIn8,
                    rowScale,
                    heads,
                    qDim,
                    qkvGateDim,
                    gateOffset,
                    paddedBatch,
                    splits,
                    headSize);
        } else {
            graph.task(
                    "attn_combine_gated",
                    MuseGlimmerPrefillKernels::combineGatedFP16,
                    context,
                    ws.batchStartPosHolder,
                    partialO,
                    partialML,
                    gemmOut16,
                    qkvRowScale,
                    qkvOutScale,
                    ws.attnOutFP16,
                    rowScale,
                    heads,
                    qDim,
                    qkvGateDim,
                    gateOffset,
                    paddedBatch,
                    splits,
                    headSize);
        }

        // 10. Attention output projection (wo, bounded FP16 output).
        float woAmax = amaxWo[l];
        float woOutScale = gemmOutScale(woAmax, qDim);
        float woAlpha = gemmAlpha(woAmax, qDim, fp8);
        if (fp8) {
            float invWScale = MuseGlimmerPrefillKernels.FP8_E4M3_MAX / woAmax;
            decodeQ4KToFP8(graph, "woDecode", weights.woLayered[l], 0, dim * qDim, invWScale);
            graph.libraryTask(
                    "woProj",
                    CuBlasLt::ltMatmulFP8,
                    1,
                    0,
                    dim,
                    paddedBatch,
                    qDim,
                    woAlpha,
                    weightScratch8,
                    qDim,
                    actIn8,
                    qDim,
                    0.0f,
                    gemmOut16,
                    dim);
        } else {
            decodeQ4KToFP16(graph, "woDecode", weights.woLayered[l], 0, dim * qDim);
            graph.libraryTask(
                    "woProj",
                    CuBlasLt::ltMatmulFP16,
                    1,
                    0,
                    dim,
                    paddedBatch,
                    qDim,
                    woAlpha,
                    weightScratch16,
                    qDim,
                    ws.attnOutFP16,
                    qDim,
                    0.0f,
                    gemmOut16,
                    dim);
        }

        // 11. Fused post-attention norm + residual add + FFN pre-RMSNorm -> row-scaled FP16/FP8.
        if (fp8) {
            graph.task(
                    "attn_post_ffn_rms",
                    MuseGlimmerPrefillKernels::addNormalizedThenRmsFP8,
                    context,
                    ws.batchStartPosHolder,
                    gemmOut16,
                    woOutScale,
                    ws.wrapXBatch,
                    extra.postAttentionNorm()[l].asFloatArray(),
                    weights.rms_ffn_weightLayered[l].asFloatArray(),
                    actIn8,
                    rowScale,
                    dim,
                    postEps,
                    rmsEps);
        } else {
            graph.task(
                    "attn_post_ffn_rms",
                    MuseGlimmerPrefillKernels::addNormalizedThenRmsFP16,
                    context,
                    ws.batchStartPosHolder,
                    gemmOut16,
                    woOutScale,
                    ws.wrapXBatch,
                    extra.postAttentionNorm()[l].asFloatArray(),
                    weights.rms_ffn_weightLayered[l].asFloatArray(),
                    ws.normedXFFNFP16,
                    rowScale,
                    dim,
                    postEps,
                    rmsEps);
        }

        // 12. Fused FFN gate | up projection (bounded FP16 output).
        float gateUpAmax = amaxGateUp[l];
        float gateUpOutScale = gemmOutScale(gateUpAmax, dim);
        float gateUpAlpha = gemmAlpha(gateUpAmax, dim, fp8);
        if (fp8) {
            float invWScale = MuseGlimmerPrefillKernels.FP8_E4M3_MAX / gateUpAmax;
            decodeQ4KToFP8(graph, "ffnGateDecode", weights.w1Layered[l], 0, hidden * dim, invWScale);
            decodeQ4KToFP8(
                    graph,
                    "ffnUpDecode",
                    weights.w3Layered[l],
                    hidden * dim,
                    hidden * dim,
                    invWScale);
            graph.libraryTask(
                    "gateUpProj",
                    CuBlasLt::ltMatmulFP8,
                    1,
                    0,
                    2 * hidden,
                    paddedBatch,
                    dim,
                    gateUpAlpha,
                    weightScratch8,
                    dim,
                    actIn8,
                    dim,
                    0.0f,
                    gemmOut16,
                    2 * hidden);
        } else {
            decodeQ4KToFP16(graph, "ffnGateDecode", weights.w1Layered[l], 0, hidden * dim);
            decodeQ4KToFP16(graph, "ffnUpDecode", weights.w3Layered[l], hidden * dim, hidden * dim);
            graph.libraryTask(
                    "gateUpProj",
                    CuBlasLt::ltMatmulFP16,
                    1,
                    0,
                    2 * hidden,
                    paddedBatch,
                    dim,
                    gateUpAlpha,
                    weightScratch16,
                    dim,
                    ws.normedXFFNFP16,
                    dim,
                    0.0f,
                    gemmOut16,
                    2 * hidden);
        }

        // 13. Half-bandwidth SwiGLU -> row-scaled FP16 or FP8.
        if (fp8) {
            graph.task(
                    "swiglu",
                    MuseGlimmerPrefillKernels::swigluFP8,
                    context,
                    ws.batchStartPosHolder,
                    gemmOut16,
                    gateUpOutScale,
                    actIn8,
                    rowScale,
                    hidden);
        } else {
            graph.task(
                    "swiglu",
                    MuseGlimmerPrefillKernels::swigluFP16,
                    context,
                    ws.batchStartPosHolder,
                    gemmOut16,
                    gateUpOutScale,
                    ws.wrapHbFP16Batch,
                    rowScale,
                    hidden);
        }

        // 14. FFN down projection (w2, bounded FP16 output).
        float w2Amax = amaxW2[l];
        float w2OutScale = gemmOutScale(w2Amax, hidden);
        float w2Alpha = gemmAlpha(w2Amax, hidden, fp8);
        if (fp8) {
            float invWScale = MuseGlimmerPrefillKernels.FP8_E4M3_MAX / w2Amax;
            decodeQ4KToFP8(graph, "downDecode", weights.w2Layered[l], 0, dim * hidden, invWScale);
            graph.libraryTask(
                    "w2Proj",
                    CuBlasLt::ltMatmulFP8,
                    1,
                    0,
                    dim,
                    paddedBatch,
                    hidden,
                    w2Alpha,
                    weightScratch8,
                    hidden,
                    actIn8,
                    hidden,
                    0.0f,
                    gemmOut16,
                    dim);
        } else {
            decodeQ4KToFP16(graph, "downDecode", weights.w2Layered[l], 0, dim * hidden);
            graph.libraryTask(
                    "w2Proj",
                    CuBlasLt::ltMatmulFP16,
                    1,
                    0,
                    dim,
                    paddedBatch,
                    hidden,
                    w2Alpha,
                    weightScratch16,
                    hidden,
                    ws.wrapHbFP16Batch,
                    hidden,
                    0.0f,
                    gemmOut16,
                    dim);
        }

        // 15. Fused post-FFN norm + residual add into wrapXBatch.
        graph.task(
                "ffn_post_resid",
                MuseGlimmerPrefillKernels::addNormalizedFP16,
                context,
                ws.batchStartPosHolder,
                gemmOut16,
                rowScale,
                w2OutScale,
                ws.wrapXBatch,
                extra.postFeedForwardNorm()[l].asFloatArray(),
                dim,
                postEps);

        // 16. Persist outputs & KV cache on device.
        graph.persistOnDevice(ws.wrapXBatch, keyCache, valueCache, blockTable);
        return graph;
    }

    private void appendDFlashTap(TaskGraph graph, DFlash2Workspace dflash, int tapSlot) {
        graph.task(
                "dflash_tap",
                DFlash2Kernels::copyLayerFeatures,
                context,
                state.workspace.wrapXBatch,
                dflash.prefillFeatures,
                state.workspace.batchStartPosHolder,
                config.dim(),
                dflash.config.targetLayerCount(),
                tapSlot);
        graph.persistOnDevice(dflash.prefillFeatures);
    }

    private void decodeQ4KToFP16(
            TaskGraph graph, String taskName, TornadoTensor w, int destOffset, int n) {
        graph.task(
                taskName,
                TransformerComputeKernelsQ4_K::dequantizeQ4_KToFP16,
                context,
                w.asByteArray(),
                weightScratch16,
                destOffset,
                n);
    }

    private void decodeQ4KToFP8(
            TaskGraph graph,
            String taskName,
            TornadoTensor w,
            int destOffset,
            int n,
            float invWeightScale) {
        graph.task(
                taskName,
                MuseGlimmerPrefillKernels::dequantizeQ4_KToFP8Packed,
                context,
                w.asByteArray(),
                weightScratch8,
                destOffset,
                n,
                invWeightScale);
    }

    @Override
    public void updateGridScheduler(GridScheduler scheduler) {
        int dim = config.dim();
        int qDim = config.queryDim();
        int kvDim = config.kvDim();
        int hidden = config.hiddenDim();
        int heads = config.numberOfHeads();
        int kvHeads = config.numberOfKeyValueHeads();
        int local = MuseGlimmerPrefillKernels.LOCAL;
        int headLocal = MuseGlimmerPrefillKernels.HEAD_LOCAL;

        WorkerGrid rowGrid = WorkerGridFactory.genericWorker(paddedBatch * local, local);
        WorkerGrid ropeGrid =
                WorkerGridFactory.genericWorker(
                        paddedBatch * (heads + kvHeads) * headLocal, headLocal);
        WorkerGrid vtailGrid = elementwiseGrid(FragmentAttentionKernels.TAIL_ROWS * kvDim);
        WorkerGrid flashGrid =
                WorkerGridFactory.genericWorker(
                        (paddedBatch / FragmentAttentionKernels.ROWS)
                                * heads
                                * splits
                                * FragmentAttentionKernels.THREADS,
                        FragmentAttentionKernels.THREADS);

        WorkerGrid qDecGrid = decodeGrid(qDim * dim);
        WorkerGrid kvDecGrid = decodeGrid(kvDim * dim);
        WorkerGrid woDecGrid = decodeGrid(dim * qDim);
        WorkerGrid ffnDecGrid = decodeGrid(hidden * dim);

        DFlash2Workspace dflash = state.workspace.dflash2;
        WorkerGrid tapGrid =
                dflash != null
                        ? WorkerGridFactory.genericWorker(
                                ((batchSize * dim + DFlash2Kernels.NORM_LOCAL - 1)
                                                / DFlash2Kernels.NORM_LOCAL)
                                        * DFlash2Kernels.NORM_LOCAL,
                                DFlash2Kernels.NORM_LOCAL)
                        : null;

        for (int l = 0; l < config.numberOfLayers(); l++) {
            String p = family.batchPrefillLayer(l) + ".";
            scheduler.addWorkerGrid(p + "attn_rms", rowGrid);
            if (dflash != null && dflash.config.targetLayerSlot(l) >= 0) {
                scheduler.addWorkerGrid(p + "dflash_tap", tapGrid);
            }
            scheduler.addWorkerGrid(p + "qDecode", qDecGrid);
            scheduler.addWorkerGrid(p + "kDecode", kvDecGrid);
            scheduler.addWorkerGrid(p + "vDecode", kvDecGrid);
            scheduler.addWorkerGrid(p + "gateDecode", qDecGrid);
            scheduler.addWorkerGrid(p + "batch_rope_kv", ropeGrid);
            scheduler.addWorkerGrid(p + "attn_vtail", vtailGrid);
            scheduler.addWorkerGrid(p + "attn_flash", flashGrid);
            scheduler.addWorkerGrid(p + "attn_combine_gated", rowGrid);
            scheduler.addWorkerGrid(p + "woDecode", woDecGrid);
            scheduler.addWorkerGrid(p + "attn_post_ffn_rms", rowGrid);
            scheduler.addWorkerGrid(p + "ffnGateDecode", ffnDecGrid);
            scheduler.addWorkerGrid(p + "ffnUpDecode", ffnDecGrid);
            scheduler.addWorkerGrid(p + "swiglu", rowGrid);
            scheduler.addWorkerGrid(p + "downDecode", ffnDecGrid);
            scheduler.addWorkerGrid(p + "ffn_post_resid", rowGrid);
        }
    }

    private static WorkerGrid decodeGrid(int elements) {
        int threads = ((elements / 8 + 255) / 256) * 256;
        WorkerGrid1D g = new WorkerGrid1D(threads);
        g.setLocalWork(256, 1, 1);
        return g;
    }

    private static WorkerGrid elementwiseGrid(int elements) {
        int threads = ((elements + 255) / 256) * 256;
        WorkerGrid1D g = new WorkerGrid1D(threads);
        g.setLocalWork(256, 1, 1);
        return g;
    }

    private static int attnSplits(int rows, int heads) {
        int groups = (rows / FragmentAttentionKernels.ROWS) * heads;
        return Math.max(1, Math.min(MAX_ATTN_SPLITS, (TARGET_ATTN_GROUPS + groups - 1) / groups));
    }

    private static long partialRows(int rows, int heads) {
        long most = 0;
        for (int r = TILE; r <= rows; r += TILE) {
            most = Math.max(most, (long) attnSplits(r, heads) * r);
        }
        return most;
    }

    /**
     * Computes tight, guaranteed upper bounds on {@code max(|w|)} for every Q4_K weight group by
     * scanning only the 16-byte super-block headers ({@code d}, {@code dmin}, and 6-bit scales/mins)
     * in parallel across layers.
     */
    static void computeLayerWeightAmaxes(
            MuseGlimmerTornadoWeights weights,
            float[] amaxQkvGate,
            float[] amaxWo,
            float[] amaxGateUp,
            float[] amaxW2) {
        MuseGlimmerLayerWeights<TornadoTensor> extra = weights.layers();
        int nl = amaxQkvGate.length;
        IntStream.range(0, nl)
                .parallel()
                .forEach(
                        l -> {
                            float qkv =
                                    Math.max(
                                            Math.max(
                                                    q4kAmax(weights.wqLayered[l]),
                                                    q4kAmax(weights.wkLayered[l])),
                                            Math.max(
                                                    q4kAmax(weights.wvLayered[l]),
                                                    q4kAmax(extra.outputGate()[l])));
                            amaxQkvGate[l] = Math.max(qkv, 1e-6f);
                            amaxWo[l] = Math.max(q4kAmax(weights.woLayered[l]), 1e-6f);
                            amaxGateUp[l] =
                                    Math.max(
                                            Math.max(
                                                    q4kAmax(weights.w1Layered[l]),
                                                    q4kAmax(weights.w3Layered[l])),
                                            1e-6f);
                            amaxW2[l] = Math.max(q4kAmax(weights.w2Layered[l]), 1e-6f);
                        });
    }

    /** Tight header-only upper bound on {@code max(|w|)} of a Q4_K tensor. */
    public static float q4kAmax(TornadoTensor tensor) {
        MemorySegment seg = tensor.asByteArray().getSegment();
        long blocks = seg.byteSize() / 144L;
        float maxAbs = 0.0f;
        for (long b = 0; b < blocks; b++) {
            long off = b * 144L;
            float d = Float.float16ToFloat(seg.get(LE_SHORT, off));
            float dmin = Float.float16ToFloat(seg.get(LE_SHORT, off + 2));
            int a = seg.get(LE_INT, off + 4);
            int bv = seg.get(LE_INT, off + 8);
            int c = seg.get(LE_INT, off + 12);
            for (int j = 0; j < 4; j++) {
                int sh = j * 8;
                int sc = (a >>> sh) & 63;
                int mn = (bv >>> sh) & 63;
                float o = dmin * mn;
                float hi = Math.abs(15.0f * d * sc - o);
                maxAbs = Math.max(maxAbs, Math.max(Math.abs(o), hi));
            }
            for (int j = 0; j < 4; j++) {
                int sh = j * 8;
                int lo = (c >>> sh) & 0xFF;
                int sc = (lo & 0xF) | ((((a >>> sh) & 0xFF) >>> 6) << 4);
                int mn = (lo >>> 4) | ((((bv >>> sh) & 0xFF) >>> 6) << 4);
                float o = dmin * mn;
                float hi = Math.abs(15.0f * d * sc - o);
                maxAbs = Math.max(maxAbs, Math.max(Math.abs(o), hi));
            }
        }
        return maxAbs;
    }

    @Override
    public List<ImmutableTaskGraph> getLayerImmutableTaskGraphs() {
        return layerITGs;
    }

    @Override
    public String getLastLayerTaskGraphID() {
        return lastLayerTaskGraphID;
    }
}

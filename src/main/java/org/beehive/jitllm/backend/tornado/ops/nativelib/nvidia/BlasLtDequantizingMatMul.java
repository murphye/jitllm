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

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.beehive.jitllm.backend.tornado.TensorCoreSupport;
import org.beehive.jitllm.backend.tornado.kernels.Fp8QuantKernels;
import org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace;
import org.beehive.jitllm.backend.tornado.ops.Fusion;
import org.beehive.jitllm.backend.tornado.ops.Implementation;
import org.beehive.jitllm.backend.tornado.ops.Instance;
import org.beehive.jitllm.backend.tornado.ops.Operands;
import org.beehive.jitllm.backend.tornado.ops.Step;
import org.beehive.jitllm.backend.tornado.ops.Target;
import org.beehive.jitllm.backend.tornado.ops.TensorCoreSteps;
import org.beehive.jitllm.backend.tornado.plan.WeightBindings;
import org.beehive.jitllm.backend.tornado.plan.prepacking.WeightPrepacking;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.WeightAmaxScanner;
import org.beehive.jitllm.program.op.MatMul;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.cublas.CuBlasLt;

/**
 * Hardware OCP FP8 E4M3FN batched-prefill matmul over quantized weights via {@code cuBLASLt} (CUDA
 * {@code sm_89+}) or {@code hipBLASLt} (AMD HIP RDNA4 {@code gfx12xx}).
 *
 * <p>Plugs directly into {@link org.beehive.jitllm.backend.tornado.ops.Implementations
 * #dequantizingTensorCorePrefill()} so every model family lowered through {@code
 * LlamaFP16LayersBatchPrefillMMA} (Llama, Qwen3, Devstral, Mistral, Muse Glimmer, and future
 * families) automatically shares hardware FP8 prefill when opted in via {@code
 * -Djitllm.prefill.fp8=true}.
 *
 * <p>Each step dynamically row-scales FP16 activations into FP8 E4M3FN, decodes the step's
 * quantized weights directly into a shared FP8 scratch (half the bandwidth and memory of FP16),
 * multiplies via {@code CuBlasLt::ltMatmulFP8} with an overflow-proof {@code alpha} keeping every
 * FP16 output element {@code <= 32,768 < 65,504}, and widens back to the expected FP32 output.
 */
public final class BlasLtDequantizingMatMul implements Implementation {

    private static final int CUBLAS_OP_N = 0;
    private static final int CUBLAS_OP_T = 1;

    /** Quantized weight representations with direct FP8 dequantization kernels. */
    private static final Set<DataType> DECODED =
            Set.of(
                    DataType.Q4_0,
                    DataType.Q4_1,
                    DataType.Q4_K,
                    DataType.Q5_K,
                    DataType.Q6_K,
                    DataType.Q8_0,
                    DataType.IQ4_XS);

    /** Internal cuBLASLt/hipBLASLt workspace allocated per execution plan context (32 MiB). */
    private static final long LT_WORKSPACE_BYTES = 32L << 20;

    @Override
    public String library() {
        return "cuBLASLt-FP8";
    }

    @Override
    public List<Fusion> fusions() {
        return TensorCoreSteps.FUSIONS;
    }

    @Override
    public boolean accepts(Step step, Target target) {
        if (!target.fp8BlasLt()) {
            return false;
        }
        List<MatMul> matMuls = step.matMuls();
        if (matMuls.isEmpty()) {
            return true;
        }
        if (step.outputWidth() % 16 != 0) {
            return false;
        }
        for (MatMul m : matMuls) {
            int blockSize =
                    switch (m.dataType()) {
                        case Q4_0, Q4_1, Q8_0 -> 32;
                        case Q4_K, Q5_K, Q6_K, IQ4_XS -> 256;
                        default -> 1;
                    };
            if (!DECODED.contains(m.dataType())
                    || (m.dataType() == DataType.Q8_0 && TensorCoreSupport.isInt8MmaCapable())
                    || m.batchSize() % 16 != 0
                    || m.columns() % 16 != 0
                    || m.columns() % blockSize != 0
                    || m.rows() % 16 != 0) {
                return false;
            }
        }
        return true;
    }

    @Override
    public BatchPrefillWorkspace needs(List<Step> steps, Target target) {
        Sizes s = Sizes.of(steps);
        long bytes =
                s.widestWeights
                        + (long) s.rows * s.widestIn
                        + (long) s.rows * Float.BYTES
                        + (long) s.rows * s.widestOut * Short.BYTES
                        + LT_WORKSPACE_BYTES;
        return BatchPrefillWorkspace.withoutResidencyChoice(bytes);
    }

    @Override
    public Instance create(
            List<Step> steps, Target target, KernelContext context, WeightPrepacking prepacking) {
        Sizes s = Sizes.of(steps);
        return new Tasks(
                context,
                prepacking,
                new ByteArray(Math.toIntExact(s.widestWeights)),
                new ByteArray(Math.toIntExact((long) s.rows * s.widestIn)),
                new FloatArray(s.rows),
                new HalfFloatArray(Math.toIntExact((long) s.rows * s.widestOut)));
    }

    @Override
    public Instance narrowed(
            Instance primary,
            List<Step> steps,
            Target target,
            KernelContext context,
            WeightPrepacking prepacking) {
        Tasks wider = (Tasks) primary;
        return new Tasks(
                context,
                prepacking,
                wider.weightScratch8,
                wider.actScratch8,
                wider.rowScale,
                wider.gemmOut16);
    }

    private static String decodeTask(MatMul projection) {
        return switch (projection.weight().role()) {
            case ATTENTION_QUERY -> "qDecode";
            case ATTENTION_KEY -> "kDecode";
            case ATTENTION_VALUE -> "vDecode";
            case ATTENTION_OUTPUT -> "woDecode";
            case FFN_GATE -> "gateDecode";
            case FFN_UP -> "upDecode";
            case FFN_DOWN -> "downDecode";
            case OTHER -> projection.weight().name() + "Decode";
            default ->
                    throw new IllegalArgumentException(
                            "no decode task for " + projection.weight().role());
        };
    }

    private static final class Tasks extends TensorCoreSteps {

        private final WeightPrepacking prepacking;
        private final ByteArray weightScratch8;
        private final ByteArray actScratch8;
        private final FloatArray rowScale;
        private final HalfFloatArray gemmOut16;

        private final Map<String, WorkerGrid> auxGrids = new LinkedHashMap<>();

        Tasks(
                KernelContext context,
                WeightPrepacking prepacking,
                ByteArray weightScratch8,
                ByteArray actScratch8,
                FloatArray rowScale,
                HalfFloatArray gemmOut16) {
            super(context);
            this.prepacking = prepacking;
            this.weightScratch8 = weightScratch8;
            this.actScratch8 = actScratch8;
            this.rowScale = rowScale;
            this.gemmOut16 = gemmOut16;
        }

        @Override
        public Object[] buffers() {
            return new Object[] {weightScratch8, actScratch8, rowScale, gemmOut16};
        }

        @Override
        protected MatMul project(
                TaskGraph graph,
                String task,
                Step step,
                Operands operands,
                WeightBindings bindings) {
            List<MatMul> matMuls = step.matMuls();
            TornadoTensor[] w = weights(step, operands);
            MatMul first = matMuls.get(0);
            int rows = first.batchSize();
            int k = first.columns();
            int outWidth = step.outputWidth();
            String graphName = graph.getTaskGraphName();

            // 1. Dynamically row-scale FP16 activation into FP8 E4M3FN.
            String actTask = task + "_actFp8";
            graph.task(
                    actTask,
                    Fp8QuantKernels::quantizeFP16ToFP8Scaled,
                    context,
                    (HalfFloatArray) operands.activation(first.input()),
                    actScratch8,
                    rowScale,
                    rows,
                    k);
            auxGrids.put(
                    graphName + "." + actTask,
                    WorkerGridFactory.genericWorker(
                            rows * Fp8QuantKernels.LOCAL, Fp8QuantKernels.LOCAL));

            // 2. Compute joint weight amax from the host GGUF layout (WeightPrepacker only
            // rearranges the device buffer, leaving host bytes unchanged) and decode each
            // projection directly into FP8 scratch.
            float amaxW = 1e-6f;
            for (TornadoTensor tensor : w) {
                amaxW = Math.max(amaxW, WeightAmaxScanner.amax(tensor, false));
            }
            float invWeightScale = Fp8QuantKernels.FP8_E4M3_MAX / amaxW;
            int offset = 0;
            for (int i = 0; i < w.length; i++) {
                MatMul m = matMuls.get(i);
                int n = m.rows() * m.columns();
                decodeFp8(graph, decodeTask(m), w[i], offset, n, invWeightScale);
                offset += n;
            }

            // 3. Hardware FP8 E4M3FN -> FP16 GEMM (TN layout) with overflow-proof alpha.
            float alpha = WeightAmaxScanner.safeGemmAlpha(amaxW, k, true);
            graph.libraryTask(
                    task,
                    CuBlasLt::ltMatmulFP8,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    outWidth,
                    rows,
                    k,
                    alpha,
                    weightScratch8,
                    k,
                    actScratch8,
                    k,
                    0.0f,
                    gemmOut16,
                    outWidth);

            // 4. Widen overflow-bounded FP16 result to FP32 with combined row and weight scales.
            float kBound = Math.max(1.0f, k / WeightAmaxScanner.FP16_SAFE_DOT_BOUND);
            float matrixScale = amaxW * Fp8QuantKernels.FP8_E4M3_MAX * kBound;
            String widenTask = task + "_widen";
            graph.task(
                    widenTask,
                    Fp8QuantKernels::widenScaledFP16ToFP32,
                    context,
                    gemmOut16,
                    rowScale,
                    (FloatArray) operands.activation(first.output()),
                    rows,
                    outWidth,
                    matrixScale);
            auxGrids.put(graphName + "." + widenTask, elementwiseAny(rows * outWidth));
            return first;
        }

        private void decodeFp8(
                TaskGraph graph,
                String task,
                TornadoTensor w,
                int at,
                int n,
                float invWeightScale) {
            boolean prepackedQ4 = prepacking.prepackedQ4(w);
            if (!prepackedQ4 && prepacking.prepacked(w)) {
                throw WeightPrepacking.noPrepackedKernel(
                        "cuBLASLt-FP8 decode of '" + task + "' (" + w.dataType() + ")");
            }
            int lanes =
                    !prepackedQ4
                            ? switch (w.dataType()) {
                                case Q4_K -> n / 8;
                                case Q8_0 -> n / 4;
                                case IQ4_XS -> n / 2;
                                default -> n;
                            }
                            : n;
            auxGrids.put(graph.getTaskGraphName() + "." + task, elementwiseAny(lanes));
            if (prepackedQ4) {
                graph.task(
                        task,
                        Fp8QuantKernels::dequantizeQ4_0PackedToFP8,
                        context,
                        w.asByteArray(),
                        weightScratch8,
                        at,
                        n,
                        Math.toIntExact(w.shape().dimension(0)),
                        invWeightScale);
                return;
            }
            switch (w.dataType()) {
                case Q4_0 ->
                        graph.task(
                                task,
                                Fp8QuantKernels::dequantizeQ4_0ToFP8,
                                context,
                                w.asByteArray(),
                                weightScratch8,
                                at,
                                n,
                                invWeightScale);
                case Q4_1 ->
                        graph.task(
                                task,
                                Fp8QuantKernels::dequantizeQ4_1ToFP8,
                                context,
                                w.asByteArray(),
                                weightScratch8,
                                at,
                                n,
                                invWeightScale);
                case Q4_K ->
                        graph.task(
                                task,
                                Fp8QuantKernels::dequantizeQ4_KToFP8Packed,
                                context,
                                w.asByteArray(),
                                weightScratch8,
                                at,
                                n,
                                invWeightScale);
                case Q5_K ->
                        graph.task(
                                task,
                                Fp8QuantKernels::dequantizeQ5_KToFP8,
                                context,
                                w.asByteArray(),
                                weightScratch8,
                                at,
                                n,
                                invWeightScale);
                case Q6_K ->
                        graph.task(
                                task,
                                Fp8QuantKernels::dequantizeQ6_KToFP8,
                                context,
                                w.asByteArray(),
                                weightScratch8,
                                at,
                                n,
                                invWeightScale);
                case Q8_0 ->
                        graph.task(
                                task,
                                Fp8QuantKernels::dequantizeQ8_0ToFP8Packed,
                                context,
                                w.asByteArray(),
                                weightScratch8,
                                at,
                                n,
                                invWeightScale);
                case IQ4_XS ->
                        graph.task(
                                task,
                                Fp8QuantKernels::dequantizeIQ4_XSToFP8,
                                context,
                                w.asByteArray(),
                                weightScratch8,
                                at,
                                n,
                                invWeightScale);
                default ->
                        throw new UnsupportedOperationException(
                                "no FP8 decoder for "
                                        + w.dataType()
                                        + " ("
                                        + task
                                        + "); expected Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0 or"
                                        + " IQ4_XS");
            }
        }

        @Override
        protected void addProjectionGrids(GridScheduler scheduler) {
            auxGrids.forEach(scheduler::addWorkerGrid);
        }

        private static WorkerGrid elementwiseAny(int n) {
            return WorkerGridFactory.genericWorker(((n + 255) / 256) * 256, 256);
        }
    }

    private record Sizes(int rows, int widestIn, int widestOut, long widestWeights) {

        static Sizes of(List<Step> steps) {
            int rows = 0;
            int widestIn = 0;
            int widestOut = 0;
            long widestWeights = 0;
            for (Step step : steps) {
                List<MatMul> matMuls = step.matMuls();
                if (matMuls.isEmpty()) {
                    continue;
                }
                MatMul first = matMuls.get(0);
                rows = first.batchSize();
                widestIn = Math.max(widestIn, first.columns());
                widestOut = Math.max(widestOut, step.outputWidth());
                widestWeights = Math.max(widestWeights, step.weights());
            }
            return new Sizes(rows, widestIn, widestOut, widestWeights);
        }
    }
}

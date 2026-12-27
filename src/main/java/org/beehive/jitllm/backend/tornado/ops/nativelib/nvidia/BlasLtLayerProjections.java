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

import org.beehive.jitllm.backend.tornado.ops.LayerProjections;
import org.beehive.jitllm.backend.tornado.ops.Step;
import org.beehive.jitllm.backend.tornado.ops.Target;

/**
 * {@link LayerProjections} on {@code cuBLASLt} (CUDA) or {@code hipBLASLt} (AMD HIP): hardware FP16
 * or opt-in OCP FP8 E4M3FN batched-prefill projections for layer classes that implement {@link
 * LayerProjections.Tasks#blasLtForm}.
 */
public final class BlasLtLayerProjections extends LayerProjections {

    /** Library name reported in {@code WorkPlan} for OCP FP8 E4M3FN BLASLt projections. */
    public static final String LIBRARY_FP8 = "cuBLASLt-FP8";

    /** Library name reported in {@code WorkPlan} for FP16 BLASLt projections. */
    public static final String LIBRARY_FP16 = "cuBLASLt-FP16";

    private final boolean fp8;

    public BlasLtLayerProjections(Tasks tasks, boolean fp8) {
        super(tasks);
        this.fp8 = fp8;
    }

    @Override
    public String library() {
        return fp8 ? LIBRARY_FP8 : LIBRARY_FP16;
    }

    @Override
    public boolean accepts(Step step, Target target) {
        boolean available = fp8 ? target.fp8BlasLt() : target.blasLt();
        return available && tasks.blasLtForm(step, fp8);
    }

    @Override
    protected boolean cublas() {
        return false;
    }

    @Override
    protected Mode mode() {
        return fp8 ? Mode.BLAS_LT_FP8 : Mode.BLAS_LT_FP16;
    }
}

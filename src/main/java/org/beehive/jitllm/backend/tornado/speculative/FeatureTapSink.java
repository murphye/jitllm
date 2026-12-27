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
package org.beehive.jitllm.backend.tornado.speculative;

import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Hidden-state feature tap attached to batched prefill layers for speculative drafters (e.g.,
 * DFlash2, EAGLE) that condition on intermediate target transformer activations.
 *
 * <p>Prefill layer builders query {@link #tapsLayer(int)} and delegate device-buffer binding, task
 * emission, and grid registration through this interface without importing any drafter-specific
 * workspace or kernel class.
 */
public interface FeatureTapSink {

    /** Whether this sink captures the input hidden state of transformer {@code layer}. */
    boolean tapsLayer(int layer);

    /**
     * Returns the immediately preceding tapped layer index before {@code layer}, or {@code -1} when
     * {@code layer} is the first tapped layer.
     */
    int previousTappedLayer(int layer);

    /**
     * Binds the feature buffer (via {@code transferToDevice} on the first tapped layer or {@code
     * consumeFromDevice} from {@code previousTapGraphId} on later layers), emits the copy task on
     * {@code xBatch}, and persists the feature buffer on device.
     */
    void emitPrefillTap(
            TaskGraph graph,
            int layer,
            String previousTapGraphId,
            KernelContext context,
            FloatArray xBatch,
            IntArray batchInfo,
            int dim);

    /** Registers the worker grid(s) for the tap task(s) emitted in {@code graphName}. */
    void registerPrefillTapGrid(
            GridScheduler scheduler, String graphName, int layer, int batchSize, int dim);
}

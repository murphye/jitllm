/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Portions of this file are derived from Llama3.java
 * (https://github.com/mukel/llama3.java),
 * Copyright (c) 2024 Alfonso² Peterssen and Copyright (c) 2024 Andrej Karpathy.
 * Used under the MIT License; see the LICENSE file.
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
package org.beehive.jitllm.inference.sampler;

import java.util.Comparator;
import java.util.random.RandomGenerator;
import org.beehive.jitllm.inference.Logits;

/**
 * Top-p sampling (nucleus sampling) implementation supporting both FloatTensor and FloatArray.
 * Samples from the smallest set of tokens that exceed probability topp.
 */
public final class ToppSampler implements Sampler {

    final int[] indices;
    final float topp;
    final RandomGenerator rng;

    public ToppSampler(int maxNumberOfElements, float topp, RandomGenerator rng) {
        this.indices = new int[maxNumberOfElements];
        this.topp = topp;
        this.rng = rng;
    }

    static void swap(int[] array, int from, int to) {
        int tmp = array[from];
        array[from] = array[to];
        array[to] = tmp;
    }

    static void siftDown(int[] array, int from, int n, Comparator<Integer> comparator) {
        int prev = from, next;
        while ((next = 2 * prev + 1) < n) {
            int r = 2 * prev + 2;
            if (r < n && comparator.compare(array[r], array[next]) < 0) {
                next = r;
            }
            if (comparator.compare(array[next], array[prev]) < 0) {
                swap(array, prev, next);
                prev = next;
            } else {
                break;
            }
        }
    }

    /**
     * Retained nucleus slice inside the scratch {@code indices} array: the surviving token IDs occupy
     * {@code indices[lastIndex .. head - 1]} in descending heap-extraction order.
     */
    public record Nucleus(int head, int lastIndex, float cumulativeProb) {}

    /**
     * Selects the top-p nucleus from {@code logits} into {@code indices}, matching the exact cutoff
     * filter and max-heap extraction used by {@link #sampleToken(Logits)}.
     */
    public static Nucleus selectNucleus(Logits logits, float topp, int[] indices) {
        Comparator<Integer> comparator = (a, b) -> Float.compare(logits.get(b), logits.get(a));

        int n = logits.size();
        int head = 0;
        int tail = n - 1;
        // values smaller than (1 - topp) / (n - 1) cannot be part of the result
        // so for efficiency we crop these out as candidates before sorting
        float cutoff = (1.0f - topp) / Math.max(1, n - 1);
        for (int i = 0; i < n; i++) {
            if (logits.get(i) >= cutoff) {
                indices[head++] = i;
            } else {
                indices[tail--] = i;
            }
        }
        if (head == 0) {
            return new Nucleus(0, 0, 0.0f);
        }

        // build heap O(n0)
        for (int i = head / 2 - 1; i >= 0; --i) {
            siftDown(indices, i, head, comparator);
        }

        // truncate the list where cumulative probability of the largest k elements exceeds topp
        // O(k lg n0)
        float cumulativeProb = 0.0f;
        int lastIndex = 0;
        for (int i = head - 1; i >= 0; i--) {
            swap(indices, 0, i);

            cumulativeProb += logits.get(indices[i]);
            if (cumulativeProb > topp) {
                lastIndex = i;
                break; // we've exceeded topp by including lastIndex
            }
            siftDown(indices, 0, i - 1, comparator);
        }
        return new Nucleus(head, lastIndex, cumulativeProb);
    }

    /**
     * Truncates and renormalizes a probability distribution {@code probs} in-place using the exact
     * same nucleus selection (including boundary tie-breaking) as {@link #sampleToken(Logits)}.
     */
    public static void truncateInPlace(float[] probs, float topp) {
        int n = probs.length;
        if (n <= 1) {
            return;
        }
        int[] indices = new int[n];
        Logits view =
                new Logits() {
                    @Override
                    public int size() {
                        return n;
                    }

                    @Override
                    public float get(int index) {
                        return probs[index];
                    }

                    @Override
                    public void divideInPlace(int from, int to, float value) {}

                    @Override
                    public void softmaxInPlace(int from, int to) {}
                };
        Nucleus nucleus = selectNucleus(view, topp, indices);
        if (nucleus.head() == 0 || nucleus.cumulativeProb() <= 0.0f) {
            return;
        }
        int kept = nucleus.head() - nucleus.lastIndex();
        float[] keptVals = new float[kept];
        float inv = 1.0f / nucleus.cumulativeProb();
        for (int k = 0; k < kept; k++) {
            keptVals[k] = probs[indices[nucleus.lastIndex() + k]] * inv;
        }
        java.util.Arrays.fill(probs, 0.0f);
        for (int k = 0; k < kept; k++) {
            probs[indices[nucleus.lastIndex() + k]] = keptVals[k];
        }
    }

    /** Top-p sampling. */
    @Override
    public int sampleToken(Logits logits) {
        Nucleus nucleus = selectNucleus(logits, topp, indices);

        // sample from the truncated list
        float r = rng.nextFloat(1f) * nucleus.cumulativeProb();
        float cdf = 0.0f;
        for (int i = nucleus.head() - 1; i >= nucleus.lastIndex(); i--) {
            cdf += logits.get(indices[i]);
            if (r < cdf) {
                return indices[i];
            }
        }

        return indices[nucleus.lastIndex()]; // in case of rounding errors
    }
}

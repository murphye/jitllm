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
package org.beehive.jitllm.runtime.memory;

import java.util.Objects;
import org.beehive.jitllm.api.Experimental;
import org.beehive.jitllm.runtime.tensor.DataType;

/**
 * How a model's key/value storage is provisioned, which a memory plan must know to size it.
 *
 * <p>Two shapes, and they cost differently:
 *
 * <ul>
 *   <li><b>pooled</b> — one device pool shared by every session, reserved when the model loads for
 *       {@code sessions} sequences of the full context, plus one scratch block that inactive slots
 *       write into;
 *   <li><b>private</b> — each session allocates its own cache when it is opened. The plan charges
 *       one session's; each further open session adds its own.
 * </ul>
 *
 * <p>Both are block-rounded: storage is laid out in blocks of {@code blockSizeTokens}, so a context
 * that is not a multiple of the block size occupies the next whole block.
 *
 * @param sessions how many sessions may be open at once, at least 1
 * @param pooled whether the sessions share one pool reserved at load
 * @param blockSizeTokens tokens per storage block, at least 1
 * @param representation entry storage representation ({@link DataType#F32}, {@link DataType#F16},
 *     or {@link DataType#Q8_0})
 */
@Experimental
public record KeyValueReservation(
        int sessions, boolean pooled, int blockSizeTokens, DataType representation) {

    /** The block size every key/value store in the tree is laid out with. */
    public static final int BLOCK_SIZE_TOKENS = 16;

    /** Q8_0 block width in elements (32 values with a 2-byte FP16 scale = 34 bytes). */
    public static final int Q8_0_BLOCK_ELEMENTS = 32;

    /** Q8_0 block size in bytes. */
    public static final int Q8_0_BLOCK_BYTES = 34;

    public KeyValueReservation {
        Objects.requireNonNull(representation, "representation");
        if (sessions < 1 || blockSizeTokens < 1) {
            throw new IllegalArgumentException(
                    "a key/value reservation needs at least one session and a positive block size");
        }
        if (representation != DataType.F32
                && representation != DataType.F16
                && representation != DataType.Q8_0) {
            throw new IllegalArgumentException(
                    "key/value reservation representation must be F32, F16, or Q8_0: "
                            + representation);
        }
    }

    /** Compatibility constructor selecting FP16 or FP32 storage. */
    public KeyValueReservation(int sessions, boolean pooled, int blockSizeTokens, boolean fp16) {
        this(sessions, pooled, blockSizeTokens, fp16 ? DataType.F16 : DataType.F32);
    }

    /** One session with its own cache — the shape of a plan made without knowing the pool. */
    public static KeyValueReservation singlePrivate(boolean fp16) {
        return new KeyValueReservation(1, false, BLOCK_SIZE_TOKENS, fp16);
    }

    /** One session with its own cache in the given representation. */
    public static KeyValueReservation singlePrivate(DataType representation) {
        return new KeyValueReservation(1, false, BLOCK_SIZE_TOKENS, representation);
    }

    /** Whether entries are stored in half precision. */
    public boolean fp16() {
        return representation == DataType.F16;
    }

    /** Whether entries are stored in Q8_0 block quantization. */
    public boolean q8_0() {
        return representation == DataType.Q8_0;
    }

    /** Bytes one stored key or value element occupies for uncompressed F16/F32 storage. */
    public int bytesPerElement() {
        return switch (representation) {
            case F16 -> 2;
            case Q8_0 -> 1;
            default -> 4;
        };
    }

    /**
     * Exact bytes occupied by BOTH the key and value stores for {@code elementsPerArray} elements
     * per array (accounting for Q8_0's 34 bytes per 32-element block).
     */
    public long keyAndValueBytes(long elementsPerArray) {
        if (representation == DataType.Q8_0) {
            long blocks = (elementsPerArray + Q8_0_BLOCK_ELEMENTS - 1) / Q8_0_BLOCK_ELEMENTS;
            return blocks * Q8_0_BLOCK_BYTES * 2L;
        }
        return elementsPerArray * 2L * bytesPerElement();
    }

    /** Human-readable precision label for memory-plan descriptions. */
    public String precisionLabel() {
        return switch (representation) {
            case F16 -> "FP16";
            case Q8_0 -> "Q8_0";
            default -> "FP32";
        };
    }

    /**
     * Elements in <b>one</b> of the key and value arrays this reservation allocates up front.
     *
     * @param contextLength tokens one sequence may reach
     * @param keyValueLayers layers that hold key/value entries
     * @param kvDim key/value values per token per layer
     */
    public long elementsPerArray(int contextLength, int keyValueLayers, int kvDim) {
        long blocksPerSequence = (contextLength + (long) blockSizeTokens - 1) / blockSizeTokens;
        long blocks = pooled ? sessions * blocksPerSequence + 1 : blocksPerSequence;
        return blocks * blockSizeTokens * keyValueLayers * kvDim;
    }
}

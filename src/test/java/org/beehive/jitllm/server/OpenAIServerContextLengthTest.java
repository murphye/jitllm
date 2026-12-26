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
package org.beehive.jitllm.server;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.util.List;
import java.util.Map;
import org.junit.Test;

/**
 * The context length the server advertises, and the rule that picks it — without a model in sight.
 * What a client reads off {@code /v1/models} is the only thing it can size a prompt against, so
 * both halves are worth pinning: the resolution rule, and the JSON shape.
 */
public class OpenAIServerContextLengthTest {

    // ---- resolveContextLength -------------------------------------------------------------

    @Test
    public void noRequestMeansTheModelsOwnContext() {
        assertEquals(131072, OpenAIServer.resolveContextLength(0, 131072));
    }

    @Test
    public void aNegativeRequestIsTreatedAsNoRequest() {
        assertEquals(8192, OpenAIServer.resolveContextLength(-1, 8192));
    }

    @Test
    public void aSmallerRequestIsHonoured() {
        assertEquals(4096, OpenAIServer.resolveContextLength(4096, 131072));
    }

    /** The loaders clamp rather than fail, so the advertised value has to clamp the same way. */
    @Test
    public void aRequestBeyondTheModelIsClampedToTheModel() {
        assertEquals(8192, OpenAIServer.resolveContextLength(1_000_000, 8192));
    }

    @Test
    public void aRequestEqualToTheModelIsUnchanged() {
        assertEquals(8192, OpenAIServer.resolveContextLength(8192, 8192));
    }

    // ---- modelsPayload --------------------------------------------------------------------

    @SuppressWarnings("unchecked")
    private static Map<String, Object> onlyEntry(Map<String, Object> payload) {
        List<Object> data = (List<Object>) payload.get("data");
        assertEquals("the server serves exactly one model", 1, data.size());
        return (Map<String, Object>) data.get(0);
    }

    @Test
    public void thePayloadIsAnOpenAiModelList() {
        Map<String, Object> payload =
                OpenAIServer.modelsPayload("Llama-3.2-1B-Instruct-Q8_0", 8192);

        assertEquals("list", payload.get("object"));
        Map<String, Object> entry = onlyEntry(payload);
        assertEquals("Llama-3.2-1B-Instruct-Q8_0", entry.get("id"));
        assertEquals("model", entry.get("object"));
        assertEquals(0, entry.get("created"));
        assertEquals("jitllm", entry.get("owned_by"));
    }

    @Test
    public void aKnownContextLengthIsAdvertised() {
        Map<String, Object> entry =
                onlyEntry(OpenAIServer.modelsPayload("Llama-3.2-1B-Instruct-Q8_0", 131072));

        assertEquals(131072, entry.get("context_length"));
    }

    /**
     * Zero is not a context length any client should believe, so it is left out entirely: a reader
     * that finds no field falls back to its own default, one that finds 0 does not.
     */
    @Test
    public void anUnknownContextLengthIsOmittedRatherThanPublishedAsZero() {
        Map<String, Object> entry =
                onlyEntry(
                        OpenAIServer.modelsPayload(
                                "Llama-3.2-1B-Instruct-Q8_0", OpenAIServer.UNKNOWN_CONTEXT_LENGTH));

        assertFalse(
                "context_length must be absent when unknown", entry.containsKey("context_length"));
        assertTrue("the rest of the entry still stands", entry.containsKey("id"));
    }

    @Test
    public void theEntryKeepsTheOpenAiFieldOrder() {
        Map<String, Object> entry =
                onlyEntry(OpenAIServer.modelsPayload("Llama-3.2-1B-Instruct-Q8_0", 8192));

        assertEquals(
                List.of("id", "object", "created", "owned_by", "context_length"),
                List.copyOf(entry.keySet()));
    }

    @Test
    public void theEnginePathAsksTheLoaderForTheModelsOwnWindowWhenNoneIsGiven() {
        assertEquals(-1, OpenAIServer.loaderContextLength(0));
        assertEquals(8192, OpenAIServer.loaderContextLength(8192));
    }

    @Test
    public void privateServerAddressingDelegatesToConfigurationOverride() {
        org.beehive.jitllm.model.Configuration splitCache =
                new org.beehive.jitllm.model.Configuration() {
                    @Override
                    public int dim() {
                        return 4096;
                    }

                    @Override
                    public int hiddenDim() {
                        return 11008;
                    }

                    @Override
                    public int numberOfLayers() {
                        return 32;
                    }

                    @Override
                    public int numberOfHeads() {
                        return 32;
                    }

                    @Override
                    public int numberOfKeyValueHeads() {
                        return 8;
                    }

                    @Override
                    public int numberOfHeadsKey() {
                        return 8;
                    }

                    @Override
                    public int vocabularySize() {
                        return 32000;
                    }

                    @Override
                    public int contextLength() {
                        return 1_048_576;
                    }

                    @Override
                    public int contextLengthModel() {
                        return 1_048_576;
                    }

                    @Override
                    public float rmsNormEps() {
                        return 1e-5f;
                    }

                    @Override
                    public float ropeTheta() {
                        return 500000f;
                    }

                    @Override
                    public int headSize() {
                        return 128;
                    }

                    @Override
                    public int kvDim() {
                        return 1024;
                    }

                    @Override
                    public int kvMul() {
                        return 4;
                    }

                    @Override
                    public String quantization() {
                        return "Q4_K";
                    }

                    @Override
                    public int largestAddressablePrivateContext(
                            int blockSize, int prefillBatchSize) {
                        return prefillBatchSize > 1 ? 524_288 : 1_048_576;
                    }
                };
        ServerOptions singleSession = ServerOptions.parse(new String[] {"--model", "split.gguf"});
        assertEquals(
                1_048_576, OpenAIServer.addressableContextLength(splitCache, singleSession, 1));
        assertEquals(
                524_288, OpenAIServer.addressableContextLength(splitCache, singleSession, 512));
    }

    @Test
    public void privateServerAddressingHonorsMuseGlimmerSplitCacheUpToOneMillion() {
        var museGlimmer1M =
                new org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration(
                        "Q8_0", 6656, 19968, 52, 32, 2, 128, 262144, 1_048_576, 1_048_576, 1e-5f,
                        500000f, 2048, 4, 0.25f, 20f);
        ServerOptions singleSession =
                ServerOptions.parse(new String[] {"--model", "muse-glimmer.gguf"});
        assertTrue(
                "non-continuous server must accept 1M context for split-KV muse-glimmer",
                OpenAIServer.addressableContextLength(museGlimmer1M, singleSession) >= 1_048_576);
    }
}

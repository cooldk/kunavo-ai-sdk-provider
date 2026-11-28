import { APICallError, NoSuchModelError } from "@ai-sdk/provider";
import { createProviderRegistry, generateText, Output, streamText, tool } from "ai";
import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";
import { z } from "zod/v4";
import { createKunavo, kunavo as defaultProvider, KUNAVO_BASE_URL, VERSION } from "../src/index.js";
import { KEYS, startStandIn, type StandIn } from "./stand-in.js";

let api: StandIn;

beforeAll(async () => {
  api = await startStandIn();
});
afterAll(async () => {
  await api.close();
});
afterEach(() => {
  api.reset();
});

const provider = (key: string = KEYS.rich, extra: Parameters<typeof createKunavo>[0] = {}) =>
  createKunavo({ apiKey: key, baseURL: api.url, ...extra });

const chatModel = () => api.models.find((m) => m.kunavo.endpoint === "chat")!.id;
const chatPosts = () => api.requests.filter((r) => r.path === "/v1/chat/completions");
const failure = async (p: PromiseLike<unknown>): Promise<unknown> =>
  Promise.resolve(p).then(
    () => {
      throw new Error("expected a rejection");
    },
    (err) => err
  );

describe("the provider", () => {
  it("is a v4 provider whose models say which provider they are", () => {
    const kunavo = provider();
    expect(kunavo.specificationVersion).toBe("v4");
    const model = kunavo("any-id");
    expect(model.specificationVersion).toBe("v4");
    expect(model.provider).toBe("kunavo.chat");
    expect(model.modelId).toBe("any-id");
    expect(kunavo.languageModel("x").provider).toBe("kunavo.chat");
    expect(kunavo.chat("x").modelId).toBe("x");
    expect(kunavo.image("x").provider).toBe("kunavo.image");
    expect(kunavo.imageModel("x").specificationVersion).toBe("v4");
    expect(kunavo.video("x").provider).toBe("kunavo.video");
    expect(kunavo.videoModel("x").specificationVersion).toBe("v4");
  });

  it("points at the production API unless told otherwise", () => {
    expect(KUNAVO_BASE_URL).toBe("https://api.kunavo.com/v1");
  });

  it("can be imported and built without a key; the key is asked for when a request is made", async () => {
    const before = process.env.KUNAVO_API_KEY;
    delete process.env.KUNAVO_API_KEY;
    try {
      const kunavo = createKunavo({ baseURL: api.url });
      expect(defaultProvider.specificationVersion).toBe("v4");
      const err = (await failure(generateText({ model: kunavo(chatModel()), prompt: "hi" }))) as Error;
      expect(err.message).toContain("KUNAVO_API_KEY");
      expect(api.requests).toHaveLength(0);
    } finally {
      if (before !== undefined) process.env.KUNAVO_API_KEY = before;
    }
  });

  it("reads the key from KUNAVO_API_KEY", async () => {
    const before = process.env.KUNAVO_API_KEY;
    process.env.KUNAVO_API_KEY = KEYS.rich;
    try {
      const kunavo = createKunavo({ baseURL: api.url });
      await generateText({ model: kunavo(chatModel()), prompt: "hi" });
      expect(chatPosts()[0]!.headers.authorization).toBe(`Bearer ${KEYS.rich}`);
    } finally {
      if (before === undefined) delete process.env.KUNAVO_API_KEY;
      else process.env.KUNAVO_API_KEY = before;
    }
  });

  it("refuses a key that was pasted wrong, without repeating it", async () => {
    for (const bad of ["sk-kn-SECRET\nSECRET000000", "sk-kn-SECRET SECRET", "sk-kn-“SECRET”"]) {
      const kunavo = createKunavo({ apiKey: bad, baseURL: api.url });
      for (const call of [
        () => generateText({ model: kunavo(chatModel()), prompt: "hi", maxRetries: 0 }),
        () => kunavo.listModels(),
      ]) {
        const err = (await failure(call())) as Error;
        const said = [err.message, String(err.stack), JSON.stringify(err, Object.getOwnPropertyNames(err))].join(" ");
        expect(said).toContain("has a character no key has");
        expect(said).not.toContain("SECRET");
      }
    }
    // A key with a blank after it, as a copied line often has, is the key.
    const trimmed = createKunavo({ apiKey: `${KEYS.rich}\n`, baseURL: api.url });
    expect((await trimmed.listModels()).length).toBe(api.models.length);
    expect(api.requests.every((r) => r.headers.authorization === `Bearer ${KEYS.rich}`)).toBe(true);
  });

  it("has no embedding model to offer", () => {
    const kunavo = provider();
    expect(() => kunavo.embeddingModel("text-embedding-3-small")).toThrow(NoSuchModelError);
    expect(() => kunavo.embeddingModel("x")).toThrow(/serves no embedding model/);
  });

  it("lists the models the key can call, as the API lists them", async () => {
    const models = await provider().listModels();
    expect(models.map((m) => m.id)).toEqual(api.models.map((m) => m.id));
    const first = models[0]!;
    expect(first.kunavo?.endpoint).toBe("chat");
    expect(first.kunavo?.billing).toBeTruthy();
    const sent = api.requests.at(-1)!;
    expect(sent.path).toBe("/v1/models");
    expect(sent.headers["user-agent"]).toContain(`kunavo-ai-sdk-provider/${VERSION}`);
  });

  it("works inside a provider registry", async () => {
    const registry = createProviderRegistry({ kunavo: provider() });
    const { text } = await generateText({ model: registry.languageModel(`kunavo:${chatModel()}`), prompt: "hi" });
    expect(text).toBe("echo: hi");
  });
});

describe("generateText", () => {
  it("calls chat completions with the key, and returns the text and the token counts", async () => {
    const kunavo = provider(KEYS.rich, { headers: { "x-app": "tests" } });
    const result = await generateText({
      model: kunavo(chatModel()),
      system: "Be brief",
      prompt: "Say hi",
    });
    expect(result.text).toBe("echo: Say hi (system: Be brief)");
    expect(result.finishReason).toBe("stop");
    expect(result.usage.inputTokens).toBeGreaterThan(0);
    expect(result.usage.outputTokens).toBeGreaterThan(0);

    const sent = chatPosts()[0]!;
    expect(sent.headers.authorization).toBe(`Bearer ${KEYS.rich}`);
    expect(sent.headers["x-app"]).toBe("tests");
    expect(sent.headers["user-agent"]).toContain(`kunavo-ai-sdk-provider/${VERSION}`);
    const body = sent.body as Record<string, any>;
    expect(body.model).toBe(chatModel());
    expect(body.messages).toEqual([
      { role: "system", content: "Be brief" },
      { role: "user", content: "Say hi" },
    ]);
    expect(body.stream).toBeUndefined();
  });

  it("sends an image in a message inline, as an OpenAI image part", async () => {
    const kunavo = provider();
    const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4]);
    await generateText({
      model: kunavo(chatModel()),
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: "What is this?" },
            { type: "file", mediaType: "image/png", data: png },
          ],
        },
      ],
    });
    const body = chatPosts()[0]!.body as { messages: Array<{ content: Array<Record<string, any>> }> };
    const parts = body.messages[0]!.content;
    expect(parts[0]).toEqual({ type: "text", text: "What is this?" });
    expect(parts[1]).toMatchObject({
      type: "image_url",
      image_url: { url: `data:image/png;base64,${Buffer.from(png).toString("base64")}` },
    });
  });

  it("declares no kind of URL it would pass on unfetched", async () => {
    // So the AI SDK downloads an image given as a URL and sends it inline:
    // a URL only the caller can reach still works.
    const urls = await provider()(chatModel()).supportedUrls;
    expect(urls).toEqual({});
  });

  it("sends a reasoning effort as reasoning_effort, by either of the two ways to ask for one", async () => {
    const kunavo = provider();
    await generateText({ model: kunavo(chatModel()), prompt: "hi", reasoning: "low" });
    expect(chatPosts().at(-1)!.body).toMatchObject({ reasoning_effort: "low" });
    await generateText({
      model: kunavo(chatModel()),
      prompt: "hi",
      providerOptions: { kunavo: { reasoningEffort: "high" } },
    });
    expect(chatPosts().at(-1)!.body).toMatchObject({ reasoning_effort: "high" });
    // And nothing of the kind when none was asked for.
    await generateText({ model: kunavo(chatModel()), prompt: "hi" });
    expect(chatPosts().at(-1)!.body).not.toHaveProperty("reasoning_effort");
  });

  it("returns a tool call the model makes", async () => {
    const kunavo = provider();
    const result = await generateText({
      model: kunavo(chatModel()),
      prompt: "What is the weather? [tool]",
      tools: {
        weather: tool({
          description: "Weather in a city",
          inputSchema: z.object({ city: z.string() }),
        }),
      },
    });
    expect(result.finishReason).toBe("tool-calls");
    expect(result.toolCalls).toHaveLength(1);
    expect(result.toolCalls[0]).toMatchObject({ toolName: "weather", input: { city: "Kyiv" } });
    const body = chatPosts()[0]!.body as { tools: Array<{ type: string; function: { name: string } }> };
    expect(body.tools[0]).toMatchObject({ type: "function", function: { name: "weather" } });
  });

  it("asks for an object as a json_schema response format, and parses it", async () => {
    const kunavo = provider();
    api.force("POST /chat/completions", {
      status: 200,
      body: {
        id: "chatcmpl-1",
        object: "chat.completion",
        created: 1,
        model: chatModel(),
        choices: [{ index: 0, message: { role: "assistant", content: '{"city":"Kyiv","celsius":7}' }, finish_reason: "stop" }],
        usage: { prompt_tokens: 10, completion_tokens: 8, total_tokens: 18 },
      },
    });
    const result = await generateText({
      model: kunavo(chatModel()),
      prompt: "Weather in Kyiv as JSON",
      output: Output.object({ schema: z.object({ city: z.string(), celsius: z.number() }) }),
    });
    expect(result.output).toEqual({ city: "Kyiv", celsius: 7 });
    const body = chatPosts()[0]!.body as { response_format: Record<string, any> };
    expect(body.response_format.type).toBe("json_schema");
    expect(body.response_format.json_schema.schema.properties).toHaveProperty("celsius");
  });

  it("asks for json_object instead when structured outputs are switched off", async () => {
    const kunavo = provider(KEYS.rich, { structuredOutputs: false });
    api.force("POST /chat/completions", {
      status: 200,
      body: {
        id: "chatcmpl-2",
        object: "chat.completion",
        created: 1,
        model: chatModel(),
        choices: [{ index: 0, message: { role: "assistant", content: '{"ok":true}' }, finish_reason: "stop" }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      },
    });
    await generateText({
      model: kunavo(chatModel()),
      prompt: "JSON please",
      output: Output.object({ schema: z.object({ ok: z.boolean() }) }),
    });
    expect((chatPosts()[0]!.body as { response_format: { type: string } }).response_format.type).toBe("json_object");
  });
});

describe("streamText", () => {
  it("streams the text and ends with the token counts", async () => {
    const kunavo = provider();
    const result = streamText({ model: kunavo(chatModel()), prompt: "Count to three, slowly, in words" });
    const pieces: string[] = [];
    for await (const delta of result.textStream) pieces.push(delta);
    expect(pieces.length).toBeGreaterThan(1);
    expect(pieces.join("")).toBe("echo: Count to three, slowly, in words");
    expect(await result.finishReason).toBe("stop");
    const usage = await result.usage;
    expect(usage.inputTokens).toBeGreaterThan(0);
    expect(usage.outputTokens).toBeGreaterThan(0);
    const body = chatPosts()[0]!.body as Record<string, any>;
    expect(body.stream).toBe(true);
    expect(body.stream_options).toEqual({ include_usage: true });
  });

  it("streams a tool call", async () => {
    const kunavo = provider();
    const result = streamText({
      model: kunavo(chatModel()),
      prompt: "Weather? [tool]",
      tools: { weather: tool({ description: "Weather", inputSchema: z.object({ city: z.string() }) }) },
    });
    const calls = await result.toolCalls;
    expect(calls[0]).toMatchObject({ toolName: "weather", input: { city: "Kyiv" } });
    expect(await result.finishReason).toBe("tool-calls");
  });
});

describe("errors", () => {
  it("a refused key is an APICallError with the API's status and words, and is not retried", async () => {
    const kunavo = provider("sk-kn-revoked-000000000000");
    const err = (await failure(generateText({ model: kunavo(chatModel()), prompt: "hi" }))) as APICallError;
    expect(APICallError.isInstance(err)).toBe(true);
    expect(err.statusCode).toBe(401);
    expect(err.message).toBe("Missing or invalid API key");
    expect(err.isRetryable).toBe(false);
    expect(chatPosts()).toHaveLength(1);
  });

  it("an empty wallet carries the balance, the hold and the top-up link", async () => {
    const kunavo = provider(KEYS.broke);
    const err = (await failure(generateText({ model: kunavo(chatModel()), prompt: "hi" }))) as APICallError;
    expect(err.statusCode).toBe(402);
    expect(err.message).toContain("Wallet balance is too low");
    expect(err.isRetryable).toBe(false);
    const data = err.data as { error: Record<string, unknown> };
    expect(data.error.code).toBe("insufficient_balance");
    expect(data.error.balance_usd).toBe(0.0012);
    expect(data.error.topup_url).toBe("https://kunavo.com/app/billing?topup=20");
    expect(chatPosts()).toHaveLength(1);
  });

  it("a model of another kind is refused with where it is served", async () => {
    const kunavo = provider();
    const image = api.models.find((m) => m.kunavo.endpoint === "image")!.id;
    const err = (await failure(generateText({ model: kunavo(image), prompt: "hi" }))) as APICallError;
    expect(err.statusCode).toBe(404);
    expect(err.message).toBe(
      `Model '${image}' is not available on /v1/chat/completions; call it on POST /v1/images/generations`
    );
  });

  it("an unknown model is refused by the API, not guessed at here", async () => {
    const kunavo = provider();
    const err = (await failure(generateText({ model: kunavo("gpt-99"), prompt: "hi" }))) as APICallError;
    expect(err.statusCode).toBe(404);
    expect(err.message).toBe("Model 'gpt-99' is not available");
  });

  it("a 5xx is retried by the AI SDK", async () => {
    const kunavo = provider();
    api.force("POST /chat/completions", {
      status: 502,
      body: { error: { message: "Upstream provider error", type: "upstream_error", code: "upstream_error", param: null } },
    });
    const { text } = await generateText({ model: kunavo(chatModel()), prompt: "hi", maxRetries: 1 });
    expect(text).toBe("echo: hi");
    expect(chatPosts()).toHaveLength(2);
  });
});

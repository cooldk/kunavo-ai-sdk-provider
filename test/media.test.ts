import { APICallError, UnsupportedFunctionalityError } from "@ai-sdk/provider";
import { experimental_generateVideo as generateVideo, generateImage, generateText } from "ai";
import { afterAll, afterEach, beforeAll, describe, expect, it, onTestFinished } from "vitest";
import { createKunavo } from "../src/index.js";
import { resolutionTier } from "../src/kunavo-video-model.js";
import { KEYED_ANSWERS, KEYS, OLD_GATEWAY_ANSWERS, startStandIn, type StandIn } from "./stand-in.js";

let api: StandIn;

const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4, 5, 6, 7, 8]);
const MP4 = new Uint8Array([0, 0, 0, 0x18, 0x66, 0x74, 0x79, 0x70, 0x69, 0x73, 0x6f, 0x6d, 9, 9, 9, 9]);

/** Every request for a result file, by URL. */
const downloads: Array<{ url: string; authorization: string | null }> = [];
/** Statuses the file host answers its next requests with, before it serves again. */
const fileHostFailures: number[] = [];

/**
 * The stand-in's result URLs point at hosts that do not exist. This fetch
 * answers them with a small file and passes everything else on.
 */
const fetchWithFiles: typeof fetch = async (input, init) => {
  const url = new URL(typeof input === "string" || input instanceof URL ? input : input.url);
  if (url.hostname === "files.kunavo.com" || url.hostname === "tempfile.example.test") {
    downloads.push({ url: url.href, authorization: new Headers(init?.headers).get("authorization") });
    const failure = fileHostFailures.shift();
    if (failure !== undefined) return new Response("unavailable", { status: failure });
    const video = url.pathname.endsWith(".mp4");
    return new Response(video ? MP4 : PNG, {
      status: 200,
      headers: { "content-type": video ? "video/mp4" : "image/png" },
    });
  }
  return fetch(input, init);
};

beforeAll(async () => {
  api = await startStandIn();
});
afterAll(async () => {
  await api.close();
});
afterEach(() => {
  api.reset();
  downloads.length = 0;
  fileHostFailures.length = 0;
});

const provider = (key: string = KEYS.rich, fetchFn: typeof fetch = fetchWithFiles) =>
  createKunavo({ apiKey: key, baseURL: api.url, fetch: fetchFn });

const modelOn = (endpoint: string) => api.models.find((m) => m.kunavo.endpoint === endpoint)!.id;
/** A model on the endpoint whose tiers are set by this field. */
const tieredBy = (endpoint: string, parameter: string): string =>
  api.models.find((m) => m.kunavo.endpoint === endpoint && m.kunavo.tiers?.parameter === parameter)!.id;
const capsOf = (m: StandIn["models"][number]): string[] =>
  (m.kunavo as unknown as { capabilities?: string[] }).capabilities ?? [];
/** A model on the endpoint that the catalog lists with these capabilities and without those. */
const modelWith = (endpoint: string, has: string[], lacks: string[] = []): string => {
  const found = api.models.find(
    (m) =>
      m.kunavo.endpoint === endpoint &&
      has.every((c) => capsOf(m).includes(c)) &&
      lacks.every((c) => !capsOf(m).includes(c))
  );
  if (!found) throw new Error(`no ${endpoint} model with ${has.join("+")} and without ${lacks.join("+")}`);
  return found.id;
};
/**
 * A video model listed with image-to-video and not first-last-frame. The
 * catalog has none since it lists first-last-frame wherever the supplier
 * takes a last frame (2026-10-16), so one is made here, for the test that
 * calls this: a model that takes both has first-last-frame taken off its
 * entry, as the list would give a model that takes one frame, and put back
 * when the test ends.
 */
const oneFrameOnly = () => {
  const model = api.models.find(
    (m) => m.kunavo.endpoint === "video" && capsOf(m).includes("image-to-video") && capsOf(m).includes("first-last-frame")
  );
  if (!model) throw new Error("the fixture has no video model with image-to-video+first-last-frame");
  const entry = model.kunavo as { capabilities?: string[] };
  const listed = entry.capabilities;
  entry.capabilities = listed!.filter((c) => c !== "first-last-frame");
  onTestFinished(() => {
    entry.capabilities = listed;
  });
  return model;
};
const bad502 = {
  status: 502,
  body: { error: { message: "Upstream provider error", type: "upstream_error", code: "upstream_error", param: null } },
};
/** What a `fetch` of the caller's own throws when it gives each request a time limit. */
const cutOff = () => new DOMException("The operation timed out.", "TimeoutError");
const perSecondVideo = () => api.models.find((m) => m.kunavo.billing?.unit === "per_second")!.id;
const posts = (route: string) => api.requests.filter((r) => r.method === "POST" && r.path === `/v1${route}`);
const gets = (prefix: string) => api.requests.filter((r) => r.method === "GET" && r.path.startsWith(`/v1${prefix}`));
/** Polls in these tests come a few milliseconds apart. */
const fast = { kunavo: { pollIntervalMs: 5 } };
const failure = async (p: PromiseLike<unknown>): Promise<unknown> =>
  Promise.resolve(p).then(
    () => {
      throw new Error("expected a rejection");
    },
    (err) => err
  );

describe("generateImage", () => {
  it("submits a task, polls it and returns the image's bytes, with its URL beside them", async () => {
    const kunavo = provider();
    const model = tieredBy("image", "resolution");
    const result = await generateImage({
      model: kunavo.image(model),
      prompt: "a red bicycle",
      size: "1536x1024",
      providerOptions: { kunavo: { ...fast.kunavo, resolution: "2K" } },
    });

    const submit = posts("/images/generations")[0]!;
    expect(submit.body).toEqual({
      model,
      prompt: "a red bicycle",
      size: "1536x1024",
      resolution: "2K",
      async: true,
    });
    // Under a key made for the call, which the polls do not carry.
    expect(submit.headers["idempotency-key"]).toMatch(/^kunavo_img_[0-9a-f-]{36}$/);
    for (const g of gets("/images/")) expect(g.headers).not.toHaveProperty("idempotency-key");
    expect(result.images).toHaveLength(1);
    expect(Array.from(result.image.uint8Array)).toEqual(Array.from(PNG));
    expect(result.image.mediaType).toBe("image/png");
    expect(result.warnings).toEqual([]);

    const meta = result.providerMetadata.kunavo!.images as Array<Record<string, any>>;
    expect(meta).toHaveLength(1);
    expect(meta[0]!.url).toMatch(/^https:\/\/files\.kunavo\.com\/.+\.png$/);
    expect(meta[0]!.taskId).toMatch(/^img_/);
    expect(meta[0]!.archived).toBe(true);
    expect(meta[0]!.idempotencyKey).toBe(submit.headers["idempotency-key"]);
    expect(gets(`/images/${meta[0]!.taskId}`)).toHaveLength(2);
    expect(downloads.map((d) => d.url)).toEqual([meta[0]!.url]);
  });

  it("does not send the API key to the host a file is downloaded from", async () => {
    const kunavo = provider();
    await generateImage({ model: kunavo.image(modelOn("image")), prompt: "a fox", providerOptions: fast });
    expect(downloads).toHaveLength(1);
    expect(downloads[0]!.authorization).toBeNull();
    // The API itself did get it.
    expect(posts("/images/generations")[0]!.headers.authorization).toBe(`Bearer ${KEYS.rich}`);
  });

  it("sends an aspect ratio under the API's one name for a shape", async () => {
    const kunavo = provider();
    await generateImage({ model: kunavo.image(modelOn("image")), prompt: "a fox", aspectRatio: "16:9", providerOptions: fast });
    expect(posts("/images/generations")[0]!.body).toMatchObject({ size: "16:9" });
  });

  it("sends the render-speed tier under the API's name", async () => {
    const kunavo = provider();
    await generateImage({
      model: kunavo.image(tieredBy("image", "rendering_speed")),
      prompt: "a poster",
      providerOptions: { kunavo: { ...fast.kunavo, renderingSpeed: "TURBO" } },
    });
    expect(posts("/images/generations")[0]!.body).toMatchObject({ rendering_speed: "TURBO" });
  });

  it("makes one task for each image asked for, each under a key of its own", async () => {
    const kunavo = provider();
    const result = await generateImage({ model: kunavo.image(modelOn("image")), prompt: "a fox", n: 3, providerOptions: fast });
    expect(posts("/images/generations")).toHaveLength(3);
    expect(result.images).toHaveLength(3);
    const ids = (result.providerMetadata.kunavo!.images as Array<{ taskId: string }>).map((i) => i.taskId);
    expect(new Set(ids).size).toBe(3);
    const keys = posts("/images/generations").map((r) => r.headers["idempotency-key"]!);
    const base = keys[0]!.replace(/:\d$/, "");
    expect(base).toMatch(/^kunavo_img_/);
    expect([...keys].sort()).toEqual([`${base}:1`, `${base}:2`, `${base}:3`]);
    // A second call is given a key of its own.
    await generateImage({ model: kunavo.image(modelOn("image")), prompt: "a fox", providerOptions: fast });
    expect(posts("/images/generations").at(-1)!.headers["idempotency-key"]).not.toContain(base);
  });

  it("submits under a key of the caller's own, with each image's number after it", async () => {
    const kunavo = provider();
    const before = api.tasks.size;
    const call = () =>
      generateImage({
        model: kunavo.image(modelOn("image")),
        prompt: "a fox",
        n: 2,
        headers: { "Idempotency-Key": "fox-pair-1" },
        providerOptions: fast,
      });
    const first = await call();
    expect(posts("/images/generations").map((r) => r.headers["idempotency-key"]).sort()).toEqual(["fox-pair-1:1", "fox-pair-1:2"]);
    for (const g of gets("/images/")) expect(g.headers).not.toHaveProperty("idempotency-key");
    // The same call sent again under it gets the same images, and makes none.
    const again = await call();
    const ids = (r: typeof first) => (r.providerMetadata.kunavo!.images as Array<{ taskId: string }>).map((i) => i.taskId).sort();
    expect(ids(again)).toEqual(ids(first));
    expect(api.tasks.size).toBe(before + 2);
  });

  it("refuses a key of the caller's that the API would refuse, before anything is sent", async () => {
    const kunavo = provider();
    const long = (await failure(
      generateImage({ model: kunavo.image(modelOn("image")), prompt: "a fox", headers: { "idempotency-key": "k".repeat(129) } })
    )) as Error;
    expect(long.message).toContain("at most 128 characters and refuses a longer one");
    // 127 fits one image, and not three: each is given a number after it.
    const three = (await failure(
      generateImage({ model: kunavo.image(modelOn("image")), prompt: "a fox", n: 3, headers: { "idempotency-key": "k".repeat(127) } })
    )) as Error;
    expect(three.message).toContain("for 3 images the key is given a number after it");
    expect(posts("/images/generations")).toHaveLength(0);
    // (Not the video tests' 127 k's: a key stands for one request.)
    await generateImage({
      model: kunavo.image(modelOn("image")),
      prompt: "a fox",
      headers: { "Idempotency-Key": "i".repeat(127) },
      providerOptions: fast,
    });
    expect(posts("/images/generations")).toHaveLength(1);
  });

  it("passes on the API's refusal of a key that stands for another request: nothing was made", async () => {
    const kunavo = provider();
    const headers = { "Idempotency-Key": "one-request-key" };
    await generateImage({ model: kunavo.image(modelOn("image")), prompt: "a fox", headers, providerOptions: fast });
    const before = api.tasks.size;
    const err = (await failure(
      generateImage({ model: kunavo.image(modelOn("image")), prompt: "a hare", headers, providerOptions: fast })
    )) as APICallError;
    expect(err.statusCode).toBe(400);
    expect(err.message).toContain("This Idempotency-Key has already started an image");
    expect(err.message).toContain("for a request with another prompt or other options");
    expect(api.tasks.size).toBe(before);
  });

  it("warns about what it cannot pass on", async () => {
    const kunavo = provider();
    const result = await generateImage({
      model: kunavo.image(modelOn("image")),
      prompt: "a fox",
      seed: 7,
      size: "1024x1024",
      aspectRatio: "1:1",
      providerOptions: fast,
    });
    expect(result.warnings).toEqual([
      { type: "unsupported", feature: "seed" },
      { type: "unsupported", feature: "aspectRatio", details: "size and aspectRatio were both given; size was sent." },
    ]);
    expect(posts("/images/generations")[0]!.body).not.toHaveProperty("seed");
  });

  it("edits an image on the edit endpoint, sending bytes inline and URLs as they are", async () => {
    const kunavo = provider();
    const model = modelWith("image_edit", ["multi-image-input"]);
    const result = await generateImage({
      model: kunavo.image(model),
      prompt: {
        text: "put a hat on the cat",
        images: [PNG, "https://example.com/hat.png"],
      },
      providerOptions: fast,
    });
    const body = posts("/images/edits")[0]!.body as Record<string, any>;
    expect(body.model).toBe(model);
    expect(body.prompt).toBe("put a hat on the cat");
    // Each source once: the API hosts every inline image it is sent, and one
    // sent under two names would reach the model as two pictures.
    expect(body).not.toHaveProperty("image");
    expect(body.image_urls).toEqual([
      `data:image/png;base64,${Buffer.from(PNG).toString("base64")}`,
      "https://example.com/hat.png",
    ]);
    expect(body.async).toBe(true);
    expect(posts("/images/generations")).toHaveLength(0);
    expect(result.images).toHaveLength(1);
    // What the model is given, once the API has hosted the inline image: two
    // pictures, in the order they were passed.
    const taskId = (result.providerMetadata.kunavo!.images as Array<{ taskId: string }>)[0]!.taskId;
    const sources = api.tasks.get(taskId)!.sources;
    expect(sources).toHaveLength(2);
    expect(sources[1]).toBe("https://example.com/hat.png");
  });

  it("sends a mask with the image it belongs to, to a model listed as taking one", async () => {
    const kunavo = provider();
    const model = modelWith("image_edit", ["inpainting"]);
    await generateImage({
      model: kunavo.image(model),
      prompt: { text: "replace the sign", images: ["https://example.com/street.png"], mask: PNG },
      providerOptions: fast,
    });
    expect(posts("/images/edits")[0]!.body).toMatchObject({
      model,
      image: "https://example.com/street.png",
      mask: `data:image/png;base64,${Buffer.from(PNG).toString("base64")}`,
    });
  });

  it("sends a single source image under the one name the API has for it", async () => {
    const kunavo = provider();
    const result = await generateImage({
      model: kunavo.image(modelOn("image_edit")),
      prompt: { text: "make the sky overcast", images: [PNG] },
      providerOptions: fast,
    });
    const body = posts("/images/edits")[0]!.body as Record<string, any>;
    expect(body.image).toBe(`data:image/png;base64,${Buffer.from(PNG).toString("base64")}`);
    expect(body).not.toHaveProperty("image_urls");
    const taskId = (result.providerMetadata.kunavo!.images as Array<{ taskId: string }>)[0]!.taskId;
    expect(api.tasks.get(taskId)!.sources).toHaveLength(1);
  });

  it("a failed task is an error that says so, and is not submitted again", async () => {
    const kunavo = provider();
    const err = (await failure(
      generateImage({ model: kunavo.image(modelOn("image")), prompt: "a fox [fail]", providerOptions: fast })
    )) as Error;
    expect(err.message).toMatch(/Image task img_\w+ failed: Image generation failed\. A failed task is not charged\./);
    expect(posts("/images/generations")).toHaveLength(1);
    expect(downloads).toHaveLength(0);
  });

  it("a submit that got no answer is sent again under its key, and is one image", async () => {
    const kunavo = provider();
    const before = api.tasks.size;
    api.force("POST /images/generations", { drop: true });
    const result = await generateImage({ model: kunavo.image(modelOn("image")), prompt: "a fox", providerOptions: fast });
    expect(result.images).toHaveLength(1);
    const keys = posts("/images/generations").map((r) => r.headers["idempotency-key"]);
    expect(keys).toHaveLength(2);
    expect(keys[1]).toBe(keys[0]);
    expect(api.tasks.size).toBe(before + 1);
  });

  it("a refusal for money is passed on with the API's figures, once", async () => {
    const kunavo = provider(KEYS.broke);
    const err = (await failure(
      generateImage({ model: kunavo.image(modelOn("image")), prompt: "a fox", providerOptions: fast })
    )) as APICallError;
    expect(APICallError.isInstance(err)).toBe(true);
    expect(err.statusCode).toBe(402);
    expect((err.data as { error: Record<string, unknown> }).error.balance_usd).toBe(0.0012);
    expect(posts("/images/generations")).toHaveLength(1);
  });

  it("a chat model is refused by the API with where it is served", async () => {
    const kunavo = provider();
    const chat = modelOn("chat");
    const err = (await failure(
      generateImage({ model: kunavo.image(chat), prompt: "a fox", providerOptions: fast })
    )) as APICallError;
    expect(err.statusCode).toBe(404);
    expect(err.message).toContain(`Model '${chat}' is not available on /v1/images/generations; call it on`);
  });

  it("gives up after the time it was given, and says the task still exists", async () => {
    api.pollsBeforeDone = 10_000;
    const kunavo = provider();
    const err = (await failure(
      generateImage({
        model: kunavo.image(modelOn("image")),
        prompt: "a fox",
        providerOptions: { kunavo: { pollIntervalMs: 5, pollTimeoutMs: 60 } },
      })
    )) as Error;
    expect(err.message).toMatch(
      /Image task img_[\w-]+ could not be followed to its result: after 0 s it was still (queued|in_progress)\./
    );
    expect(err.message).toContain("it is charged if it completes");
    expect(err.message).toContain("instead of generating the image again");
    // With the AI SDK's own retries left on: still one submit.
    expect(posts("/images/generations")).toHaveLength(1);
  });

  it("says when the file is the model provider's temporary one", async () => {
    const kunavo = provider();
    const result = await generateImage({
      model: kunavo.image(modelOn("image")),
      prompt: "a fox [unarchived]",
      providerOptions: fast,
    });
    expect(result.warnings.map((w) => w.type)).toEqual(["other"]);
    expect((result.providerMetadata.kunavo!.images as Array<{ archived: boolean }>)[0]!.archived).toBe(false);
  });

  it("stops when the caller aborts, having said which task it leaves behind", async () => {
    api.pollsBeforeDone = 10_000;
    const kunavo = provider();
    const controller = new AbortController();
    const created: string[] = [];
    const pending = failure(
      generateImage({
        model: kunavo.image(modelOn("image"), { onTaskCreated: (task) => void created.push(task.id) }),
        prompt: "a fox",
        abortSignal: controller.signal,
        providerOptions: { kunavo: { pollIntervalMs: 20 } },
      })
    );
    setTimeout(() => controller.abort(), 80);
    const err = (await pending) as Error & { taskIds?: string[] };
    expect(err.name).toBe("AbortError");
    expect(posts("/images/generations")).toHaveLength(1);
    expect(created).toHaveLength(1);
    expect(created[0]).toMatch(/^img_/);
    expect(api.tasks.has(created[0]!)).toBe(true);
    // The error itself says which task goes on, hook or no hook.
    expect(err.taskIds).toEqual(created);
    expect(err.message).toContain(`image task ${created[0]} was created`);
    expect(err.message).toContain(`GET ${api.url}/images/${created[0]}`);
  });

  it("an abort before anything was created is the caller's abort and nothing more", async () => {
    const kunavo = provider();
    const controller = new AbortController();
    controller.abort();
    const err = (await failure(
      generateImage({ model: kunavo.image(modelOn("image")), prompt: "a fox", abortSignal: controller.signal })
    )) as Error & { taskIds?: string[]; unansweredSubmits?: number };
    expect(err.name).toBe("AbortError");
    expect(err.taskIds).toBeUndefined();
    expect(err.unansweredSubmits).toBeUndefined();
    expect(posts("/images/generations")).toHaveLength(0);
  });

  it("an abort that cuts a submit off says that the submit may have arrived, and gives its key", async () => {
    const kunavo = provider();
    const before = api.tasks.size;
    // The API takes its time over the submit, and makes the task.
    api.force("POST /images/generations", { delayMs: 250 });
    const controller = new AbortController();
    const pending = failure(
      generateImage({ model: kunavo.image(modelOn("image")), prompt: "a fox", abortSignal: controller.signal })
    );
    await expect.poll(() => posts("/images/generations").length).toBe(1);
    controller.abort();
    const err = (await pending) as Error & { taskIds: string[]; unansweredSubmits: number; idempotencyKeys: string[] };
    expect(err.name).toBe("AbortError");
    expect(err.taskIds).toEqual([]);
    expect(err.unansweredSubmits).toBe(1);
    const key = posts("/images/generations")[0]!.headers["idempotency-key"]!;
    expect(err.idempotencyKeys).toEqual([key]);
    expect(err.message).toContain("1 image submit was on its way and had not been answered");
    expect(err.message).toContain("it is not known whether it made a task");
    expect(err.message).toContain(`Sent again under its key (${key}), each gets the task it made, if it made one.`);
    // It did, and the same call under that key gets it without a second one.
    await expect.poll(() => api.tasks.size).toBe(before + 1);
    const again = await generateImage({
      model: kunavo.image(modelOn("image")),
      prompt: "a fox",
      headers: { "Idempotency-Key": key },
      providerOptions: fast,
    });
    expect((again.providerMetadata.kunavo!.images as Array<{ taskId: string }>)[0]!.taskId).toBe([...api.tasks.keys()].at(-1));
    expect(api.tasks.size).toBe(before + 1);
  });
});

describe("generateImage: several images in one call", () => {
  it("makes them all in one go, however many: none is lost to another's refusal", async () => {
    // Five were asked for; the API refuses one of the submits.
    api.force("POST /images/generations", {
      status: 400,
      body: { error: { message: "'prompt' was refused", type: "invalid_request_error", code: null, param: "prompt" } },
    });
    const model = provider().image(modelOn("image"));
    expect(model.maxImagesPerCall).toBe(Number.MAX_SAFE_INTEGER);
    const result = await generateImage({ model, prompt: "a fox", n: 5, providerOptions: fast });
    expect(posts("/images/generations")).toHaveLength(5);
    expect(result.images).toHaveLength(4);
    const lost = result.warnings.filter((w) => w.type === "other") as Array<{ message: string }>;
    expect(lost).toHaveLength(1);
    expect(lost[0]!.message).toMatch(/^Image \d of 5 could not be made and is missing from the result: 'prompt' was refused/);
  });

  it("opens four submits at a time", async () => {
    // Six submits that take 150 ms each: four, then two.
    api.force("POST /images/generations", ...Array.from({ length: 6 }, () => ({ delayMs: 150 })));
    api.pollsBeforeDone = 0;
    const started = Date.now();
    const result = await generateImage({
      model: provider().image(modelOn("image")),
      prompt: "a fox",
      n: 6,
      providerOptions: { kunavo: { pollIntervalMs: 1 } },
    });
    expect(result.images).toHaveLength(6);
    expect(Date.now() - started).toBeGreaterThanOrEqual(290);
  });

  it("sends a submit again that the API turned away for the rate, since that made nothing", async () => {
    api.force("POST /images/generations", {
      status: 429,
      headers: { "retry-after": "0.05" },
      body: { error: { message: "Too many requests", type: "rate_limit_error", code: "rate_limit_error", param: null } },
    });
    const before = api.tasks.size;
    const result = await generateImage({
      model: provider().image(modelOn("image")),
      prompt: "a fox",
      providerOptions: fast,
      maxRetries: 0,
    });
    expect(posts("/images/generations")).toHaveLength(2);
    expect(api.tasks.size).toBe(before + 1);
    expect(result.images).toHaveLength(1);
    expect(result.warnings).toEqual([]);
  });

  it("names every task of the call when the caller aborts", async () => {
    api.pollsBeforeDone = 10_000;
    const controller = new AbortController();
    const pending = failure(
      generateImage({
        model: provider().image(modelOn("image")),
        prompt: "a fox",
        n: 3,
        abortSignal: controller.signal,
        providerOptions: { kunavo: { pollIntervalMs: 20 } },
      })
    );
    await expect.poll(() => posts("/images/generations").length).toBe(3);
    await new Promise((r) => setTimeout(r, 40));
    controller.abort();
    const err = (await pending) as Error & { taskIds: string[] };
    expect(err.name).toBe("AbortError");
    expect(err.taskIds).toHaveLength(3);
    for (const id of err.taskIds) expect(api.tasks.has(id)).toBe(true);
    expect(err.message).toContain("were created");
  });
});

describe("generateImage: what a model does not take is the API's to refuse", () => {
  it("a mask or a second image the model does not take is sent, refused with a 400 that names the field, and passed on", async () => {
    const kunavo = provider();
    const unmasked = modelWith("image_edit", [], ["inpainting"]);
    const masked = (await failure(
      generateImage({
        model: kunavo.image(unmasked),
        prompt: { text: "x", images: ["https://example.com/a.png"], mask: "https://example.com/m.png" },
        providerOptions: fast,
      })
    )) as APICallError;
    expect(APICallError.isInstance(masked)).toBe(true);
    expect(masked.statusCode).toBe(400);
    expect(masked.isRetryable).toBe(false);
    expect(masked.message).toBe(
      `${unmasked} does not take a mask: describe the edit in the prompt. A mask needs a model that lists inpainting in GET /v1/models.`
    );
    expect((masked.data as { error: { param: string } }).error.param).toBe("mask");

    const single = modelWith("image_edit", [], ["multi-image-input"]);
    const several = (await failure(
      generateImage({
        model: kunavo.image(single),
        prompt: { text: "x", images: ["https://example.com/a.png", "https://example.com/b.png"] },
        providerOptions: fast,
      })
    )) as APICallError;
    expect(several.message).toBe(
      `${single} edits one image, and this request has 2. Several images need a model that lists multi-image-input in GET /v1/models.`
    );
    // Each sent once, under its key, and no model list read for them.
    expect(posts("/images/edits")).toHaveLength(2);
    expect(gets("/models")).toHaveLength(0);
  });

  it("a tier the model does not have is refused the same way, before anything is charged", async () => {
    const kunavo = provider();
    const flat = api.models.find((m) => m.kunavo.endpoint === "image" && !m.kunavo.tiers)!.id;
    const err = (await failure(
      generateImage({
        model: kunavo.image(flat),
        prompt: "a fox",
        providerOptions: { kunavo: { ...fast.kunavo, resolution: "4K" } },
      })
    )) as APICallError;
    expect(err.statusCode).toBe(400);
    expect(err.message).toBe(`${flat} has one price and no 'resolution' to choose. Remove 'resolution'.`);
    expect(posts("/images/generations")).toHaveLength(1);
  });
});

describe("generateImage: a time limit that is not the caller's cancellation", () => {
  /** A fetch that cuts the n-th request to `match` off, as a fetch with its own time limit does. */
  const cutting = (match: (url: URL, method: string) => boolean, times = 1): typeof fetch => {
    let left = times;
    return async (input, init) => {
      const url = new URL(typeof input === "string" || input instanceof URL ? input : input.url);
      if (left > 0 && match(url, init?.method ?? "GET")) {
        left -= 1;
        throw cutOff();
      }
      return fetchWithFiles(input, init);
    };
  };

  it("on a poll, is one poll that got no answer: the next is waited for", async () => {
    const kunavo = provider(KEYS.rich, cutting((url, method) => method === "GET" && url.pathname.includes("/images/"), 2));
    const result = await generateImage({ model: kunavo.image(modelOn("image")), prompt: "a fox", providerOptions: fast });
    expect(result.images).toHaveLength(1);
    expect(posts("/images/generations")).toHaveLength(1);
  });

  it("on the submit, leaves the outcome unknown: it is sent again under its key by this code, never by the SDK", async () => {
    const keys: string[] = [];
    const counting = provider(KEYS.rich, async (input, init) => {
      const url = new URL(typeof input === "string" || input instanceof URL ? input : input.url);
      if (init?.method === "POST" && url.pathname.endsWith("/images/generations")) {
        keys.push(new Headers(init.headers).get("idempotency-key")!);
        throw cutOff();
      }
      return fetchWithFiles(input, init);
    });
    const err = (await failure(
      generateImage({ model: counting.image(modelOn("image")), prompt: "a fox", providerOptions: fast })
    )) as APICallError;
    expect(APICallError.isInstance(err)).toBe(true);
    expect(err.isRetryable).toBe(false);
    expect(err.message).toContain("it is not known whether the task was created");
    // Three tries, all under the one key, and the error gives it.
    expect(keys).toHaveLength(3);
    expect(new Set(keys).size).toBe(1);
    expect(err.message).toContain(`The image submit was sent 3 times under the Idempotency-Key "${keys[0]}", and its last try got no answer`);
    expect(err.message).toContain(`send the call again with the same arguments and the header "Idempotency-Key: ${keys[0]}"`);
    expect((err.data as { idempotencyKey: string }).idempotencyKey).toBe(keys[0]);
  });

  it("on the download, is tried again", async () => {
    const kunavo = provider(KEYS.rich, cutting((url) => url.hostname === "files.kunavo.com"));
    const result = await generateImage({ model: kunavo.image(modelOn("image")), prompt: "a fox", providerOptions: fast });
    expect(result.images).toHaveLength(1);
    expect(posts("/images/generations")).toHaveLength(1);
  });
});

describe("the hook that is told of a task", () => {
  it("may be async and may fail: neither costs the image nor leaves a rejection unhandled", async () => {
    const unhandled: unknown[] = [];
    const onUnhandled = (reason: unknown) => void unhandled.push(reason);
    process.on("unhandledRejection", onUnhandled);
    try {
      const told: string[] = [];
      const result = await generateImage({
        model: provider().image(modelOn("image"), {
          onTaskCreated: async (task) => {
            told.push(task.id);
            throw new Error("the hook's own trouble");
          },
        }),
        prompt: "a fox",
        providerOptions: fast,
      });
      await new Promise((r) => setTimeout(r, 30));
      expect(result.images).toHaveLength(1);
      expect(told).toHaveLength(1);
      expect(unhandled).toEqual([]);
    } finally {
      process.off("unhandledRejection", onUnhandled);
    }
  });
});

describe("generateImage: a task that exists is never bought twice", () => {
  const bad = (status: number) => ({
    status,
    body: { error: { message: "Upstream provider error", type: "upstream_error", code: "upstream_error", param: null } },
  });
  const image = () => generateImage({ model: provider().image(modelOn("image")), prompt: "a fox", providerOptions: fast });

  it("a poll that fails with a 5xx is waited out, not answered with a new submit", async () => {
    api.force("GET /images/*", bad(502), bad(500));
    const result = await image();
    expect(result.images).toHaveLength(1);
    expect(posts("/images/generations")).toHaveLength(1);
    expect(api.tasks.size).toBeGreaterThan(0);
  });

  it("so is a poll that gets no answer, and one that is rate limited", async () => {
    api.force("GET /images/*", { drop: true }, bad(429));
    const result = await image();
    expect(result.images).toHaveLength(1);
    expect(posts("/images/generations")).toHaveLength(1);
  });

  it("polls that never answer end at the time limit, with the task's id and no second submit", async () => {
    const down = Array.from({ length: 40 }, () => bad(503));
    api.force("GET /images/*", ...down);
    const err = (await failure(
      generateImage({
        model: provider().image(modelOn("image")),
        prompt: "a fox",
        providerOptions: { kunavo: { pollIntervalMs: 5, pollTimeoutMs: 80 } },
      })
    )) as APICallError;
    expect(APICallError.isInstance(err)).toBe(true);
    expect(err.isRetryable).toBe(false);
    expect(err.message).toMatch(/Image task img_[\w-]+ could not be followed to its result: after 0 s it could not be read/);
    expect((err.data as { taskId: string }).taskId).toMatch(/^img_/);
    expect(posts("/images/generations")).toHaveLength(1);
  });

  it("a task the API no longer knows is an error about that task, not a reason to submit again", async () => {
    api.force("GET /images/*", {
      status: 404,
      body: { error: { message: "Image 'img_x' not found", type: "not_found_error", code: "not_found_error", param: null } },
    });
    const err = (await failure(image())) as APICallError;
    expect(err.isRetryable).toBe(false);
    // The 404 is the poll's, not the request's that made the task: carried as
    // a status of the error it would pass for a refusal that made nothing.
    expect(err.statusCode).toBeUndefined();
    expect(err.data).toMatchObject({ statusCode: 404 });
    expect(err.message).toContain("could not be followed to its result");
    expect(posts("/images/generations")).toHaveLength(1);
  });

  it("an image that was made and then lost is not bought again because another of the call was turned away", async () => {
    const limited = {
      status: 429,
      headers: { "retry-after": "0.02" },
      body: { error: { message: "Too many requests", type: "rate_limit_error", code: "rate_limit_error", param: null } },
    };
    for (const lost of ["poll", "file"] as const) {
      const before = api.tasks.size;
      // Of two images, one is turned away for the rate, twice. The other is
      // made, and then cannot be read (or its file cannot be fetched). (Three
      // refusals: the two submits go out side by side and take one each, and
      // of their second tries one is turned away again.)
      api.force("POST /images/generations", limited, limited, limited);
      if (lost === "poll") {
        api.force("GET /images/*", ...Array.from({ length: 5 }, () => ({
          status: 404,
          body: { error: { message: "Image not found", type: "not_found_error", code: "not_found_error", param: null } },
        })));
      } else {
        fileHostFailures.push(404);
      }
      const err = (await failure(
        generateImage({ model: provider().image(modelOn("image")), prompt: "a fox", n: 2, providerOptions: fast })
      )) as APICallError;
      // One task was made, once: the call was not run again by the AI SDK.
      expect(api.tasks.size, lost).toBe(before + 1);
      expect(posts("/images/generations"), lost).toHaveLength(4);
      const made = [...api.tasks.keys()].at(-1)!;
      expect(APICallError.isInstance(err), lost).toBe(true);
      expect(err.isRetryable, lost).toBe(false);
      expect(err.message, lost).toContain("None of the 2 images could be returned");
      expect(err.message, lost).toContain(`Created, and charged if they complete: ${made}`);
      expect(err.message, lost).toContain("Too many requests");
      expect((err.data as { taskIds: string[] }).taskIds, lost).toEqual([made]);
      api.reset();
      fileHostFailures.length = 0;
      downloads.length = 0;
    }
  });

  it("images that were all turned away are a refusal, passed on as one: nothing was made", async () => {
    const before = api.tasks.size;
    const limited = {
      status: 429,
      headers: { "retry-after": "0.02" },
      body: { error: { message: "Too many requests", type: "rate_limit_error", code: "rate_limit_error", param: null } },
    };
    api.force("POST /images/generations", limited, limited, limited, limited);
    const err = (await failure(
      generateImage({ model: provider().image(modelOn("image")), prompt: "a fox", n: 2, providerOptions: fast, maxRetries: 0 })
    )) as APICallError;
    expect(err.statusCode).toBe(429);
    expect(api.tasks.size).toBe(before);
  });

  it("a download that fails is tried again, not paid for again", async () => {
    fileHostFailures.push(503, 503);
    const result = await image();
    expect(result.images).toHaveLength(1);
    expect(downloads).toHaveLength(3);
    expect(posts("/images/generations")).toHaveLength(1);
  });

  it("a file that cannot be downloaded is reported with its URL, and the image is not made again", async () => {
    fileHostFailures.push(503, 503, 503, 503, 503, 503, 503, 503, 503);
    const err = (await failure(image())) as APICallError;
    expect(err.isRetryable).toBe(false);
    expect(err.message).toMatch(/Image task img_[\w-]+ completed, and its file is at https:\/\/files\.kunavo\.com\/\S+\.png, but could not be downloaded/);
    expect(posts("/images/generations")).toHaveLength(1);
    expect(downloads).toHaveLength(3);
  });

  it("a submit answered with a 5xx is sent again under its key: the task may have been made", async () => {
    const before = api.tasks.size;
    api.force("POST /images/generations", bad(502));
    const result = await image();
    expect(result.images).toHaveLength(1);
    const keys = posts("/images/generations").map((r) => r.headers["idempotency-key"]);
    expect(keys).toHaveLength(2);
    expect(keys[1]).toBe(keys[0]);
    expect(api.tasks.size).toBe(before + 1);
  });

  it("a submit that failed after the task was made is sent again, and gets that task", async () => {
    // The route made the task and then answered 500 (it can: the row is
    // written before the answer is put together). The second try, under the
    // same key, is answered with the task.
    const before = api.tasks.size;
    api.force("POST /images/generations", { after: bad(500) });
    const result = await image();
    expect(result.images).toHaveLength(1);
    expect(posts("/images/generations")).toHaveLength(2);
    expect(api.tasks.size).toBe(before + 1);
    expect((result.providerMetadata.kunavo!.images as Array<{ taskId: string }>)[0]!.taskId).toBe([...api.tasks.keys()].at(-1));
  });

  it("so is a submit that arrived and whose answer was lost", async () => {
    const before = api.tasks.size;
    api.force("POST /images/generations", { after: { drop: true } });
    const result = await image();
    expect(result.images).toHaveLength(1);
    expect(posts("/images/generations")).toHaveLength(2);
    expect(api.tasks.size).toBe(before + 1);
  });

  it("so is an answer that is no task", async () => {
    const before = api.tasks.size;
    api.force("POST /images/generations", { after: { status: 200, body: { ok: true } } });
    const result = await image();
    expect(result.images).toHaveLength(1);
    expect(posts("/images/generations")).toHaveLength(2);
    expect(api.tasks.size).toBe(before + 1);
  });

  it("a submit whose every try goes unanswered is not left to the SDK, and names the key that finds the image", async () => {
    // Three tries, each received and each answered 502. The image exists;
    // the AI SDK must not send the call again under a new key.
    const before = api.tasks.size;
    api.force("POST /images/generations", { after: bad(502) }, { after: bad(502) }, { after: bad(502) });
    const err = (await failure(image())) as APICallError;
    expect(err.isRetryable).toBe(false);
    expect(err.statusCode).toBe(502);
    expect(api.tasks.size).toBe(before + 1);
    const key = posts("/images/generations")[0]!.headers["idempotency-key"]!;
    expect(posts("/images/generations").map((r) => r.headers["idempotency-key"])).toEqual([key, key, key]);
    expect(err.message).toContain(`The image submit was sent 3 times under the Idempotency-Key "${key}", and its last try was answered 502`);
    expect(err.message).toContain("it is not known whether the task was created");
    expect((err.data as { idempotencyKey: string }).idempotencyKey).toBe(key);

    // Doing what it says gets the image, and makes no second one.
    const found = await generateImage({
      model: provider().image(modelOn("image")),
      prompt: "a fox",
      headers: { "Idempotency-Key": key },
      providerOptions: fast,
    });
    expect(found.images).toHaveLength(1);
    expect(api.tasks.size).toBe(before + 1);
  });

  it("a key that another request is still being submitted under is waited out, not taken for a refusal", async () => {
    const before = api.tasks.size;
    api.force("POST /images/generations", {
      status: 409,
      headers: { "retry-after": "0.05" },
      body: {
        error: {
          message: "Another request with this Idempotency-Key is still being submitted. Send this one again in a minute: it is answered with that request's task.",
          type: "invalid_request_error",
          code: "idempotency_key_in_use",
          param: null,
        },
      },
    });
    const result = await image();
    expect(result.images).toHaveLength(1);
    expect(posts("/images/generations")).toHaveLength(2);
    expect(api.tasks.size).toBe(before + 1);
  });

  it("a refusal of a try that came after an unanswered one is not taken for a refusal of the image", async () => {
    // The first try makes the task and loses its answer; the second and the
    // one more it gets after a rate limit are turned away: that says nothing
    // of the first.
    const limited = {
      status: 429,
      headers: { "retry-after": "0.02" },
      body: { error: { message: "Too many requests", type: "rate_limit_error", code: "rate_limit_error", param: null } },
    };
    const before = api.tasks.size;
    api.force("POST /images/generations", { after: { drop: true } }, limited, limited);
    const err = (await failure(
      generateImage({ model: provider().image(modelOn("image")), prompt: "a fox", providerOptions: fast, maxRetries: 0 })
    )) as APICallError;
    expect(err.statusCode).toBe(429);
    expect(err.isRetryable).toBe(false);
    expect(posts("/images/generations")).toHaveLength(3);
    expect(err.message).toContain("was sent 3 times under the Idempotency-Key");
    expect(err.message).toContain("its last try was answered 429");
    expect(err.message).toContain("it is not known whether the task was created");
    expect(api.tasks.size).toBe(before + 1);
  });

  it("a submit the API refused before making anything is retried as usual", async () => {
    api.force("POST /images/generations", bad(429));
    const result = await generateImage({
      model: provider().image(modelOn("image")),
      prompt: "a fox",
      maxRetries: 1,
      providerOptions: fast,
    });
    expect(result.images).toHaveLength(1);
    expect(posts("/images/generations")).toHaveLength(2);
    // The refused one made no task.
    expect(downloads).toHaveLength(1);
  });

  it("one image of several failing does not throw the others away", async () => {
    // One of the three tasks is lost; the other two are returned.
    api.force("GET /images/*", {
      status: 404,
      body: { error: { message: "Image 'img_x' not found", type: "not_found_error", code: "not_found_error", param: null } },
    });
    const created: string[] = [];
    const result = await generateImage({
      model: provider().image(modelOn("image"), { onTaskCreated: (task) => void created.push(task.id) }),
      prompt: "a fox",
      n: 3,
      providerOptions: fast,
    });
    expect(posts("/images/generations")).toHaveLength(3);
    expect(created).toHaveLength(3);
    expect(result.images).toHaveLength(2);
    expect((result.providerMetadata.kunavo!.images as unknown[]).length).toBe(2);
    const lost = result.warnings.filter((w) => w.type === "other");
    expect(lost).toHaveLength(1);
    expect((lost[0] as { message: string }).message).toMatch(/^Image \d of 3 could not be made and is missing from the result: Image task img_/);
  });
});

describe("resolutionTier", () => {
  it("names a pixel size by its shorter side", () => {
    expect(resolutionTier("1280x720")).toBe("720p");
    expect(resolutionTier("720x1280")).toBe("720p");
    expect(resolutionTier("1920x1080")).toBe("1080p");
    expect(resolutionTier("854x480")).toBe("480p");
    expect(resolutionTier("3840x2160")).toBe("4k");
    expect(resolutionTier("1080p")).toBeNull();
    expect(resolutionTier("0x0")).toBeNull();
  });
});

describe("generateVideo", () => {
  const poll = { intervalMs: 5, timeoutMs: 5_000 };
  const download = async ({ url }: { url: URL }) => {
    downloads.push({ url: url.href, authorization: null });
    return { data: MP4, mediaType: "video/mp4" };
  };

  it("starts a task, lets the AI SDK poll it and returns the clip", async () => {
    const kunavo = provider();
    const model = perSecondVideo();
    const result = await generateVideo({
      model: kunavo.video(model),
      prompt: "a drone shot over a coastline",
      duration: 8,
      aspectRatio: "16:9",
      providerOptions: { kunavo: { resolution: "1080p" } },
      poll,
      download,
    });
    const start = posts("/videos")[0]!;
    expect(start.body).toEqual({
      model,
      prompt: "a drone shot over a coastline",
      duration: 8,
      aspect_ratio: "16:9",
      resolution: "1080p",
    });
    expect(Array.from(result.video.uint8Array)).toEqual(Array.from(MP4));
    expect(result.video.mediaType).toBe("video/mp4");
    const meta = result.providerMetadata.kunavo as Record<string, any>;
    expect(meta.taskId).toMatch(/^vid_/);
    expect(meta.videos[0]).toMatchObject({ taskId: meta.taskId, archived: true, durationSeconds: 8, resolution: "1080p" });
    // Nothing left over from the polls that found it unfinished.
    expect(meta).not.toHaveProperty("status");
    expect(meta).not.toHaveProperty("stalled");
    expect(meta.videos[0].url).toMatch(/^https:\/\/files\.kunavo\.com\/.+\.mp4$/);
    expect(downloads.map((d) => d.url)).toEqual([meta.videos[0].url]);
    expect(gets(`/videos/${meta.taskId}`).length).toBeGreaterThanOrEqual(2);
  });

  it("passes the AI SDK's Idempotency-Key on the start, and not on the polls", async () => {
    const kunavo = provider();
    await generateVideo({ model: kunavo.video(modelOn("video")), prompt: "a wave", poll, download });
    expect(posts("/videos")[0]!.headers["idempotency-key"]).toMatch(/^aisdk_vid_/);
    for (const g of gets("/videos/")) expect(g.headers).not.toHaveProperty("idempotency-key");
  });

  it("a start whose answer was lost is retried into the same task, not a second video", async () => {
    const kunavo = provider();
    // The first POST arrives and makes the task; its answer never comes
    // back. The retry carries the same key and is answered with that task.
    const before = api.tasks.size;
    api.force("POST /videos", { after: { drop: true } });
    const result = await generateVideo({
      model: kunavo.video(modelOn("video")),
      prompt: "a wave",
      poll,
      download,
      maxRetries: 2,
    });
    const starts = posts("/videos");
    expect(starts).toHaveLength(2);
    expect(starts[1]!.headers["idempotency-key"]).toBe(starts[0]!.headers["idempotency-key"]);
    // Two submits, one video.
    expect(api.tasks.size).toBe(before + 1);
    expect(result.videos).toHaveLength(1);
  });

  it("so is a start the API failed after making the task", async () => {
    const kunavo = provider();
    const before = api.tasks.size;
    api.force("POST /videos", {
      after: { status: 502, body: { error: { message: "Bad gateway", type: "upstream_error", code: "upstream_error", param: null } } },
    });
    const result = await generateVideo({ model: kunavo.video(modelOn("video")), prompt: "a wave", poll, download });
    expect(posts("/videos")).toHaveLength(2);
    expect(api.tasks.size).toBe(before + 1);
    expect(result.videos).toHaveLength(1);
  });

  it("a repeated start under one key is one task", async () => {
    const kunavo = provider();
    const model = kunavo.video(modelOn("video"));
    const options = {
      prompt: "a wave",
      n: 1,
      aspectRatio: undefined,
      resolution: undefined,
      duration: undefined,
      fps: undefined,
      seed: undefined,
      image: undefined,
      frameImages: undefined,
      inputReferences: undefined,
      generateAudio: undefined,
      providerOptions: {},
      headers: { "idempotency-key": "same-key-1" },
    } as const;
    const first = await model.doStart!(options);
    const second = await model.doStart!(options);
    expect(second.operation).toEqual(first.operation);
    expect(posts("/videos")).toHaveLength(2);
  });

  it("maps a pixel resolution to a tier's name and says that it did", async () => {
    const kunavo = provider();
    const result = await generateVideo({
      model: kunavo.video(modelOn("video")),
      prompt: "a wave",
      resolution: "1920x1080",
      fps: 30,
      seed: 1,
      generateAudio: true,
      aspectRatio: "adaptive",
      poll,
      download,
    });
    const body = posts("/videos")[0]!.body as Record<string, unknown>;
    expect(body.resolution).toBe("1080p");
    // A shape is sent as written; what a model does with it is the API's to say.
    expect(body.aspect_ratio).toBe("adaptive");
    expect(body).not.toHaveProperty("fps");
    const kinds = result.warnings.map((w) => ("feature" in w ? w.feature : w.type));
    expect(kinds).toEqual(expect.arrayContaining(["fps", "seed", "generateAudio", "other"]));
    expect(kinds).not.toContain("aspectRatio");
    const mapped = result.warnings.find((w) => w.type === "other") as { message: string };
    expect(mapped.message).toContain('resolution 1920x1080 was sent as the tier "1080p"');
  });

  it("sends a first and a last frame in that order, as frames", async () => {
    const kunavo = provider();
    await generateVideo({
      model: kunavo.video(modelOn("video")),
      prompt: "the door opens",
      frameImages: [
        { image: "https://example.com/last.png", frameType: "last_frame" },
        { image: "https://example.com/first.png", frameType: "first_frame" },
      ],
      poll,
      download,
    });
    // The first frame once, though the AI SDK hands it over twice.
    expect(posts("/videos")[0]!.body).toMatchObject({
      image_urls: ["https://example.com/first.png", "https://example.com/last.png"],
      image_mode: "frame",
    });
  });

  it("leaves out a last frame that has no first frame, and says so", async () => {
    const kunavo = provider();
    const result = await generateVideo({
      model: kunavo.video(modelOn("video")),
      prompt: "the door closes",
      frameImages: [{ image: "https://example.com/last.png", frameType: "last_frame" }],
      poll,
      download,
    });
    expect(posts("/videos")[0]!.body).not.toHaveProperty("image_urls");
    expect(result.warnings).toContainEqual({
      type: "unsupported",
      feature: "frameImages",
      details: "A last frame needs a first frame; it was not sent.",
    });
  });

  it("sends an image prompt as the first frame, inline when it is bytes", async () => {
    const kunavo = provider();
    await generateVideo({
      model: kunavo.video(modelOn("video")),
      prompt: { image: PNG, text: "the cat walks away" },
      poll,
      download,
    });
    const body = posts("/videos")[0]!.body as { image_urls: string[]; image_mode: string; prompt: string };
    expect(body.prompt).toBe("the cat walks away");
    expect(body.image_mode).toBe("frame");
    expect(body.image_urls).toEqual([`data:image/png;base64,${Buffer.from(PNG).toString("base64")}`]);
  });

  it("sends reference images as references", async () => {
    const kunavo = provider();
    await generateVideo({
      model: kunavo.video(modelOn("video")),
      prompt: "in the style of these",
      inputReferences: ["https://example.com/a.png", "https://example.com/b.png"],
      poll,
      download,
    });
    expect(posts("/videos")[0]!.body).toMatchObject({
      image_urls: ["https://example.com/a.png", "https://example.com/b.png"],
      image_mode: "reference",
    });
  });

  it("a failed task ends the call with the API's reason", async () => {
    const kunavo = provider();
    const err = (await failure(
      generateVideo({ model: kunavo.video(modelOn("video")), prompt: "a wave [fail]", poll, download })
    )) as Error;
    expect(err.message).toMatch(/Video task vid_\w+ failed: Video generation failed\. A failed task is not charged\./);
    expect(posts("/videos")).toHaveLength(1);
  });

  it("a clip length the model does not take is refused by the API, once", async () => {
    const kunavo = provider();
    const model = perSecondVideo();
    const err = (await failure(
      generateVideo({ model: kunavo.video(model), prompt: "a wave", duration: 99, poll, download })
    )) as APICallError;
    expect(err.statusCode).toBe(400);
    expect(err.message).toContain("'duration' must be a whole number of seconds");
    expect(posts("/videos")).toHaveLength(1);
  });

  it("hands an https webhook to the API and reads the task once it has fired", async () => {
    const kunavo = provider();
    api.pollsBeforeDone = 0;
    let fire!: () => void;
    const received = new Promise<{ headers: Record<string, string>; body: null }>((resolve) => {
      fire = () => resolve({ headers: {}, body: null });
    });
    const pending = generateVideo({
      model: kunavo.video(modelOn("video")),
      prompt: "a wave",
      webhook: async () => ({ url: "https://hooks.example.com/kunavo", received }),
      poll: { timeoutMs: 5_000 },
      download,
    });
    // The start goes out with the URL; nothing is polled until the webhook fires.
    await expect.poll(() => posts("/videos").length).toBe(1);
    expect(posts("/videos")[0]!.body).toMatchObject({ webhook_url: "https://hooks.example.com/kunavo" });
    expect(gets("/videos/")).toHaveLength(0);
    fire();
    const result = await pending;
    expect(result.videos).toHaveLength(1);
    expect(gets("/videos/")).toHaveLength(1);
  });

  it("status checks that fail for a moment do not end the call while the clip is being made", async () => {
    const kunavo = provider();
    const bad = (status: number) => ({
      status,
      body: { error: { message: "Upstream provider error", type: "upstream_error", code: "upstream_error", param: null } },
    });
    // More failures in a row than the AI SDK retries a status check.
    api.force("GET /videos/*", bad(502), bad(502), bad(503), { drop: true }, bad(429));
    const created: string[] = [];
    const result = await generateVideo({
      model: kunavo.video(modelOn("video"), { onTaskCreated: (task) => void created.push(task.id) }),
      prompt: "a wave",
      poll,
      download,
      maxRetries: 0,
    });
    expect(result.videos).toHaveLength(1);
    expect(posts("/videos")).toHaveLength(1);
    expect(created).toEqual([(result.providerMetadata.kunavo as { taskId: string }).taskId]);
  });

  it("a status check the API answers with a refusal does end it", async () => {
    const kunavo = provider();
    api.force("GET /videos/*", {
      status: 404,
      body: { error: { message: "Video 'vid_x' not found", type: "not_found_error", code: "not_found_error", param: null } },
    });
    const err = (await failure(
      generateVideo({ model: kunavo.video(modelOn("video")), prompt: "a wave", poll, download })
    )) as APICallError;
    expect(err.statusCode).toBe(404);
    expect(posts("/videos")).toHaveLength(1);
  });

  it("refuses a non-https webhook on a start made directly, before anything is submitted", async () => {
    const model = provider().video(modelOn("video"));
    const err = (await failure(
      model.doStart!({
        prompt: "a wave",
        n: 1,
        aspectRatio: undefined,
        resolution: undefined,
        duration: undefined,
        fps: undefined,
        seed: undefined,
        image: undefined,
        frameImages: undefined,
        inputReferences: undefined,
        generateAudio: undefined,
        providerOptions: {},
        webhookUrl: "http://localhost:3000/hook",
      })
    )) as Error;
    expect(err.message).toContain("Kunavo delivers webhooks to https URLs only");
    expect(posts("/videos")).toHaveLength(0);
  });

  it("in the webhook flow, a status read that fails is left for the SDK to ask again", async () => {
    const kunavo = provider();
    api.pollsBeforeDone = 0;
    let fire!: () => void;
    const received = new Promise<{ headers: Record<string, string>; body: null }>((resolve) => {
      fire = () => resolve({ headers: {}, body: null });
    });
    const pending = generateVideo({
      model: kunavo.video(modelOn("video")),
      prompt: "a wave",
      webhook: async () => ({ url: "https://hooks.example.com/kunavo", received }),
      poll: { timeoutMs: 5_000 },
      download,
    });
    await expect.poll(() => posts("/videos").length).toBe(1);
    // The one question the SDK asks after the event is answered 502. Called
    // "still pending", it would end the call; passed on, it is asked again.
    api.force("GET /videos/*", bad502);
    fire();
    const result = await pending;
    expect(result.videos).toHaveLength(1);
    expect(gets("/videos/")).toHaveLength(2);
    expect(posts("/videos")).toHaveLength(1);
  });

  it("refuses a webhook that is not https before anything is sent, as the API would", async () => {
    const kunavo = provider();
    const err = (await failure(
      generateVideo({
        model: kunavo.video(modelOn("video")),
        prompt: "a wave",
        webhook: async () => ({ url: "http://localhost:3000/hook", received: new Promise(() => {}) }),
        download,
      })
    )) as Error;
    expect(err.message).toContain("Kunavo delivers webhooks to https URLs only");
    expect(posts("/videos")).toHaveLength(0);
  });

  it("passes on the API's 400 for an https webhook it cannot send to, and nothing is made", async () => {
    // A user name and a password in the URL: fetch refuses to send to such a
    // URL, so the API refuses the start (readWebhookUrl) before it holds
    // anything, and the refusal is not retried.
    const kunavo = provider();
    const before = api.tasks.size;
    const err = (await failure(
      generateVideo({
        model: kunavo.video(modelOn("video")),
        prompt: "a wave",
        webhook: async () => ({ url: "https://user:secret@hooks.example.com/kunavo", received: new Promise(() => {}) }),
        download,
      })
    )) as APICallError;
    expect(APICallError.isInstance(err)).toBe(true);
    expect(err.statusCode).toBe(400);
    expect(err.message).toContain("'webhook_url' must be an https URL without a user name or password");
    expect(err.message).not.toContain("secret");
    expect(posts("/videos")).toHaveLength(1);
    expect(api.tasks.size).toBe(before);
  });
});

describe("generateVideo: several videos in one call", () => {
  const poll = { intervalMs: 5, timeoutMs: 5_000 };
  const download = async () => ({ data: MP4, mediaType: "video/mp4" });
  /** The options of a start made by hand, as the AI SDK passes them. */
  const startOptions = (extra: Record<string, unknown> = {}) =>
    ({
      prompt: "a wave",
      n: 1,
      aspectRatio: undefined,
      resolution: undefined,
      duration: undefined,
      fps: undefined,
      seed: undefined,
      image: undefined,
      frameImages: undefined,
      inputReferences: undefined,
      generateAudio: undefined,
      providerOptions: {},
      ...extra,
    }) as never;
  const failedForEver = (id: string) =>
    Array.from({ length: 40 }, () => ({
      status: 200,
      body: {
        id,
        object: "video",
        status: "failed",
        model: "x",
        output: null,
        error: { code: "task_failed", message: "Video generation failed" },
      },
    }));

  it("are one operation of several tasks, each under a key of its own", async () => {
    const kunavo = provider();
    const model = kunavo.video(modelOn("video"));
    expect(model.maxVideosPerCall).toBe(Number.MAX_SAFE_INTEGER);
    const before = api.tasks.size;
    const result = await generateVideo({ model, prompt: "a wave", n: 3, poll, download });
    expect(result.videos).toHaveLength(3);
    expect(api.tasks.size).toBe(before + 3);
    const keys = posts("/videos").map((r) => r.headers["idempotency-key"]!);
    expect(keys).toHaveLength(3);
    const base = keys[0]!.replace(/:\d$/, "");
    expect(base).toMatch(/^aisdk_vid_/);
    expect([...keys].sort()).toEqual([`${base}:1`, `${base}:2`, `${base}:3`]);
    const meta = result.providerMetadata.kunavo as { taskIds: string[]; videos: Array<{ taskId: string }> };
    expect(meta.taskIds).toHaveLength(3);
    expect(meta.videos.map((v) => v.taskId).sort()).toEqual([...meta.taskIds].sort());
  });

  it("one of them failing does not throw the other clips away", async () => {
    const kunavo = provider();
    const created: string[] = [];
    const result = await generateVideo({
      model: kunavo.video(modelOn("video"), {
        onTaskCreated: (task) => {
          created.push(task.id);
          // The first one made fails; the other goes its way.
          if (created.length === 1) api.force(`GET /videos/${task.id}`, ...failedForEver(task.id));
        },
      }),
      prompt: "a wave",
      n: 2,
      poll,
      download,
    });
    expect(created).toHaveLength(2);
    expect(result.videos).toHaveLength(1);
    const meta = result.providerMetadata.kunavo as {
      videos: Array<{ taskId: string }>;
      failed: Array<{ taskId: string; message: string }>;
    };
    expect(meta.videos.map((v) => v.taskId)).toEqual([created[1]]);
    expect(meta.failed).toEqual([
      { taskId: created[0], message: `Video task ${created[0]} failed: Video generation failed. A failed task is not charged.` },
    ]);
    expect(result.warnings).toContainEqual({
      type: "other",
      message: `Video task ${created[0]} failed: Video generation failed. A failed task is not charged. It is missing from the result.`,
    });
  });

  it("all of them failing is an error that says so of each", async () => {
    const kunavo = provider();
    const err = (await failure(
      generateVideo({ model: kunavo.video(modelOn("video")), prompt: "a wave [fail]", n: 2, poll, download })
    )) as Error;
    expect(err.message.match(/Video task vid_\w+ failed: Video generation failed\./g)).toHaveLength(2);
    expect(posts("/videos")).toHaveLength(2);
  });

  it("one the API refuses to start is left out with a warning, and the rest are made", async () => {
    api.force("POST /videos", {
      status: 400,
      body: { error: { message: "'prompt' was refused", type: "invalid_request_error", code: null, param: "prompt" } },
    });
    const result = await generateVideo({
      model: provider().video(modelOn("video")),
      prompt: "a wave",
      n: 2,
      poll,
      download,
    });
    expect(result.videos).toHaveLength(1);
    const refused = result.warnings.filter((w) => w.type === "other") as Array<{ message: string }>;
    expect(refused).toHaveLength(1);
    expect(refused[0]!.message).toMatch(/^Video \d of 2 was refused and is missing from the result: 'prompt' was refused/);
  });

  it("a start that half arrived is sent again whole, and makes each video once", async () => {
    // One of the two submits makes its task and answers 502. The AI SDK
    // sends the start again: both keys are known by then, or made now.
    const before = api.tasks.size;
    api.force("POST /videos", { after: bad502 });
    const told: string[] = [];
    const result = await generateVideo({
      model: provider().video(modelOn("video"), { onTaskCreated: (task) => void told.push(task.id) }),
      prompt: "a wave",
      n: 2,
      poll,
      download,
    });
    expect(result.videos).toHaveLength(2);
    expect(posts("/videos")).toHaveLength(4);
    expect(api.tasks.size).toBe(before + 2);
    // Each task was told of once, though one start found it a second time.
    expect([...told].sort()).toEqual([...new Set(told)].sort());
    expect(told).toHaveLength(2);
  });

  it("a start that never gets its answer leaves the caller the key to find the video with", async () => {
    // Three tries, each one received and each answered 502. The AI SDK gives
    // up; the video exists. What it throws has to say so and how to find it.
    const before = api.tasks.size;
    api.force("POST /videos", { after: bad502 }, { after: bad502 }, { after: bad502 });
    const err = (await failure(
      generateVideo({ model: provider().video(modelOn("video")), prompt: "a wave", poll, download })
    )) as Error;
    expect(api.tasks.size).toBe(before + 1);
    const key = posts("/videos")[0]!.headers["idempotency-key"]!;
    expect(posts("/videos").map((r) => r.headers["idempotency-key"])).toEqual([key, key, key]);
    expect(err.message).toContain("It is not known whether the video was started");
    expect(err.message).toContain(`The start carried the Idempotency-Key "${key}"`);

    // And with no retries, a start whose answer was lost.
    api.reset();
    api.force("POST /videos", { after: { drop: true } });
    const lost = (await failure(
      generateVideo({ model: provider().video(modelOn("video")), prompt: "a wave", poll, download, maxRetries: 0 })
    )) as APICallError;
    const lostKey = posts("/videos")[0]!.headers["idempotency-key"]!;
    expect(lost.message).toContain("It is not known whether the video was started");
    expect(lost.message).toContain(lostKey);
    expect((lost.data as { idempotencyKey: string }).idempotencyKey).toBe(lostKey);
  });

  it("a start answered 409, its key being in use by another start, is sent again under the key", async () => {
    // Another request under the key may still make the video: not a refusal
    // that made nothing, so not a video left out with a warning.
    const before = api.tasks.size;
    api.force("POST /videos", {
      status: 409,
      headers: { "retry-after": "60" },
      body: {
        error: {
          message: "Another request with this Idempotency-Key is still being submitted. Send this one again in a minute: it is answered with that request's task.",
          type: "invalid_request_error",
          code: "idempotency_key_in_use",
          param: null,
        },
      },
    });
    const result = await generateVideo({ model: provider().video(modelOn("video")), prompt: "a wave", n: 2, poll, download });
    expect(result.videos).toHaveLength(2);
    expect(result.warnings).toEqual([]);
    expect(posts("/videos")).toHaveLength(4);
    expect(api.tasks.size).toBe(before + 2);
  });

  it("an answer that is no task is asked for again under the key, and is one video", async () => {
    const before = api.tasks.size;
    api.force("POST /videos", { after: { status: 200, body: { ok: true } } });
    const result = await generateVideo({ model: provider().video(modelOn("video")), prompt: "a wave", poll, download });
    expect(result.videos).toHaveLength(1);
    expect(posts("/videos")).toHaveLength(2);
    expect(api.tasks.size).toBe(before + 1);
  });

  it("tells of each task when its own start is answered, not when the slowest one is", async () => {
    // One of the two starts takes 400 ms to be answered.
    api.force("POST /videos", { delayMs: 400 });
    const toldAt: number[] = [];
    const started = Date.now();
    await generateVideo({
      model: provider().video(modelOn("video"), { onTaskCreated: () => void toldAt.push(Date.now() - started) }),
      prompt: "a wave",
      n: 2,
      poll,
      download,
    });
    expect(toldAt).toHaveLength(2);
    expect(Math.min(...toldAt)).toBeLessThan(300);
    expect(Math.max(...toldAt)).toBeGreaterThanOrEqual(390);
  });

  it("an abort while starts are on their way names the tasks made and the keys of the rest", async () => {
    const before = api.tasks.size;
    // Three starts; two of them are slow to be answered.
    api.force("POST /videos", { delayMs: 300 }, { delayMs: 300 });
    const controller = new AbortController();
    const model = provider().video(modelOn("video"));
    const pending = failure(
      model.doStart!(startOptions({ n: 3, headers: { "idempotency-key": "abort-start" }, abortSignal: controller.signal }))
    );
    await expect.poll(() => api.tasks.size).toBe(before + 1);
    controller.abort();
    const err = (await pending) as Error & { taskIds: string[]; unansweredSubmits: number; idempotencyKeys: string[] };
    expect(err.name).toBe("AbortError");
    expect(err.taskIds).toHaveLength(1);
    expect(err.unansweredSubmits).toBe(2);
    expect(err.idempotencyKeys).toHaveLength(2);
    for (const k of err.idempotencyKeys) expect(k).toMatch(/^abort-start:[123]$/);
    expect(err.message).toContain("2 video submits were on their way and had not been answered");
    // They did arrive: three tasks in all, two of them named only by their keys.
    await expect.poll(() => api.tasks.size).toBe(before + 3);
  });

  it("when the SDK gives a start up, the error names the tasks that were made", async () => {
    api.force("POST /videos", { after: bad502 });
    const err = (await failure(
      generateVideo({ model: provider().video(modelOn("video")), prompt: "a wave", n: 2, poll, download, maxRetries: 0 })
    )) as Error;
    const made = [...api.tasks.keys()].slice(-2);
    expect(posts("/videos")).toHaveLength(2);
    expect(err.message).toContain("Created before that, and charged if they complete:");
    // The one whose submit was answered is named; the other exists too, and
    // is found by the same start sent again.
    expect(made.some((id) => err.message.includes(id))).toBe(true);
  });

  it("with a webhook, more than one is refused before anything is started", async () => {
    const model = provider().video(modelOn("video"));
    const err = (await failure(
      model.doStart!(startOptions({ n: 2, webhookUrl: "https://hooks.example.com/kunavo" }))
    )) as Error;
    expect(UnsupportedFunctionalityError.isInstance(err)).toBe(true);
    expect(err.message).toContain("With a webhook, ask for one video in a call: 2 were asked for");
    expect(posts("/videos")).toHaveLength(0);
  });

  it("a key too long for the API to take is refused here, before anything is sent", async () => {
    const model = provider().video(modelOn("video"));
    const long = (await failure(
      model.doStart!(startOptions({ headers: { "idempotency-key": "k".repeat(129) } }))
    )) as Error;
    expect(long.message).toContain("at most 128 characters and refuses a longer one");
    // 127 fits one video, and not three: each is given a number after it.
    const fits = await model.doStart!(startOptions({ headers: { "Idempotency-Key": "k".repeat(127) } }));
    expect((fits.operation as { ids: string[] }).ids).toHaveLength(1);
    const three = (await failure(
      model.doStart!(startOptions({ n: 3, headers: { "idempotency-key": "k".repeat(127) } }))
    )) as Error;
    expect(three.message).toContain("for 3 videos the key is given a number after it");
    expect(posts("/videos")).toHaveLength(1);
  });

  it("without a key, a start whose outcome is not known is not left for the SDK to send again", async () => {
    // An AI SDK before 7.0.56 sends no key; so does a start made by hand.
    const model = provider().video(modelOn("video"));
    api.force("POST /videos", { after: bad502 });
    const err = (await failure(model.doStart!(startOptions()))) as APICallError;
    expect(APICallError.isInstance(err)).toBe(true);
    expect(err.isRetryable).toBe(false);
    expect(err.statusCode).toBe(502);
    expect(err.message).toContain("it is not known whether the task was created");
    expect(posts("/videos")).toHaveLength(1);
    // A refusal is still a refusal, and says what the API said.
    api.force("POST /videos", {
      status: 429,
      headers: { "retry-after": "0.02" },
      body: { error: { message: "Too many requests", type: "rate_limit_error", code: "rate_limit_error", param: null } },
    });
    const started = await model.doStart!(startOptions());
    expect((started.operation as { ids: string[] }).ids[0]).toMatch(/^vid_/);
  });

  it("a status read by hand takes an id as an older start returned it", async () => {
    const model = provider().video(modelOn("video"));
    const started = await model.doStart!(startOptions({ headers: { "idempotency-key": "by-hand-1" } }));
    const id = (started.operation as { ids: string[] }).ids[0]!;
    for (const operation of [{ id }, id, { ids: [id] }]) {
      const status = await model.doStatus!({ operation });
      expect(["pending", "completed"]).toContain(status.status);
    }
    await expect(model.doStatus!({ operation: { ids: [] } })).rejects.toThrow(/Not a Kunavo video operation/);
    await expect(model.doStatus!({ operation: { ids: [id, 7] } as never })).rejects.toThrow(/Not a Kunavo video operation/);
  });

  it("the caller's abort while the clips are made names the tasks that go on", async () => {
    api.pollsBeforeDone = 10_000;
    const controller = new AbortController();
    const pending = failure(
      generateVideo({
        model: provider().video(modelOn("video")),
        prompt: "a wave",
        n: 2,
        poll: { intervalMs: 20, timeoutMs: 5_000 },
        download,
        abortSignal: controller.signal,
      })
    );
    await expect.poll(() => gets("/videos/").length).toBeGreaterThanOrEqual(2);
    controller.abort();
    const err = (await pending) as Error;
    // Most of a wait is the AI SDK's own pause between two questions, and an
    // abort that lands there is the SDK's error, which names no task: that
    // is what onTaskCreated is for.
    expect(err.name).toBe("AbortError");
    expect(posts("/videos")).toHaveLength(2);
  });

  it("an abort that lands on a status read names the tasks, which go on", async () => {
    const model = provider().video(modelOn("video"));
    const started = await model.doStart!(startOptions({ n: 2, headers: { "idempotency-key": "abort-read" } }));
    const ids = (started.operation as { ids: string[] }).ids;
    const controller = new AbortController();
    controller.abort();
    const err = (await failure(
      model.doStatus!({ operation: started.operation, abortSignal: controller.signal })
    )) as Error & { taskIds: string[] };
    expect(err.name).toBe("AbortError");
    expect(err.taskIds).toEqual(ids);
    expect(err.message).toContain(`video tasks ${ids.join(", ")} were created`);
    expect(err.message).toContain(`GET ${api.url}/videos/${ids[0]}`);
  });
});

describe("generateVideo: what a model does not take is the API's to refuse", () => {
  const poll = { intervalMs: 5, timeoutMs: 5_000 };
  const download = async () => ({ data: MP4, mediaType: "video/mp4" });

  it("frames or references the model does not take are sent, refused with a 400 that names the field, and passed on", async () => {
    const kunavo = provider();
    const first = "https://example.com/first.png";
    const cases: Array<[string, Record<string, unknown>, string]> = [
      [
        modelWith("video", [], ["image-to-video", "reference-image"]),
        { prompt: { image: first, text: "x" } },
        "makes a clip from the prompt alone and takes no image.",
      ],
      [
        oneFrameOnly().id,
        {
          prompt: "x",
          frameImages: [
            { image: first, frameType: "first_frame" },
            { image: "https://example.com/last.png", frameType: "last_frame" },
          ],
        },
        "takes one image, as the first frame, and this request has 2.",
      ],
      [
        modelWith("video", ["image-to-video"], ["reference-image"]),
        { prompt: "x", inputReferences: ["https://example.com/a.png"] },
        "does not take reference images.",
      ],
    ];
    for (const [model, options, said] of cases) {
      const err = (await failure(
        generateVideo({ model: kunavo.video(model), poll, download, ...options } as never)
      )) as APICallError;
      expect(APICallError.isInstance(err), model).toBe(true);
      expect(err.statusCode, model).toBe(400);
      expect(err.message, model).toContain(`${model} ${said}`);
    }
    expect(posts("/videos")).toHaveLength(cases.length);
    expect(gets("/models")).toHaveLength(0);
  });

  it("more references than the model takes are the API's to refuse as well", async () => {
    const entry = api.models.find(
      (m) => m.kunavo.endpoint === "video" && capsOf(m).includes("reference-image") && m.kunavo.max_reference_images
    )!;
    const most = entry.kunavo.max_reference_images!;
    const err = (await failure(
      generateVideo({
        model: provider().video(entry.id),
        prompt: "x",
        inputReferences: Array.from({ length: most + 1 }, (_, i) => `https://example.com/${i}.png`),
        poll,
        download,
      })
    )) as APICallError;
    expect(err.statusCode).toBe(400);
    expect(err.message).toBe(`${entry.id} takes at most ${most} reference images, and this request has ${most + 1}.`);
  });
});

describe("a keyed submit the API answers made nothing (503, and an old gateway's 504)", () => {
  const poll = { intervalMs: 5, timeoutMs: 5_000 };
  const download = async () => ({ data: MP4, mediaType: "video/mp4" });
  type Answer =
    | (typeof KEYED_ANSWERS)[keyof typeof KEYED_ANSWERS]
    | (typeof OLD_GATEWAY_ANSWERS)[keyof typeof OLD_GATEWAY_ANSWERS];
  /** As the API answers it, with a wait the tests can afford. */
  const soon = (answer: Answer) => ({
    ...answer,
    headers: { "retry-after": "0.02" },
  });

  it("an image submit is sent again under its key, and one that gets the same answer every time says that nothing was made", async () => {
    const before = api.tasks.size;
    api.force(
      "POST /images/generations",
      soon(KEYED_ANSWERS.providerStalled),
      soon(OLD_GATEWAY_ANSWERS.noSlot),
      soon(KEYED_ANSWERS.providerStalled)
    );
    const err = (await failure(
      generateImage({ model: provider().image(modelOn("image")), prompt: "a fox", providerOptions: fast, maxRetries: 0 })
    )) as APICallError;
    const sent = posts("/images/generations");
    expect(sent).toHaveLength(3);
    expect(new Set(sent.map((r) => r.headers["idempotency-key"])).size).toBe(1);
    expect(err.statusCode).toBe(503);
    expect(err.isRetryable).toBe(false);
    expect(err.message).toContain("was sent 3 times under the Idempotency-Key");
    expect(err.message).toContain("its last try was answered 503: The provider has not been confirming tasks in time");
    expect(err.message).toContain("None of those tries made or charged anything.");
    expect(err.message).not.toContain("not known");
    expect(api.tasks.size).toBe(before);

    // An old gateway's 504 once, then the image: one task.
    api.force("POST /images/generations", OLD_GATEWAY_ANSWERS.upstreamTimeout);
    const result = await generateImage({ model: provider().image(modelOn("image")), prompt: "a fox", providerOptions: fast });
    expect(result.images).toHaveLength(1);
    expect(api.tasks.size).toBe(before + 1);
  });

  it("a video start answered an old gateway's 504 says that it made nothing, and is left to the SDK to send again under its key", async () => {
    api.force("POST /videos", OLD_GATEWAY_ANSWERS.upstreamTimeout);
    const err = (await failure(
      generateVideo({ model: provider().video(modelOn("video")), prompt: "a wave", poll, download, maxRetries: 0 })
    )) as APICallError;
    expect(err.statusCode).toBe(504);
    expect(err.isRetryable).toBe(true);
    expect(err.message).toContain("This start made nothing and charged nothing.");
    expect(err.message).not.toContain("not known");
    expect(err.message).toContain("The start carried the Idempotency-Key");

    // With the SDK's retry, the start is sent again under the same key and made once.
    api.force("POST /videos", OLD_GATEWAY_ANSWERS.upstreamTimeout);
    const result = await generateVideo({ model: provider().video(modelOn("video")), prompt: "a wave", poll, download });
    expect(result.videos).toHaveLength(1);
    const starts = posts("/videos").slice(-2);
    expect(starts[0]!.headers["idempotency-key"]).toBe(starts[1]!.headers["idempotency-key"]);
  });

  it("so does a video start answered 503 while the provider is not confirming tasks", async () => {
    api.force("POST /videos", KEYED_ANSWERS.providerStalled);
    const err = (await failure(
      generateVideo({ model: provider().video(modelOn("video")), prompt: "a wave", poll, download, maxRetries: 0 })
    )) as APICallError;
    expect(err.statusCode).toBe(503);
    expect(err.isRetryable).toBe(true);
    expect(err.message).toContain("The provider has not been confirming tasks in time");
    expect(err.message).toContain("This start made nothing and charged nothing.");
    expect(err.message).not.toContain("not known");
  });
});

describe("one key, three kinds of model", () => {
  it("serves text, an image and a clip from the same provider", async () => {
    const kunavo = provider();
    const { text } = await generateText({ model: kunavo(modelOn("chat")), prompt: "hi" });
    const { image } = await generateImage({ model: kunavo.image(modelOn("image")), prompt: "a fox", providerOptions: fast });
    const { video } = await generateVideo({
      model: kunavo.video(modelOn("video")),
      prompt: "a wave",
      poll: { intervalMs: 5 },
      download: async () => ({ data: MP4, mediaType: "video/mp4" }),
    });
    expect(text).toBe("echo: hi");
    expect(image.uint8Array.length).toBe(PNG.length);
    expect(video.uint8Array.length).toBe(MP4.length);
    const keys = new Set(api.requests.map((r) => r.headers.authorization));
    expect([...keys]).toEqual([`Bearer ${KEYS.rich}`]);
  });
});

import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { VERSION } from "../src/index.js";
import { KEYS, startStandIn, type StandIn } from "./stand-in.js";

/**
 * The README's code, run. Each ```ts block is type-checked as it is printed,
 * and then executed against the stand-in. The one change made to run it is
 * where the provider comes from: the README's `kunavo` reads the key from the
 * environment and calls production, and here it is built for the stand-in.
 */

const root = fileURLToPath(new URL("..", import.meta.url));
const readme = readFileSync(path.join(root, "README.md"), "utf8");
const pkg = JSON.parse(readFileSync(path.join(root, "package.json"), "utf8"));
const samplesDir = path.join(root, "test", ".samples");

const samples = [...readme.matchAll(/```ts\n([\s\S]*?)\n```/g)].map((m) => m[1]!);

const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4, 5, 6, 7, 8]);
const MP4 = new Uint8Array([0, 0, 0, 0x18, 0x66, 0x74, 0x79, 0x70, 0x69, 0x73, 0x6f, 0x6d, 9, 9, 9, 9]);

let api: StandIn;
const printed: string[] = [];
const cwd = process.cwd();

beforeAll(async () => {
  api = await startStandIn();
  // A task is done on its first poll.
  api.pollsBeforeDone = 0;
  rmSync(samplesDir, { recursive: true, force: true });
  mkdirSync(samplesDir, { recursive: true });
  writeFileSync(path.join(samplesDir, "cat.png"), PNG);
  samples.forEach((code, i) => writeFileSync(path.join(samplesDir, `sample-${i}.ts`), `${code}\n`));
  writeFileSync(
    path.join(samplesDir, "tsconfig.json"),
    JSON.stringify({
      compilerOptions: {
        target: "ES2022",
        lib: ["ES2023", "DOM"],
        module: "ESNext",
        moduleResolution: "Bundler",
        strict: true,
        skipLibCheck: true,
        noEmit: true,
        types: ["node"],
        typeRoots: [path.join(root, "node_modules", "@types")],
        baseUrl: root,
        paths: { "kunavo-ai-sdk-provider": ["src/index.ts"] },
      },
      include: ["sample-*.ts"],
    })
  );

  // Result files live on a host the stand-in only names. The samples and the
  // AI SDK's own download both go through the global fetch.
  const realFetch = globalThis.fetch;
  vi.stubGlobal("fetch", async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === "string" || input instanceof URL ? input : input.url);
    if (url.hostname === "files.kunavo.com") {
      const video = url.pathname.endsWith(".mp4");
      return new Response(video ? MP4 : PNG, { headers: { "content-type": video ? "video/mp4" : "image/png" } });
    }
    return realFetch(input, init);
  });
  vi.spyOn(console, "log").mockImplementation((...args: unknown[]) => {
    printed.push(args.map((a) => (typeof a === "string" ? a : JSON.stringify(a))).join(" "));
  });
  vi.spyOn(process.stdout, "write").mockImplementation(((chunk: unknown) => {
    printed.push(String(chunk));
    return true;
  }) as typeof process.stdout.write);
  process.chdir(samplesDir);
});

afterAll(async () => {
  process.chdir(cwd);
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  await api.close();
  rmSync(samplesDir, { recursive: true, force: true });
});

afterEach(() => {
  printed.length = 0;
  api.requests.length = 0;
});

/**
 * Run sample `i` with its provider pointed at the stand-in.
 *
 * `giveDownload` is for the one sample that leaves the clip's download to the
 * AI SDK: the SDK fetches https://files.kunavo.com itself, over a connection
 * no test can stand in for, so that sample is run with the download handed to
 * it. Everything else in it runs as printed. `edit` is for a sample run a
 * second time with one line changed, as its reader would run it.
 */
async function run(i: number, opts: { giveDownload?: boolean; edit?: (code: string) => string } = {}): Promise<string> {
  const code = opts.edit ? opts.edit(samples[i]!) : samples[i]!;
  const viaDefault = 'import { kunavo } from "kunavo-ai-sdk-provider";';
  let body = code.includes(viaDefault)
    ? code.replace(
        viaDefault,
        'import { createKunavo } from "kunavo-ai-sdk-provider";\n' +
          `const kunavo = createKunavo({ apiKey: ${JSON.stringify(KEYS.rich)}, baseURL: ${JSON.stringify(api.url)} });`
      )
    : code;
  if (opts.giveDownload) {
    const call = "await generateVideo({";
    if (!body.includes(call)) throw new Error("no generateVideo call to give a download to");
    body = body.replace(
      call,
      `${call}\n  download: async () => ({ data: new Uint8Array(${JSON.stringify(Array.from(MP4))}), mediaType: "video/mp4" }),`
    );
  }
  // A file of its own for an edited run: a module is imported once per path.
  const file = path.join(samplesDir, `run-${i}${opts.edit ? "-edited" : ""}.ts`);
  writeFileSync(file, `${body}\n`);
  await import(/* @vite-ignore */ `${pathToFileURL(file).href}?t=${Date.now()}`);
  return printed.join("\n");
}

const indexOf = (needle: string) => {
  const i = samples.findIndex((s) => s.includes(needle));
  if (i < 0) throw new Error(`no sample with ${needle}`);
  return i;
};

describe("the README's samples", () => {
  it("are all found, and all import the package by its published name", () => {
    expect(samples).toHaveLength(13);
    for (const s of samples) expect(s).toContain(`from "${pkg.name}"`);
  });

  it("type-check as printed", async () => {
    const tsc = path.join(root, "node_modules", "typescript", "bin", "tsc");
    const out = await new Promise<{ status: number | null; text: string }>((resolve) => {
      const child = spawn(process.execPath, [tsc, "-p", path.join(samplesDir, "tsconfig.json")], { cwd: root });
      let text = "";
      child.stdout.on("data", (c: Buffer) => (text += c.toString("utf8")));
      child.stderr.on("data", (c: Buffer) => (text += c.toString("utf8")));
      child.on("close", (status) => resolve({ status, text }));
    });
    expect(out.text).toBe("");
    expect(out.status).toBe(0);
  }, 120_000);

  it("generateText", async () => {
    const out = await run(indexOf("const { text, usage } = await generateText"));
    expect(out).toContain("echo: Why is the sky blue? (system: Be brief.)");
    expect(out).toContain("inputTokens");
  });

  it("streamText", async () => {
    const out = await run(indexOf("streamText({"));
    expect(printed.length).toBeGreaterThan(2);
    expect(out.replace(/\n/g, "")).toContain("echo: Count to three, slowly.");
    expect(out).toContain("outputTokens");
  });

  it("tools", async () => {
    // The stand-in calls a tool when the prompt has "[tool]"; the sample's
    // prompt is a plain question, so here it only has to send its tool.
    await run(indexOf("const { toolCalls } = await generateText"));
    const body = api.requests.at(-1)!.body as { tools: Array<{ function: { name: string } }> };
    expect(body.tools[0]!.function.name).toBe("weather");
  });

  it("structured output", async () => {
    api.force("POST /chat/completions", {
      status: 200,
      body: {
        id: "chatcmpl-readme",
        object: "chat.completion",
        created: 1,
        model: "x",
        choices: [{ index: 0, message: { role: "assistant", content: '{"city":"Kyiv","celsius":7}' }, finish_reason: "stop" }],
        usage: { prompt_tokens: 9, completion_tokens: 8, total_tokens: 17 },
      },
    });
    const out = await run(indexOf("Output.object({"));
    expect(JSON.parse(out)).toEqual({ city: "Kyiv", celsius: 7 });
    const sent = api.requests.at(-1)!.body as { response_format: { type: string } };
    expect(sent.response_format.type).toBe("json_schema");
  });

  it("generateImage, and where the copy is kept", async () => {
    const out = await run(indexOf('aspectRatio: "16:9",\n});\n\n// image.uint8Array'));
    expect(out).toMatch(/^https:\/\/files\.kunavo\.com\/.+\.png$/);
    expect(api.requests.find((r) => r.path === "/v1/images/generations")!.body).toMatchObject({ size: "16:9" });
  });

  it("generateImage, told of its task as soon as there is one", async () => {
    const out = await run(indexOf("onTaskCreated: (task) => taskIds.push(task.id)"));
    expect(out).toMatch(/^\["img_[0-9a-f]+"\] image\/png$/);
    const id = JSON.parse(out.split(" ")[0]!)[0] as string;
    expect(api.tasks.has(id)).toBe(true);
  });

  it("generateImage under a key of the caller's own, which the same call sent again is answered under", async () => {
    const i = indexOf('headers: { "Idempotency-Key": key }');
    const out = await run(i);
    const [key, mediaType] = out.split(" ");
    expect(mediaType).toBe("image/png");
    const submits = () => api.requests.filter((r) => r.path === "/v1/images/generations");
    expect(submits().map((r) => r.headers["idempotency-key"])).toEqual([key]);
    const before = api.tasks.size;
    // The same call under the same key: the sample with that key in place of
    // a new one is answered with the image the first run made.
    printed.length = 0;
    const kept = (code: string) => {
      const edited = code.replace("const key = randomUUID();", `const key = ${JSON.stringify(key)};`);
      expect(edited).not.toBe(code);
      return edited;
    };
    expect(await run(i, { edit: kept })).toBe(`${key} image/png`);
    expect(submits()).toHaveLength(2);
    expect(api.tasks.size).toBe(before);
  });

  it("generateImage with a tier", async () => {
    const out = await run(indexOf('providerOptions: { kunavo: { resolution: "4K" } }'));
    expect(out).toBe("image/png");
    expect(api.requests.find((r) => r.path === "/v1/images/generations")!.body).toMatchObject({
      size: "1536x1024",
      resolution: "4K",
    });
  });

  it("editing an image read from disk", async () => {
    const out = await run(indexOf('images: [await readFile("./cat.png")]'));
    expect(out).toBe(String(PNG.length));
    const body = api.requests.find((r) => r.path === "/v1/images/edits")!.body as { image: string };
    expect(body.image).toBe(`data:image/png;base64,${Buffer.from(PNG).toString("base64")}`);
  });

  it("generateVideo", async () => {
    const out = await run(indexOf("const { video, providerMetadata } = await generateVideo"), { giveDownload: true });
    expect(out).toMatch(/^video\/mp4 https:\/\/files\.kunavo\.com\/.+\.mp4$/);
    expect(api.requests.find((r) => r.method === "POST" && r.path === "/v1/videos")!.body).toMatchObject({
      duration: 5,
      aspect_ratio: "16:9",
      resolution: "480p",
    });
  });

  it("generateVideo with a download of the caller's own", async () => {
    // As printed: its download goes through the global fetch, which this
    // file answers for files.kunavo.com.
    const out = await run(indexOf("download: async ({ url, abortSignal }) => {"));
    expect(out).toBe(String(MP4.length));
  });

  it("listModels", async () => {
    const out = await run(indexOf("await kunavo.listModels()"));
    const lines = out.split("\n");
    expect(lines).toHaveLength(api.models.length);
    expect(lines[0]).toBe(`${api.models[0]!.id} chat`);
  });

  it("settings: builds a provider without calling anything", async () => {
    await run(indexOf("const kunavo = createKunavo({"));
    expect(api.requests).toHaveLength(0);
  });
});

describe("what the README says the code does", () => {
  const src = (file: string) => readFileSync(path.join(root, "src", file), "utf8");
  const flat = readme.replace(/\s+/g, " ");

  it("states the image waits and limits the code has", () => {
    const image = src("kunavo-image-model.ts");
    expect(image).toContain("readonly maxImagesPerCall = Number.MAX_SAFE_INTEGER;");
    expect(src("kunavo-video-model.ts")).toContain("readonly maxVideosPerCall = Number.MAX_SAFE_INTEGER;");
    expect(src("kunavo-api.ts")).toContain("export const SUBMITS_AT_ONCE = 4;");
    expect(flat).toContain("one task for each image, all of them in one call, four submits at a time");
    expect(image).toContain("const DEFAULT_POLL_INTERVAL_MS = 3_000;");
    expect(image).toContain("const MAX_POLL_INTERVAL_MS = 15_000;");
    expect(image).toContain("const DEFAULT_POLL_TIMEOUT_MS = 600_000;");
    expect(flat).toContain("how the task is awaited (3 s growing to 15 s; 10 minutes)");
    expect(image).toContain("const DOWNLOAD_TRIES = 3;");
    expect(flat).toContain("the download is tried up to three times");
  });

  it("promises no retry of what cannot be repeated safely, and no charge", () => {
    const image = src("kunavo-image-model.ts");
    // A submit is sent again only under its key, as many times as the code tries it.
    expect(flat).toContain("the provider sends a submit a second time only under the key it carries");
    expect(image).toContain("const SUBMIT_TRIES = 3;");
    expect(image).toContain("const RESEND_DELAY_MS = 500;");
    expect(flat).toContain("three tries in all, half a second and then a second apart");
    expect(flat).toContain("is an error that is not retryable");
    expect(flat).toContain("and says that the outcome is not known. It names the call's key");
    expect(flat).toContain("The prices in this file are listed prices");
    expect(flat).not.toMatch(/"adaptive" is not sent|for the model to fetch\. A|usually/);
    // Nothing that says usage tells whether a lost submit went through, nor
    // that an image submit carries no key.
    expect(flat).not.toMatch(/usage`? shows whether/i);
    expect(flat).toContain("`GET /v1/usage` cannot tell which it was");
    expect(flat).not.toMatch(/no idempotency key with an image submit|never makes a second submit/);
    // What the SDK's own errors do not carry is said, with what to do about it.
    expect(flat).toContain("the SDK's error names no task");
    expect(flat).toContain("read the task instead of generating again");
    // What a model does not take is the API's to refuse, and its 400 is passed on: no catalog is read for it.
    expect(src("kunavo-provider.ts")).not.toMatch(/CAPABILITIES_|capabilities\(/);
    expect(flat).toContain("is refused by the API with a 400 that names the field");
    expect(flat).toContain("it reads no catalog of its own first");
    for (const file of ["kunavo-api.ts", "kunavo-image-model.ts", "kunavo-video-model.ts"]) {
      expect(src(file), file).not.toMatch(/leaves out an input|charges for the result all the same|checkCapabilities/);
    }
    expect(flat).not.toMatch(/leaves out an input|charges for the (image|result) all the same|checkCapabilities/);
    // The fields of the errors that the README names are the ones the code sets.
    for (const [file, field] of [
      ["kunavo-api.ts", "unansweredSubmits"],
      ["kunavo-api.ts", "idempotencyKeys"],
      ["kunavo-video-model.ts", "idempotencyKey"],
      ["kunavo-image-model.ts", "idempotencyKey"],
      ["kunavo-image-model.ts", "taskIds"],
    ] as const) {
      expect(src(file), field).toContain(field);
      expect(readme, field).toContain(`\`${field === "idempotencyKey" ? "data.idempotencyKey" : field === "taskIds" ? "data.taskIds" : field}\``);
    }
  });

  it("names the metadata fields the models return", () => {
    const video = src("kunavo-video-model.ts");
    for (const field of ["url", "taskId", "archived", "durationSeconds", "resolution"]) {
      expect(video, field).toMatch(new RegExp(`\\b${field}[,:]`));
      expect(readme, field).toContain(`\`${field}\``);
    }
    const image = src("kunavo-image-model.ts");
    for (const field of ["url", "taskId", "archived", "idempotencyKey"]) {
      expect(image, field).toMatch(new RegExp(`\\b${field}: m\\.${field},`));
      expect(readme, field).toContain(`\`${field}\``);
    }
  });
});

describe("the README's other claims", () => {
  it("names the install command for this package", () => {
    expect(readme).toContain(`npm install ${pkg.name} ai`);
  });

  it("says what it needs, as package.json does", () => {
    expect(pkg.engines.node).toBe(">=22");
    expect(readme).toContain("Node.js 22 or newer");
    // The AI SDK version from which a retried video start carries a key.
    expect(pkg.peerDependencies.ai).toBe(">=7.0.56");
    expect(readme).toContain("Needs AI SDK 7.0.56 or newer");
    expect(Object.keys(pkg.peerDependencies)).toContain("zod");
    expect(readme).toContain("`zod`, which is a peer\ndependency of this package");
    expect(pkg.dependencies["@ai-sdk/provider"]).toMatch(/^\^4\./);
    expect(readme).toContain("version 4 of the AI SDK's provider specification");
    expect(pkg.devDependencies.ai).toMatch(/^\^7\./);
    expect(readme).toContain("AI SDK 7");
  });

  it("states one version", () => {
    expect(VERSION).toBe(pkg.version);
  });
});

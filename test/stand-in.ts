/**
 * A stand-in for the Kunavo API, on 127.0.0.1, for tests.
 *
 * It answers the way the gateway's routes do: the same paths, status codes,
 * bodies and error wording, as the gateway's source had them on 2026-10-17
 * (and its task submits on 2026-10-19).
 * Its model list is test/fixtures/models.json, which is the real
 * GET /v1/models route's answer to the catalog and is regenerated there, so
 * the stand-in cannot offer a model or a field the gateway does not.
 *
 * An Idempotency-Key is read as the gateway's keyed submits read it
 * (lib/idempotency-key.ts): on POST /v1/videos, POST /v1/audio/music/jobs, and
 * the two image routes with `async: true` or an https `webhook_url`. A repeat
 * under a key the account has used is answered 200 with that key's task; a
 * key that started a task on another endpoint, for another model or for a
 * request with another prompt or other options is refused with a 400, and so
 * are a key longer than 128 characters and a key on an image request that
 * holds the connection.
 *
 * A `webhook_url` is read on the four submits as readWebhookUrl
 * (lib/providers/media-request-fault.ts) reads it: left out, null or "" is
 * none, and anything but an https URL an event can be POSTed to is refused
 * with a 400 that names it, before the key is read. On the image routes a
 * webhook also makes the request a task.
 *
 * A media request that brings what its model does not take is refused with a
 * 400 that names the field, as lib/providers/media-request-fault.ts refuses
 * it, by what the list says of the model: an image or a mask it does not
 * take, more images or references than it takes, a tier field it does not
 * have or a value that names none of its tiers. The two answers of a task
 * submit that this stand-in never gives of itself (a 503 while the provider
 * is not confirming tasks, a 409 for a key still in use) are KEYED_ANSWERS,
 * for a test to force, and the two that only a gateway from before
 * 2026-10-19 gives (a 504 for a provider that did not confirm the task in
 * time, a 503 for no free slot) are OLD_GATEWAY_ANSWERS. A submit whose
 * answer from the provider the gateway does not hear within 120 s is
 * answered with its task, queued, like any other: the stand-in's own 202
 * stands for it.
 *
 * What it makes up is the work behind the routes: a task finishes after a set
 * number of polls and its result is a files.kunavo.com URL that does not
 * exist; a chat answer echoes the prompt. A task holds its estimate until it
 * is done, and GET /v1/balance reports what is held, but nothing is charged:
 * a wallet here stays what it was set to, and a key's spend this month is a
 * figure set with the key. It was compared with a locally run gateway when it
 * was written; the comparison is described in the README.
 *
 * Prompts steer it: "[fail]" makes a task fail, "[unheard]" makes one fail
 * as the gateway fails a task whose submit the provider never confirmed
 * (upstream_unconfirmed), "[stall]" keeps one running and marks it stalled,
 * "[unarchived]" finishes one with a provider URL.
 */

import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { readFileSync } from "node:fs";
import { createHash, randomBytes } from "node:crypto";
import type { AddressInfo } from "node:net";

type Billing = {
  unit?: string;
  inputPer1MMicroCents?: number;
  outputPer1MMicroCents?: number;
  perCallMicroCents?: number;
  perSecondMicroCents?: number;
};

type FixtureTiers = { parameter: string; default: string; options: Array<{ id: string; price_usd: number }> };

type FixtureModel = {
  id: string;
  kunavo: {
    endpoint: string;
    billing?: Billing;
    capabilities?: string[];
    max_reference_images?: number | null;
    max_input_images?: number | null;
    tiers?: FixtureTiers | null;
    duration_seconds?: { min: number; max: number; default: number } | null;
  };
  [field: string]: unknown;
};

export type Recorded = {
  method: string;
  path: string;
  query: Record<string, string>;
  headers: Record<string, string>;
  /** The parsed JSON body, or the raw text when it was not JSON. */
  body: unknown;
};

/** A canned answer for the next request to a path, instead of the route's own. */
export type Forced =
  | { status: number; body: unknown; headers?: Record<string, string> }
  /** Close the connection without answering. */
  | { drop: true }
  /** Never answer (the client's own time limit ends it). */
  | { hang: true }
  /**
   * Let the route do its work first (make the task, take the hold), then
   * answer with this instead of what the route would have said: the request
   * that arrived and whose answer was lost, or that failed after it acted.
   */
  | { after: { status: number; body: unknown } | { drop: true } }
  /**
   * Wait this long, then answer with `then`, or as the route does when there
   * is none: the answer that comes late, a failure among them.
   */
  | { delayMs: number; then?: Forced };

export type UsageRowFixture = {
  bucket_start: string;
  model: string;
  requests: number;
  errors: number;
  input_tokens: number;
  output_tokens: number;
  cached_input_tokens: number;
  cache_write_tokens: number;
  web_search_requests: number;
  cost_micro: number;
};

/** The endpoints whose tasks carry an Idempotency-Key, as the gateway names them (kie_task_jobs.endpoint). */
type KeyedEndpoint = "video_generations" | "audio_music" | "images_generations" | "images_edits";

type Task = {
  id: string;
  object: "image" | "video" | "music";
  /** The endpoint it was started on. */
  endpoint: KeyedEndpoint;
  model: string;
  createdAt: number;
  polls: number;
  outcome: "completed" | "failed" | "stall";
  /** Failed as a task whose submit the provider never confirmed ("[unheard]"). */
  unheard?: boolean;
  archived: boolean;
  body: Record<string, unknown>;
  idempotencyKey: string | null;
  /** What a repeat under its Idempotency-Key is recognised by (requestDigest); null without a key. */
  requestDigest: string | null;
  /** The key that started it. */
  key: string;
  /** What it holds of the wallet until it is done, in the gateway's unit. */
  hold: number;
  /**
   * The source images the model would be given, as the route assembles them:
   * every inline image hosted under an address of its own, then the list put
   * together from `image` and `image_urls` (or `image_url` and `image_urls`).
   */
  sources: string[];
};

export type StandIn = {
  /** The base URL a client is given: http://127.0.0.1:<port>/v1 */
  url: string;
  origin: string;
  requests: Recorded[];
  /** Polls a task answers as unfinished before it finishes. Default 1. */
  pollsBeforeDone: number;
  /** Answers queued for "<METHOD> <path>" (path without /v1), first in first out. */
  force(route: string, ...answers: Forced[]): void;
  /**
   * Forget the queued answers and the recorded requests; one poll before done
   * again. Tasks are kept (an Idempotency-Key still finds its task), but what
   * they hold is released, so one test's unfinished tasks do not hold the
   * next test's wallet.
   */
  reset(): void;
  /** The models GET /v1/models returns; edit to switch one off. */
  models: FixtureModel[];
  usage: UsageRowFixture[];
  tasks: Map<string, Task>;
  close(): Promise<void>;
};

/**
 * A key with money, one with none, one held to an IP allowlist, and one with
 * a monthly spend limit it is partly through. Each is its own account.
 */
export const KEYS = {
  rich: "sk-kn-standin-rich-0000000000000000",
  broke: "sk-kn-standin-broke-000000000000000",
  ipLocked: "sk-kn-standin-iplock-00000000000000",
  limited: "sk-kn-standin-limited-0000000000000",
} as const;

type KeyInfo = {
  id: string;
  name: string;
  /** The wallet, in the gateway's unit (1e-8 USD). */
  balanceMicro: number;
  /** A monthly spend limit on the key, and what it has spent this month. */
  limit?: { monthlyMicro: number; spentMicro: number };
};

/** $50, $0.0012, $50, and $50 with a $5 limit of which $1.25 is spent. */
const KEY_INFO: Record<string, KeyInfo> = {
  [KEYS.rich]: { id: "k_rich", name: "stand-in", balanceMicro: 5_000_000_000 },
  [KEYS.broke]: { id: "k_broke", name: "empty wallet", balanceMicro: 120_000 },
  [KEYS.ipLocked]: { id: "k_ip", name: "allowlisted", balanceMicro: 5_000_000_000 },
  [KEYS.limited]: {
    id: "k_limited",
    name: "limited",
    balanceMicro: 5_000_000_000,
    limit: { monthlyMicro: 500_000_000, spentMicro: 125_000_000 },
  },
};

const SERVING_PATHS: Record<string, string[]> = {
  chat: ["/v1/chat/completions", "/v1/responses"],
  image: ["/v1/images/generations"],
  image_edit: ["/v1/images/edits"],
  video: ["/v1/videos", "/v1/video/generations"],
  tts: ["/v1/audio/speech"],
  stt: ["/v1/audio/transcriptions"],
  embedding: ["/v1/embeddings"],
  audio_music: ["/v1/audio/music"],
};

const V1_ENDPOINTS = [
  "/v1/chat/completions",
  "/v1/messages",
  "/v1/responses",
  "/v1/embeddings",
  "/v1/models",
  "/v1/usage",
  "/v1/balance",
  "/v1/files",
  "/v1/images/generations",
  "/v1/images/edits",
  "/v1/audio/speech",
  "/v1/audio/transcriptions",
  "/v1/audio/music",
  "/v1/audio/music/jobs",
  "/v1/video/generations",
  "/v1/videos",
];

/** OpenAI paths the gateway points at its own (lib/missing-v1.ts). */
const RENAMED: Record<string, string> = {
  "/v1/completions": "/v1/chat/completions",
  "/v1/engines": "/v1/models",
  "/v1/dashboard/billing/credit_grants": "/v1/balance",
  "/v1/dashboard/billing/subscription": "/v1/balance",
  "/v1/credits": "/v1/balance",
};

/** suggestV1Endpoint of lib/missing-v1.ts: the endpoint a wrong path most likely meant. */
function suggestV1Endpoint(path: string): string | null {
  const p = path.toLowerCase();
  if (!p.startsWith("/v1/")) return null;
  const longestFirst = (a: string, b: string) => b.length - a.length;
  const parent = V1_ENDPOINTS.filter((e) => p.startsWith(`${e}/`)).sort(longestFirst)[0];
  if (parent) return parent;
  if (RENAMED[p]) return RENAMED[p];
  const longer = V1_ENDPOINTS.filter((e) => e.startsWith(p));
  if (longer.length === 1) return longer[0]!;
  return V1_ENDPOINTS.filter((e) => p.endsWith(e.slice(3))).sort(longestFirst)[0] ?? null;
}

const DEFAULT_USAGE: UsageRowFixture[] = [
  {
    bucket_start: "2026-10-10T00:00:00.000Z",
    model: "claude-sonnet-5",
    requests: 120,
    errors: 3,
    input_tokens: 1_500_000,
    output_tokens: 240_000,
    cached_input_tokens: 900_000,
    cache_write_tokens: 12_000,
    web_search_requests: 0,
    cost_micro: 3_452_100,
  },
  {
    bucket_start: "2026-10-10T00:00:00.000Z",
    model: "nano-banana",
    requests: 4,
    errors: 0,
    input_tokens: 0,
    output_tokens: 0,
    cached_input_tokens: 0,
    cache_write_tokens: 0,
    web_search_requests: 0,
    cost_micro: 109_200,
  },
  {
    bucket_start: "2026-10-11T00:00:00.000Z",
    model: "claude-sonnet-5",
    requests: 80,
    errors: 1,
    input_tokens: 900_000,
    output_tokens: 150_000,
    cached_input_tokens: 500_000,
    cache_write_tokens: 0,
    web_search_requests: 0,
    cost_micro: 2_010_400,
  },
];

const openAiError = (
  status: number,
  code: string,
  message: string,
  param: string | null = null
): Forced => ({
  status,
  body: { error: { message, type: code, code, param } },
});

// ------------------------------------------- the Idempotency-Key of a submit
// As lib/idempotency-key.ts has it: the longest key kept, what a repeat is
// recognised by, and the refusals.

const IDEMPOTENCY_KEY_MAX_CHARS = 128;

/** What a task of an endpoint is called in a sentence. */
const TASK_OF: Record<KeyedEndpoint, string> = {
  video_generations: "a video",
  audio_music: "a music task",
  images_generations: "an image",
  images_edits: "an image edit",
};

/** Request fields that are not compared: the model (compared on its own), and how the answer is delivered. */
const NOT_COMPARED = new Set(["model", "async", "webhook_url"]);

/** A string that is an address and nothing else: an http(s) URL or a data: URI. */
const ADDRESS = /^\s*(https?:\/\/|data:)\S*\s*$/i;

/** JSON with every object's keys in order, so that one request has one text. */
function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value !== null && typeof value === "object") {
    const object = value as Record<string, unknown>;
    return `{${Object.keys(object)
      .sort()
      .map((key) => `${JSON.stringify(key)}:${canonical(object[key])}`)
      .join(",")}}`;
  }
  return JSON.stringify(value) ?? "null";
}

/** The request as it is compared: every address, wherever it is, replaced by one placeholder. */
function withoutAddresses(value: unknown): unknown {
  if (typeof value === "string") return ADDRESS.test(value) ? "<address>" : value;
  if (Array.isArray(value)) return value.map(withoutAddresses);
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>).map(([field, v]) => [field, withoutAddresses(v)])
    );
  }
  return value;
}

/** requestDigest: the prompt and options of a request, its addresses and its delivery left out. */
function requestDigest(body: Record<string, unknown>): string {
  const compared = Object.fromEntries(Object.entries(body).filter(([field]) => !NOT_COMPARED.has(field)));
  return `d1:${createHash("sha256").update(canonical(withoutAddresses(compared))).digest("hex").slice(0, 32)}`;
}

/** readIdempotencyKey: the key a request sends, none, or the refusal of one that cannot be kept. */
function readIdempotencyKey(headers: Record<string, string>): { key: string | null; fault: Forced | null } {
  const key = (headers["idempotency-key"] ?? "").trim();
  if (key.length === 0) return { key: null, fault: null };
  if (key.length > IDEMPOTENCY_KEY_MAX_CHARS) {
    return {
      key: null,
      fault: openAiError(
        400,
        "invalid_request_error",
        `The Idempotency-Key header is ${key.length} characters long, and a key of at most ${IDEMPOTENCY_KEY_MAX_CHARS} is kept. Send a shorter one, such as a UUID: without a key, a retry of this request would start a second task.`,
        "Idempotency-Key"
      ),
    };
  }
  return { key, fault: null };
}

/** syncKeyFault: a key sent to a request that hands back no task. */
const syncKeyFault = (taskRoute: string): Forced =>
  openAiError(
    400,
    "invalid_request_error",
    `An Idempotency-Key is read only where a request hands back a task that a repeat of it can find: ${taskRoute}. This request holds the connection until its result is ready, and a repeat of it is made and charged again. Send it there, or without the header.`,
    "Idempotency-Key"
  );

/** keyReuseFault: why the task a key already has cannot answer this request, or null when it can. */
function keyReuseFault(existing: Task, request: { endpoint: KeyedEndpoint; model: string; digest: string }): Forced | null {
  const sameKind = existing.endpoint === request.endpoint && existing.model === request.model;
  if (sameKind && existing.requestDigest === request.digest) return null;
  const other = sameKind ? " for a request with another prompt or other options" : "";
  return openAiError(
    400,
    "invalid_request_error",
    `This Idempotency-Key has already started ${TASK_OF[existing.endpoint]} on ${existing.model} (${existing.id})${other}. A key stands for one request: send this one with a new key.`,
    "Idempotency-Key"
  );
}

// -------------------------------------------- what a media request brings
// As lib/providers/input-fault.ts and lib/providers/media-request-fault.ts
// have it, read from what GET /v1/models lists for the model: its
// capabilities, max_reference_images, max_input_images and tiers. An image or
// a mask the model does not take, or a tier it does not have, is a 400 that
// names the field, before anything is held.
//
// Not here, because the list does not say them: what reads a model's adapter
// (Wan 2.7's five shapes, GPT-Image-2 at 4K in a square, nano-banana-pro's
// "1K" read as its 2K tier, the Veo models' loose reading of a resolution,
// an image an adapter would not send) and a raw `input`, which the gateway
// leaves unchecked on every model but Veo. The gateway refuses or reads those
// on its own; contract.test.ts compares only what is here.

/** A refused field, as the 400 names it. */
type Fault = { param: string; message: string };

/** Whether a field holds something: not left out, null, "" or []. */
const brings = (value: unknown): boolean =>
  !(value === undefined || value === null || value === "" || (Array.isArray(value) && value.length === 0));

const REF = "an https:// URL or a data: URI";
const WHERE = "in GET /v1/models";
const imageWord = (n: number) => (n === 1 ? "image" : "images");
const lists = (model: FixtureModel, capability: string) => (model.kunavo.capabilities ?? []).includes(capability);
const hasRawInput = (body: Record<string, unknown>) =>
  !!body.input && typeof body.input === "object" && !Array.isArray(body.input);

/** The strings of a list field that name an image. */
const refsOf = (value: unknown): string[] =>
  Array.isArray(value) ? value.filter((e): e is string => typeof e === "string" && e.length > 0) : [];

function notOneRef(body: Record<string, unknown>, param: string, several: string): Fault | null {
  const value = body[param];
  if (!brings(value) || typeof value === "string") return null;
  return { param, message: `'${param}' must be a string: ${REF}. Send several images as '${several}'.` };
}

function notRefList(body: Record<string, unknown>, param: string): Fault | null {
  const value = body[param];
  if (!brings(value)) return null;
  const fault = { param, message: `'${param}' must be an array of strings, each ${REF}.` };
  if (!Array.isArray(value)) return fault;
  return value.some((e) => brings(e) && typeof e !== "string") ? fault : null;
}

/** videoInputFault. */
function videoInputFault(model: FixtureModel, body: Record<string, unknown>): Fault | null {
  if (hasRawInput(body)) return null;
  if (brings(body.image)) {
    return {
      param: "image",
      message: "'image' is not a parameter of this endpoint. Send a source image as 'image_url', or several as 'image_urls'.",
    };
  }
  if (brings(body.mask)) {
    return { param: "mask", message: "'mask' is not a parameter of this endpoint: no video model takes one." };
  }
  const wrongType = notRefList(body, "image_urls") ?? notOneRef(body, "image_url", "image_urls");
  if (wrongType) return wrongType;

  const listed = refsOf(body.image_urls);
  const sent = listed.length > 0 ? listed.length : typeof body.image_url === "string" && body.image_url ? 1 : 0;
  if (sent === 0) return null;
  const param = listed.length > 0 ? "image_urls" : "image_url";
  const has = `this request has ${sent}`;
  const frames = lists(model, "image-to-video");
  const references = lists(model, "reference-image");
  const most = model.kunavo.max_reference_images ?? null;
  if (!frames && !references) {
    return {
      param,
      message: `${model.id} makes a clip from the prompt alone and takes no image. Remove '${param}', or use a model that lists image-to-video ${WHERE}.`,
    };
  }
  if (body.image_mode === "reference") {
    if (!references) {
      return {
        param: "image_mode",
        message: `${model.id} does not take reference images. Leave 'image_mode' out to use the image as the first frame, or use a model that lists reference-image ${WHERE}.`,
      };
    }
    return most != null && sent > most
      ? { param, message: `${model.id} takes at most ${most} reference ${imageWord(most)}, and ${has}.` }
      : null;
  }
  if (!frames) {
    return { param: "image_mode", message: `${model.id} takes images as references only. Set 'image_mode' to "reference".` };
  }
  const asReferences =
    references && most != null ? ` Set 'image_mode' to "reference" to send up to ${most} reference images instead.` : "";
  if (!lists(model, "first-last-frame")) {
    return sent === 1
      ? null
      : {
          param,
          message: `${model.id} takes one image, as the first frame, and ${has}. A first and a last frame need a model that lists first-last-frame ${WHERE}.${asReferences}`,
        };
  }
  return sent > 2
    ? {
        param,
        message: `As frames ${model.id} takes at most two images, the first frame and the last, and ${has}.${asReferences}`,
      }
    : null;
}

/** imageEditInputFault. */
function imageEditInputFault(model: FixtureModel, body: Record<string, unknown>): Fault | null {
  if (hasRawInput(body)) return null;
  if (brings(body.image_url)) {
    return {
      param: "image_url",
      message: "'image_url' is not a parameter of this endpoint. Send the image as 'image', or several as 'image_urls'.",
    };
  }
  const wrongType =
    notOneRef(body, "image", "image_urls") ?? notRefList(body, "image_urls") ?? notOneRef(body, "mask", "image_urls");
  if (wrongType) {
    return wrongType.param === "mask" ? { param: "mask", message: `'mask' must be a string: ${REF}.` } : wrongType;
  }
  const listed = refsOf(body.image_urls);
  const first = typeof body.image === "string" && body.image.length > 0 ? body.image : null;
  const sent = listed.length + (first != null && !listed.includes(first) ? 1 : 0);
  const has = `this request has ${sent}`;
  if (sent > 1 && !lists(model, "multi-image-input")) {
    return {
      param: "image_urls",
      message: `${model.id} edits one image, and ${has}. Several images need a model that lists multi-image-input ${WHERE}.`,
    };
  }
  const most = model.kunavo.max_input_images ?? null;
  if (most != null && sent > most) {
    return { param: "image_urls", message: `${model.id} takes at most ${most} ${imageWord(most)}, and ${has}.` };
  }
  if (brings(body.mask) && !lists(model, "inpainting")) {
    return {
      param: "mask",
      message: `${model.id} does not take a mask: describe the edit in the prompt. A mask needs a model that lists inpainting ${WHERE}.`,
    };
  }
  return null;
}

/** imageGenerationInputFault. */
function imageGenerationInputFault(model: FixtureModel, body: Record<string, unknown>): Fault | null {
  if (hasRawInput(body)) return null;
  const param = ["image", "image_url", "image_urls", "mask"].find((field) => brings(body[field]));
  if (!param) return null;
  return {
    param,
    message: `${model.id} makes an image from the prompt alone, and '${param}' is not a parameter of this endpoint. To edit an image, send it to POST /v1/images/edits with a model that lists image-to-image ${WHERE}.`,
  };
}

/** "a", "a or b", "a, b or c". */
const either = (items: string[]) =>
  items.length <= 1 ? items.join("") : `${items.slice(0, -1).join(", ")} or ${items[items.length - 1]}`;

/** A caller's value as a refusal quotes it. */
const quoted = (value: string) => JSON.stringify(value.length > 40 ? `${value.slice(0, 40)}…` : value);

// ------------------------------------------- the webhook a task is sent to
// readWebhookUrl of lib/providers/media-request-fault.ts, on the four
// submits: until 2026-10-17 the gateway dropped a `webhook_url` that did not
// start with "https://", and on the image routes the request was then held
// for its result instead of made a task.

/** The longest URL a row keeps (STORED_URL_MAX, lib/providers/stored-request.ts). */
const STORED_URL_MAX = 2048;

/** A webhook URL, as the refusals show one. */
const WEBHOOK_EXAMPLE = "https://example.com/kunavo-webhook";

/** What a `webhook_url` that is not a string is, in a sentence. */
function kindOf(value: unknown): string {
  if (Array.isArray(value)) return "an array";
  if (typeof value === "number") return `the number ${value}`;
  if (typeof value === "boolean") return String(value);
  return "an object";
}

/**
 * A request's webhook: null when it names none (left out, null or ""), else
 * the URL as the WHATWG parser writes it, or the 400 for a value that is not
 * an https URL an event can be POSTed to.
 */
function readWebhookUrl(value: unknown): { url: string | null; fault: Fault | null } {
  if (value === undefined || value === null || value === "") return { url: null, fault: null };
  const refuse = (message: string) => ({ url: null, fault: { param: "webhook_url", message } });
  const notOne = (sent: string) =>
    `'webhook_url' must be an https URL, such as "${WEBHOOK_EXAMPLE}", and ${quoted(sent)} is not one.`;
  const tooLong = (sent: string, length: number, encoded: boolean) =>
    `'webhook_url' can be at most ${STORED_URL_MAX} characters long, and ${quoted(sent)} is ${length}${encoded ? " once percent-encoded" : ""}.`;

  if (typeof value !== "string") {
    return refuse(`'webhook_url' must be an https URL, such as "${WEBHOOK_EXAMPLE}", and it is ${kindOf(value)}.`);
  }
  if (value.length > STORED_URL_MAX) return refuse(tooLong(value, value.length, false));
  let url: URL;
  try {
    url = new URL(value);
  } catch {
    return refuse(notOne(value));
  }
  if (url.protocol !== "https:") return refuse(notOne(value));
  if (url.username || url.password) {
    const shown = quoted(`https://…@${url.host}${url.pathname}`);
    return refuse(
      `'webhook_url' must be an https URL without a user name or password, and ${shown} has one: an event cannot be sent to such a URL. Each event is signed instead, in its X-Kunavo-Webhook-Signature header.`
    );
  }
  if (url.href.length > STORED_URL_MAX) return refuse(tooLong(value, url.href.length, true));
  return { url: url.href, fault: null };
}

/** tierFault: a tier field the model does not have, or a value that names none of its tiers (by id, in any case). */
function tierFault(model: FixtureModel, body: Record<string, unknown>): Fault | null {
  if (hasRawInput(body)) return null;
  const tiers = model.kunavo.tiers ?? null;
  const own = tiers?.parameter;
  for (const param of ["resolution", "rendering_speed"]) {
    if (param === own || !(body[param] !== undefined && body[param] !== null && body[param] !== "")) continue;
    return {
      param,
      message: tiers
        ? `${model.id} has no '${param}': its tiers are chosen with '${own}' (${either(tiers.options.map((t) => t.id))}). Remove '${param}'.`
        : `${model.id} has one price and no '${param}' to choose. Remove '${param}'.`,
    };
  }
  if (!tiers || !own || own === "quality") return null;
  const value = body[own];
  if (value === undefined || value === null || value === "") return null;
  const ids = either(tiers.options.map((t) => t.id));
  if (typeof value !== "string") return { param: own, message: `'${own}' must be a string: ${ids} on ${model.id}.` };
  if (tiers.options.some((t) => t.id.toLowerCase() === value.toLowerCase())) return null;
  return {
    param: own,
    message: `${model.id} takes '${own}' ${ids}, and ${quoted(value)} is none of them. Leave it out for ${tiers.default}.`,
  };
}

// ------------------------------------------- what a task submit can answer
// Two answers of lib/providers/task-submit.ts that this stand-in never gives
// of itself, for a test to force (standIn.force("POST /videos", ...)). Each
// says that the request may be sent again under its key; neither made a task
// or charged anything.

const upstreamError = (
  status: number,
  code: string,
  message: string,
  type = "upstream_error"
): { status: number; body: unknown; headers?: Record<string, string> } => ({
  status,
  body: { error: { message, type, code, param: null } },
  ...(status === 504 ? {} : { headers: { "retry-after": "60" } }),
});

export const KEYED_ANSWERS = {
  /**
   * The provider has not been confirming tasks (SUBMIT_STALL): not sent. Its
   * wording with a key; without one, it ends at "in a minute.".
   */
  providerStalled: upstreamError(
    503,
    "upstream_unavailable",
    "The provider has not been confirming tasks in time for the last few minutes. Nothing was sent or charged. Send the request again in a minute; the same Idempotency-Key may be used."
  ),
  /** Another request under the key was still being submitted after 150 s (KEYED_REPEAT_WAIT_SECONDS). */
  keyInUse: upstreamError(
    409,
    "idempotency_key_in_use",
    "Another request with this Idempotency-Key is still being submitted. Send this one again in a minute: it is answered with that request's task.",
    "invalid_request_error"
  ),
} as const;

/**
 * The error of a task whose submit the provider never confirmed
 * (lib/providers/task-claims.ts): the gateway answered the submit with the
 * task, and failed it at no charge once nothing had tied a task to it.
 */
const UNCONFIRMED_MESSAGE =
  "The provider did not confirm this task when it was submitted, and has not reported it since: " +
  "nothing was charged. Send the request again; with an Idempotency-Key, use a new one.";

// Two answers of lib/providers/keyed-submit.ts, which the gateway gave until
// 2026-10-19 and a gateway deployed before then still gives. The packages
// send either one again under its key, as they do KEYED_ANSWERS, so the
// tests force them too.
export const OLD_GATEWAY_ANSWERS = {
  /**
   * The provider did not confirm the task within 120 s: no task, nothing
   * charged. The gateway answers such a submit with its task now.
   */
  upstreamTimeout: upstreamError(
    504,
    "upstream_timeout",
    "The provider did not confirm the task within 120 seconds, and none was recorded: nothing is charged for this request. Send it again in a minute; the same Idempotency-Key may be used."
  ),
  /** No submit slot came free in 60 s: not sent. The gateway has no such slots now. */
  noSlot: upstreamError(
    503,
    "upstream_unavailable",
    "Too many requests with an Idempotency-Key are waiting for the provider. Nothing was sent or charged. Send the request again in a minute; the same Idempotency-Key may be used."
  ),
} as const;

export async function startStandIn(
  opts: { modelsFixture?: URL | string } = {}
): Promise<StandIn> {
  const fixture = JSON.parse(
    readFileSync(opts.modelsFixture ?? new URL("./fixtures/models.json", import.meta.url), "utf8")
  ) as { data: FixtureModel[] };

  const forced = new Map<string, Forced[]>();
  const state: StandIn = {
    url: "",
    origin: "",
    requests: [],
    pollsBeforeDone: 1,
    force(route, ...answers) {
      forced.set(route, [...(forced.get(route) ?? []), ...answers]);
    },
    reset() {
      forced.clear();
      state.requests.length = 0;
      state.pollsBeforeDone = 1;
      for (const task of state.tasks.values()) task.hold = 0;
    },
    models: fixture.data,
    usage: DEFAULT_USAGE,
    tasks: new Map(),
    close: async () => {},
  };

  const findModel = (id: unknown) =>
    typeof id === "string" ? state.models.find((m) => m.id === id) : undefined;

  /** What the API says of a model that is not on the endpoint it was called on. */
  const notAvailable = (requested: string, here: string, noun = "Model"): string => {
    const model = findModel(requested);
    if (!model) return `${noun} '${requested}' is not available`;
    const paths = [...(SERVING_PATHS[model.kunavo.endpoint] ?? [])];
    if (model.kunavo.endpoint === "chat" && model.id.startsWith("claude-")) {
      paths.unshift("/v1/messages");
    }
    const others = paths.filter((p) => p !== here).map((p) => `POST ${p}`);
    if (others.length === 0) return `${noun} '${requested}' is not available`;
    const list =
      others.length === 1
        ? others[0]
        : `${others.slice(0, -1).join(", ")} or ${others[others.length - 1]}`;
    return `${noun} '${requested}' is not available on ${here}; call it on ${list}`;
  };

  /**
   * The tier a request is made at: the one whose id its tier field names, in
   * any case, else the default (resolveTier). A value that names none is
   * refused before this is asked (tierFault). The Veo models read the field
   * more loosely on the gateway ("1920x1080" is 1080p there), and a tier can
   * have another name there (nano-banana-pro's "1K"); here every model takes
   * an id, and is refused anything else.
   */
  const tierOf = (model: FixtureModel, body: Record<string, unknown>) => {
    const tiers = model.kunavo.tiers;
    if (!tiers) return null;
    const asked = body[tiers.parameter];
    const wanted = typeof asked === "string" ? asked.toLowerCase() : null;
    return (
      tiers.options.find((t) => t.id.toLowerCase() === wanted) ??
      tiers.options.find((t) => t.id === tiers.default)!
    );
  };

  /** What a call would reserve, in the gateway's unit (1e-8 USD) (estimateCallCost). */
  const estimate = (model: FixtureModel, body: Record<string, unknown>): number => {
    const b = model.kunavo.billing ?? {};
    const tier = tierOf(model, body);
    const unit = tier ? Math.round(tier.price_usd * 1e8) : null;
    if (b.unit === "per_second") {
      const seconds =
        typeof body.duration === "number" ? body.duration : (model.kunavo.duration_seconds?.default ?? 5);
      return (unit ?? b.perSecondMicroCents ?? 0) * seconds;
    }
    if (b.unit === "per_1m_tokens") {
      // The chat route: the request's bytes over three as its input tokens,
      // its output cap (max_completion_tokens first) or 32,000 as its output.
      const inputTokens = Math.ceil(JSON.stringify(body).length / 3);
      const cap =
        typeof body.max_completion_tokens === "number"
          ? body.max_completion_tokens
          : typeof body.max_tokens === "number"
            ? body.max_tokens
            : 0;
      const outputTokens = cap > 0 ? cap : 32_000;
      return (
        Math.ceil((inputTokens * (b.inputPer1MMicroCents ?? 0)) / 1_000_000) +
        Math.ceil((outputTokens * (b.outputPer1MMicroCents ?? 0)) / 1_000_000)
      );
    }
    // An image request is held for every image it asks for (requestedImages).
    const images =
      b.unit === "per_image" && typeof body.n === "number" && Number.isFinite(body.n) && body.n > 1
        ? Math.floor(body.n)
        : 1;
    return (unit ?? b.perCallMicroCents ?? 0) * images;
  };

  /** The API's refusal for a wallet that does not hold what the request reserves. */
  const walletRefusal = (balanceMicro: number, estimateMicro: number): Forced => ({
    status: 402,
    body: {
      error: {
        message:
          "Wallet balance is too low for this request. Top up at https://kunavo.com/app/billing. Once a top-up has been paid, you can also turn on auto-recharge there: a saved card then refills the wallet when its balance falls under a threshold you choose.",
        type: "insufficient_quota",
        param: null,
        code: "insufficient_balance",
        balance_usd: Math.round(balanceMicro / 100) / 1e6,
        needed_usd: Math.round(estimateMicro / 100) / 1e6,
        topup_url: "https://kunavo.com/app/billing?topup=20",
        auto_recharge_url: "https://kunavo.com/app/billing?autorecharge=1&src=api_402",
      },
    },
  });

  const taskId = (prefix: string) => `${prefix}${randomBytes(12).toString("hex")}`;

  /**
   * A source image as the API takes it: a URL is kept, an inline image is stored
   * and gets an address of its own, every time it is sent.
   */
  let hosted = 0;
  const host = (ref: string): string =>
    ref.startsWith("data:") ? `https://uploads.example.test/${++hosted}` : ref;
  const strings = (v: unknown): string[] =>
    Array.isArray(v) ? v.filter((u): u is string => typeof u === "string" && u.length > 0) : [];

  /** collectImageUrls of the edit route: `image_urls`, with `image` put first unless it is among them. */
  const editSources = (b: Record<string, unknown>): string[] => {
    const image = typeof b.image === "string" && b.image ? host(b.image) : null;
    const urls = strings(b.image_urls).map(host);
    if (image && !urls.includes(image)) urls.unshift(image);
    return urls;
  };

  /** The video routes: `image_urls` when it has any, else `image_url`. */
  const videoSources = (b: Record<string, unknown>): string[] => {
    const many = strings(b.image_urls);
    const refs = many.length > 0 ? many : typeof b.image_url === "string" && b.image_url ? [b.image_url] : [];
    return refs.map(host);
  };

  const newTask = (
    object: Task["object"],
    prefix: string,
    model: FixtureModel,
    body: Record<string, unknown>,
    keyed: { endpoint: KeyedEndpoint; idempotencyKey: string | null; requestDigest: string | null },
    sources: string[] = [],
    hold: { key: string; micro: number } = { key: "", micro: 0 }
  ): Task => {
    const prompt = typeof body.prompt === "string" ? body.prompt : "";
    const task: Task = {
      id: taskId(prefix),
      object,
      endpoint: keyed.endpoint,
      model: model.id,
      createdAt: Math.floor(Date.now() / 1000),
      polls: 0,
      outcome:
        prompt.includes("[fail]") || prompt.includes("[unheard]")
          ? "failed"
          : prompt.includes("[stall]")
            ? "stall"
            : "completed",
      unheard: prompt.includes("[unheard]"),
      archived: !prompt.includes("[unarchived]"),
      body,
      idempotencyKey: keyed.idempotencyKey,
      requestDigest: keyed.requestDigest,
      key: hold.key,
      hold: hold.micro,
      sources,
    };
    state.tasks.set(task.id, task);
    return task;
  };

  /** Whether a task has finished, completed or failed, as its next poll would say. */
  const finished = (task: Task): boolean =>
    task.outcome !== "stall" && task.polls > state.pollsBeforeDone;

  /** A task as the three poll endpoints return it. */
  const serialize = (task: Task, fresh = false) => {
    const done = !fresh && task.outcome !== "stall" && task.polls > state.pollsBeforeDone;
    const status = fresh
      ? "queued"
      : done
        ? task.outcome === "failed"
          ? "failed"
          : "completed"
        : task.polls > 0
          ? "in_progress"
          : "queued";
    const host = task.archived ? "https://files.kunavo.com/stand-in" : "https://tempfile.example.test";
    const base = {
      id: task.id,
      object: task.object,
      status,
      model: task.model,
      created_at: task.createdAt,
      completed_at: status === "completed" || status === "failed" ? task.createdAt + 42 : null,
      expires_at: task.createdAt + 30 * 24 * 60 * 60,
      progress: status === "completed" || status === "failed" ? 100 : 0,
      output: null as unknown,
      error: null as unknown,
      stalled: task.outcome === "stall" && task.polls > 0,
    };
    if (status === "failed") {
      base.error = task.unheard
        ? { code: "upstream_unconfirmed", message: UNCONFIRMED_MESSAGE }
        : {
            code: "task_failed",
            message: `${task.object === "music" ? "Music" : task.object === "video" ? "Video" : "Image"} generation failed`,
          };
    }
    if (status === "completed") {
      if (task.object === "music") {
        base.output = {
          tracks: [1, 2].map((n) => ({
            url: `${host}/${task.id}-${n}.mp3`,
            stream_url: `https://stream.example.test/${task.id}-${n}`,
            image_url: `${host}/${task.id}-${n}.jpeg`,
          })),
          archived: task.archived,
        };
      } else if (task.object === "video") {
        const url = `${host}/${task.id}.mp4`;
        const model = findModel(task.model);
        const perSecond = model?.kunavo.billing?.unit === "per_second";
        base.output = {
          url,
          urls: [url],
          duration_seconds: perSecond
            ? typeof task.body.duration === "number"
              ? task.body.duration
              : 5
            : null,
          // The id of the tier it was made at, as the settlement records it.
          resolution: tierOf(model ?? { id: "", kunavo: { endpoint: "video" } }, task.body)?.id ?? "720p",
          archived: task.archived,
        };
      } else {
        const url = `${host}/${task.id}.png`;
        base.output = { url, urls: [url], archived: task.archived };
      }
    }
    return base;
  };

  /** The answer to give in place of the route's own, once the route has run. */
  const afterwards = new WeakMap<ServerResponse, { status: number; body: unknown } | { drop: true }>();

  const send = (res: ServerResponse, given: Forced): void => {
    const instead = afterwards.get(res);
    afterwards.delete(res);
    const answer: Forced = instead ?? given;
    if ("delayMs" in answer) return send(res, answer.then ?? { status: 500, body: null });
    if ("after" in answer) return send(res, answer.after);
    if ("drop" in answer) {
      res.destroy();
      return;
    }
    if ("hang" in answer) return;
    const text = JSON.stringify(answer.body);
    res.writeHead(answer.status, {
      "content-type": "application/json",
      "content-length": Buffer.byteLength(text),
      ...answer.headers,
    });
    res.end(text);
  };

  const readBody = async (req: IncomingMessage): Promise<string> => {
    const chunks: Buffer[] = [];
    for await (const chunk of req) chunks.push(chunk as Buffer);
    return Buffer.concat(chunks).toString("utf8");
  };

  const server = createServer((req, res) => {
    void handle(req, res).catch((err) => {
      send(res, openAiError(500, "internal_error", `stand-in crashed: ${String(err)}`));
    });
  });

  async function handle(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const url = new URL(req.url ?? "/", "http://127.0.0.1");
    const method = req.method ?? "GET";
    const raw = await readBody(req);
    let body: unknown = raw;
    let jsonOk = false;
    if (raw.length > 0) {
      try {
        body = JSON.parse(raw);
        jsonOk = true;
      } catch {
        body = raw;
      }
    }
    const headers: Record<string, string> = {};
    for (const [k, v] of Object.entries(req.headers)) {
      if (typeof v === "string") headers[k] = v;
      else if (Array.isArray(v)) headers[k] = v.join(", ");
    }
    const path = url.pathname;
    state.requests.push({
      method,
      path,
      query: Object.fromEntries(url.searchParams),
      headers,
      body,
    });

    if (!path.startsWith("/v1/") && path !== "/v1") {
      // The website answers every other path of the host with a page.
      res.writeHead(404, { "content-type": "text/html" });
      res.end("<!doctype html><title>Not found</title>");
      return;
    }
    const route = path.slice(3); // "/models"

    const exact = forced.get(`${method} ${route}`);
    const queue = exact && exact.length > 0 ? exact : forced.get(`${method} ${route.replace(/\/[^/]+$/, "/*")}`);
    let next = queue?.shift();
    while (next && "delayMs" in next) {
      await new Promise((resolve) => setTimeout(resolve, (next as { delayMs: number }).delayMs));
      next = (next as { then?: Forced }).then;
    }
    if (next && "after" in next) afterwards.set(res, next.after);
    else if (next) return send(res, next);

    // ---- The key: bearer first, then x-api-key; keys start sk-kn-.
    const bearer = /^Bearer\s+(.+)$/i.exec(headers.authorization ?? "")?.[1]?.trim();
    const key = bearer ?? (headers["x-api-key"]?.trim() || null);
    const info = key && key.startsWith("sk-kn-") ? KEY_INFO[key] : undefined;
    if (!info) {
      return send(res, openAiError(401, "authentication_error", "Missing or invalid API key"));
    }
    if (key === KEYS.ipLocked) {
      return send(
        res,
        openAiError(
          403,
          "permission_error",
          "This API key is restricted to an IP allowlist that does not include 127.0.0.1. Update the allowlist at https://kunavo.com/app/keys or call from an allowed address."
        )
      );
    }

    const json = (): Record<string, unknown> | null =>
      jsonOk && body && typeof body === "object" && !Array.isArray(body)
        ? (body as Record<string, unknown>)
        : null;
    const badJson = () => send(res, openAiError(400, "invalid_request_error", "Invalid JSON body"));
    const modelRequired = () =>
      send(res, openAiError(400, "invalid_request_error", "'model' is required", "model"));
    /** The account's tasks that still hold part of its wallet, and the sum. */
    const held = (): number =>
      [...state.tasks.values()].filter((t) => t.key === key && !finished(t)).reduce((sum, t) => sum + t.hold, 0);
    const admit = (model: FixtureModel, b: Record<string, unknown>): boolean => {
      const need = estimate(model, b);
      // The key's own limit is checked before the wallet (reserveBalanceTx),
      // and its refusal carries no figures.
      if (info.limit && info.limit.spentMicro + need > info.limit.monthlyMicro) {
        send(
          res,
          openAiError(
            402,
            "insufficient_quota",
            "This request would exceed the monthly spend limit set on this API key. Raise or remove the limit at https://kunavo.com/app/keys, or use a different key. The limit resets at the start of next month."
          )
        );
        return false;
      }
      // The wallet less what the account's running tasks hold (reserveBalanceTx).
      if (need > info.balanceMicro - held()) {
        send(res, walletRefusal(info.balanceMicro, need));
        return false;
      }
      return true;
    };
    /** What an admitted media request holds until its task is done. */
    const holdOf = (model: FixtureModel, b: Record<string, unknown>) => ({ key: key!, micro: estimate(model, b) });
    /**
     * The answer to a request whose Idempotency-Key the account has used
     * already (repeatAnswer): that key's task, before anything is held, or
     * the refusal of a key that stands for another request. Null when the key
     * has no task yet.
     */
    const repeatOf = (
      idempotencyKey: string,
      request: { endpoint: KeyedEndpoint; model: string; digest: string }
    ): Forced | null => {
      const existing = [...state.tasks.values()].find((t) => t.key === key && t.idempotencyKey === idempotencyKey);
      if (!existing) return null;
      // 200, not 202: the task already exists and is returned as it stands.
      return keyReuseFault(existing, request) ?? { status: 200, body: serialize(existing) };
    };

    // ---- GET /v1/models
    if (method === "GET" && route === "/models") {
      return send(res, { status: 200, body: { object: "list", data: state.models } });
    }

    // ---- GET /v1/balance
    if (route === "/balance") {
      // Next answers a method the route does not export with a bare 405.
      if (method !== "GET") {
        res.writeHead(405, { allow: "GET, HEAD" });
        res.end();
        return;
      }
      const usd = (micro: number) => Math.round(micro / 100) / 1e6;
      const usdDown = (micro: number) => Math.floor(micro / 100) / 1e6;
      const reserved = held();
      const now = new Date();
      const resetsAt = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth() + 1, 1)).toISOString();
      const limit = info.limit;
      return send(res, {
        status: 200,
        headers: { "cache-control": "private, no-store" },
        body: {
          object: "balance",
          balance_usd: usd(info.balanceMicro),
          reserved_usd: usd(reserved),
          available_usd: usdDown(Math.max(0, info.balanceMicro - reserved)),
          api_key: {
            id: info.id,
            name: info.name,
            prefix: key!.slice(0, 11),
            monthly_limit: limit
              ? {
                  limit_usd: usd(limit.monthlyMicro),
                  spent_usd: usd(limit.spentMicro),
                  remaining_usd: usdDown(Math.max(0, limit.monthlyMicro - limit.spentMicro)),
                  resets_at: resetsAt,
                }
              : null,
          },
          account: { monthly_cap: null },
          auto_recharge: { status: "off" },
        },
      });
    }

    // ---- GET /v1/usage
    if (method === "GET" && route === "/usage") {
      const q = url.searchParams;
      const date = (s: string | null): Date | null => {
        if (!s || !/^\d{4}-\d{2}-\d{2}$/.test(s)) return null;
        const d = new Date(`${s}T00:00:00.000Z`);
        return Number.isNaN(d.getTime()) || d.toISOString().slice(0, 10) !== s ? null : d;
      };
      const bad = (message: string, param: string) =>
        send(res, openAiError(400, "invalid_request_error", message, param));
      const start = date(q.get("start_date"));
      if (!start) return bad("start_date must be a YYYY-MM-DD calendar date (UTC).", "start_date");
      const end = date(q.get("end_date"));
      if (!end) return bad("end_date must be a YYYY-MM-DD calendar date (UTC).", "end_date");
      if (end < start) return bad("end_date must be on or after start_date.", "end_date");
      const today = date(new Date().toISOString().slice(0, 10))!;
      if (start > today) {
        return bad(
          `start_date is after today. Days are UTC calendar days — today is ${today.toISOString().slice(0, 10)}.`,
          "start_date"
        );
      }
      const effectiveEnd = end > today ? today : end;
      const bucket = q.get("bucket") ?? "day";
      if (bucket !== "day" && bucket !== "hour") return bad("bucket must be 'day' or 'hour'.", "bucket");
      const maxSpan = bucket === "day" ? 90 : 7;
      const span = Math.round((effectiveEnd.getTime() - start.getTime()) / 86_400_000) + 1;
      if (span > maxSpan) {
        return bad(
          `Date range too wide: ${span} days requested, ${maxSpan} max for bucket=${bucket}.`,
          "end_date"
        );
      }
      const groups = (q.get("group_by") ?? "").split(",").map((s) => s.trim()).filter(Boolean);
      for (const g of groups) {
        if (g !== "model") return bad(`Unknown group_by value '${g}'. Supported: model.`, "group_by");
      }
      const wantModel = groups.includes("model");
      const upper = new Date(effectiveEnd.getTime() + 86_400_000);
      const inRange = state.usage.filter((r) => {
        const t = new Date(r.bucket_start);
        return t >= start && t < upper;
      });
      const merged = new Map<string, UsageRowFixture>();
      for (const r of inRange) {
        const k = wantModel ? `${r.bucket_start}|${r.model}` : r.bucket_start;
        const m = merged.get(k);
        if (!m) merged.set(k, { ...r });
        else {
          m.requests += r.requests;
          m.errors += r.errors;
          m.input_tokens += r.input_tokens;
          m.output_tokens += r.output_tokens;
          m.cached_input_tokens += r.cached_input_tokens;
          m.cache_write_tokens += r.cache_write_tokens;
          m.web_search_requests += r.web_search_requests;
          m.cost_micro += r.cost_micro;
        }
      }
      const data = [...merged.values()].map((r) => ({
        bucket_start: r.bucket_start,
        requests: r.requests,
        errors: r.errors,
        input_tokens: r.input_tokens,
        output_tokens: r.output_tokens,
        cached_input_tokens: r.cached_input_tokens,
        cache_write_tokens: r.cache_write_tokens,
        web_search_requests: r.web_search_requests,
        cost_usd: (r.cost_micro / 1e6).toFixed(6),
        ...(wantModel ? { model: r.model } : {}),
      }));
      return send(res, {
        status: 200,
        headers: { "cache-control": "private, max-age=60" },
        body: {
          object: "list",
          api_key: { id: info.id, name: info.name, prefix: key!.slice(0, 11) },
          start_date: q.get("start_date"),
          end_date: effectiveEnd.toISOString().slice(0, 10),
          bucket,
          data,
        },
      });
    }

    // ---- POST /v1/chat/completions
    if (method === "POST" && route === "/chat/completions") {
      const b = json();
      if (!b) return badJson();
      if (typeof b.model !== "string" || !b.model) return modelRequired();
      const model = findModel(b.model);
      if (!model || model.kunavo.endpoint !== "chat") {
        return send(res, openAiError(404, "not_found_error", notAvailable(b.model, "/v1/chat/completions")));
      }
      if (!admit(model, b)) return;
      const messages = Array.isArray(b.messages) ? (b.messages as Array<Record<string, unknown>>) : [];
      const textOf = (content: unknown): string =>
        typeof content === "string"
          ? content
          : Array.isArray(content)
            ? content
                .map((p) => (p && typeof p === "object" && "text" in p ? String((p as { text: unknown }).text) : ""))
                .join("")
            : "";
      const lastUser = [...messages].reverse().find((m) => m.role === "user");
      const system = messages.find((m) => m.role === "system");
      const prompt = textOf(lastUser?.content);
      const answer = `echo: ${prompt}${system ? ` (system: ${textOf(system.content)})` : ""}`;
      const promptTokens = Math.max(1, Math.ceil(JSON.stringify(messages).length / 4));
      const completionTokens = Math.max(1, Math.ceil(answer.length / 4));
      const usage = {
        prompt_tokens: promptTokens,
        completion_tokens: completionTokens,
        total_tokens: promptTokens + completionTokens,
        completion_tokens_details: { reasoning_tokens: 0 },
      };
      const id = `chatcmpl-${randomBytes(8).toString("hex")}`;
      const created = Math.floor(Date.now() / 1000);
      const tools = Array.isArray(b.tools) ? (b.tools as Array<Record<string, unknown>>) : [];
      const wantsTool = tools.length > 0 && prompt.includes("[tool]");
      const toolName = wantsTool
        ? String((tools[0]?.function as { name?: unknown } | undefined)?.name ?? "tool")
        : null;
      const toolCall = toolName
        ? {
            id: `call_${randomBytes(6).toString("hex")}`,
            type: "function",
            function: { name: toolName, arguments: JSON.stringify({ city: "Kyiv" }) },
          }
        : null;
      const truncated = typeof b.max_tokens === "number" && b.max_tokens < completionTokens;

      if (b.stream === true) {
        res.writeHead(200, {
          "content-type": "text/event-stream; charset=utf-8",
          "cache-control": "no-cache",
        });
        const chunk = (delta: Record<string, unknown>, finish: string | null, extra = {}) =>
          res.write(
            `data: ${JSON.stringify({
              id,
              object: "chat.completion.chunk",
              created,
              model: model.id,
              choices: [{ index: 0, delta, finish_reason: finish }],
              ...extra,
            })}\n\n`
          );
        chunk({ role: "assistant", content: "" }, null);
        if (toolCall) {
          chunk({ tool_calls: [{ index: 0, ...toolCall }] }, null);
          chunk({}, "tool_calls");
        } else {
          for (const piece of answer.match(/.{1,12}/gs) ?? []) chunk({ content: piece }, null);
          chunk({}, truncated ? "length" : "stop");
        }
        const wantsUsage =
          (b.stream_options as { include_usage?: unknown } | undefined)?.include_usage === true;
        if (wantsUsage) {
          res.write(
            `data: ${JSON.stringify({ id, object: "chat.completion.chunk", created, model: model.id, choices: [], usage })}\n\n`
          );
        }
        res.write("data: [DONE]\n\n");
        res.end();
        return;
      }

      return send(res, {
        status: 200,
        body: {
          id,
          object: "chat.completion",
          created,
          model: model.id,
          choices: [
            {
              index: 0,
              message: toolCall
                ? { role: "assistant", content: null, tool_calls: [toolCall] }
                : { role: "assistant", content: answer },
              finish_reason: toolCall ? "tool_calls" : truncated ? "length" : "stop",
            },
          ],
          usage,
        },
      });
    }

    // ---- POST /v1/images/generations, POST /v1/images/edits
    if (method === "POST" && (route === "/images/generations" || route === "/images/edits")) {
      const edit = route === "/images/edits";
      const here = `/v1${route}`;
      if (edit && !(headers["content-type"] ?? "").includes("application/json")) {
        return send(
          res,
          openAiError(
            400,
            "invalid_request_error",
            "This endpoint accepts JSON. Pass 'image' as an https:// URL or a data: base64 URI. To upload a raw file, use POST /v1/files first."
          )
        );
      }
      const b = json();
      if (!b) return badJson();
      if (typeof b.model !== "string" || !b.model) return modelRequired();
      const model = findModel(b.model);
      if (!model || model.kunavo.endpoint !== (edit ? "image_edit" : "image")) {
        return send(
          res,
          openAiError(404, "not_found_error", notAvailable(b.model, here, edit ? "Image-edit model" : "Model"))
        );
      }
      if ((typeof b.prompt !== "string" || b.prompt.length === 0) && !b.input) {
        return send(
          res,
          openAiError(400, "invalid_request_error", "'prompt' (or raw 'input') is required", "prompt")
        );
      }
      // An image or a mask the model does not take, or a tier it does not
      // have, before the key and before anything is held (imageRequestFault,
      // imageEditRequestFault).
      const fault = (edit ? imageEditInputFault(model, b) : imageGenerationInputFault(model, b)) ?? tierFault(model, b);
      if (fault) return send(res, openAiError(400, "invalid_request_error", fault.message, fault.param));
      // Async: `async: true`, or a webhook to deliver the result to, which is
      // refused if it is not an https URL. A key is read only then: a request
      // that holds the connection hands back no task that a repeat of it
      // could find, and one that sends a key is refused.
      const webhook = readWebhookUrl(b.webhook_url);
      if (webhook.fault) return send(res, openAiError(400, "invalid_request_error", webhook.fault.message, webhook.fault.param));
      const wantsTask = b.async === true || webhook.url !== null;
      if (!wantsTask && (headers["idempotency-key"] ?? "").trim().length > 0) {
        return send(res, syncKeyFault(`POST ${here} with "async": true`));
      }
      const keyRead = readIdempotencyKey(headers);
      if (keyRead.fault) return send(res, keyRead.fault);
      const keyed = {
        endpoint: (edit ? "images_edits" : "images_generations") as KeyedEndpoint,
        idempotencyKey: keyRead.key,
        requestDigest: keyRead.key ? requestDigest(b) : null,
      };
      // Before the source images are looked at, as the edit route answers a
      // repeat before it hosts them again.
      if (keyRead.key) {
        const repeat = repeatOf(keyRead.key, { endpoint: keyed.endpoint, model: model.id, digest: keyed.requestDigest! });
        if (repeat) return send(res, repeat);
      }
      if (edit) {
        const hasImage = typeof b.image === "string" && b.image.length > 0;
        const hasList = Array.isArray(b.image_urls) && b.image_urls.some((u) => typeof u === "string" && u);
        if (!hasImage && !hasList && !b.input) {
          return send(
            res,
            openAiError(
              400,
              "invalid_request_error",
              "At least one image is required: pass 'image' (URL) or 'image_urls' (array of URLs)",
              "image"
            )
          );
        }
        const refs = [
          ...(hasImage ? [b.image as string] : []),
          ...(Array.isArray(b.image_urls) ? (b.image_urls as unknown[]) : []),
          ...(typeof b.mask === "string" ? [b.mask] : []),
        ].filter((u): u is string => typeof u === "string");
        for (const ref of refs) {
          if (!/^https?:\/\//i.test(ref) && !ref.startsWith("data:")) {
            return send(
              res,
              openAiError(400, "invalid_request_error", "Image must be an https:// URL or a data: base64 URI", "image")
            );
          }
        }
      }
      if (!admit(model, b)) return;
      if (wantsTask) {
        // 200 for a new task as for a repeat: the image routes answer both so.
        const task = newTask("image", "img_", model, b, keyed, edit ? editSources(b) : [], holdOf(model, b));
        return send(res, { status: 200, body: serialize(task, true) });
      }
      const url = `https://files.kunavo.com/stand-in/${taskId("sync_")}.png`;
      return send(res, { status: 200, body: { created: Math.floor(Date.now() / 1000), data: [{ url }] } });
    }

    // ---- POST /v1/videos, POST /v1/audio/music/jobs
    if (method === "POST" && (route === "/videos" || route === "/audio/music/jobs")) {
      const video = route === "/videos";
      const here = `/v1${route}`;
      const b = json();
      if (!b) return badJson();
      if (typeof b.model !== "string" || !b.model) return modelRequired();
      const model = findModel(b.model);
      if (!model || model.kunavo.endpoint !== (video ? "video" : "audio_music")) {
        return send(res, openAiError(404, "not_found_error", notAvailable(b.model, here)));
      }
      if (typeof b.prompt !== "string" || b.prompt.length === 0) {
        if (!video || !b.input) {
          return send(
            res,
            openAiError(
              400,
              "invalid_request_error",
              video ? "'prompt' (or raw 'input') is required" : "'prompt' is required",
              "prompt"
            )
          );
        }
      }
      if (video) {
        if (b.image_mode !== undefined && b.image_mode !== "frame" && b.image_mode !== "reference") {
          return send(
            res,
            openAiError(400, "invalid_request_error", 'image_mode must be "frame" or "reference"', "image_mode")
          );
        }
        // videoRequestFault: the images first, then the clip length, then the tier.
        const brought = videoInputFault(model, b);
        if (brought) return send(res, openAiError(400, "invalid_request_error", brought.message, brought.param));
        // clipLengthFault, with the model's range as GET /v1/models lists it.
        const range = model.kunavo.duration_seconds;
        if (model.kunavo.billing?.unit === "per_second" && range && b.duration !== undefined && b.duration !== null) {
          const d = b.duration;
          if (typeof d !== "number" || !Number.isInteger(d) || d < range.min || d > range.max) {
            return send(
              res,
              openAiError(
                400,
                "invalid_request_error",
                `'duration' must be a whole number of seconds from ${range.min} to ${range.max} on ${model.id}. Leave it out for 5 seconds.`,
                "duration"
              )
            );
          }
        }
        const tier = tierFault(model, b);
        if (tier) return send(res, openAiError(400, "invalid_request_error", tier.message, tier.param));
      }
      const webhook = readWebhookUrl(b.webhook_url);
      if (webhook.fault) return send(res, openAiError(400, "invalid_request_error", webhook.fault.message, webhook.fault.param));
      const keyRead = readIdempotencyKey(headers);
      if (keyRead.fault) return send(res, keyRead.fault);
      const keyed = {
        endpoint: (video ? "video_generations" : "audio_music") as KeyedEndpoint,
        idempotencyKey: keyRead.key,
        requestDigest: keyRead.key ? requestDigest(b) : null,
      };
      if (keyRead.key) {
        const repeat = repeatOf(keyRead.key, { endpoint: keyed.endpoint, model: model.id, digest: keyed.requestDigest! });
        if (repeat) return send(res, repeat);
      }
      if (!admit(model, b)) return;
      const task = newTask(
        video ? "video" : "music",
        video ? "vid_" : "msc_",
        model,
        b,
        keyed,
        video ? videoSources(b) : [],
        holdOf(model, b)
      );
      return send(res, { status: 202, body: serialize(task, true) });
    }

    // ---- GET /v1/images/{id}, /v1/videos/{id}, /v1/audio/music/jobs/{id}
    const poll =
      method === "GET"
        ? ([
            ["/images/", "img_", "Image"],
            ["/videos/", "vid_", "Video"],
            ["/audio/music/jobs/", "msc_", "Music task"],
          ] as const).find(([prefix]) => route.startsWith(prefix))
        : undefined;
    if (poll) {
      const [prefix, idPrefix, noun] = poll;
      const id = decodeURIComponent(route.slice(prefix.length));
      const task = id.startsWith(idPrefix) && id.length >= idPrefix.length + 8 ? state.tasks.get(id) : undefined;
      if (!task) return send(res, openAiError(404, "not_found_error", `${noun} '${id}' not found`));
      task.polls += 1;
      return send(res, { status: 200, body: serialize(task) });
    }

    // ---- everything else under /v1: lib/missing-v1.ts, unknownV1Body
    const full = `/v1${route}`.replace(/\/+$/, "");
    const near = suggestV1Endpoint(full);
    return send(res, {
      status: 404,
      body: {
        error: {
          message:
            `No such endpoint: ${method} ${full}.` +
            (near ? ` Closest endpoint Kunavo serves: ${near}.` : "") +
            " Endpoints are listed at https://kunavo.com/docs",
          type: "invalid_request_error",
          code: "unknown_url",
          param: null,
        },
      },
    });
  }

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  state.origin = `http://127.0.0.1:${port}`;
  state.url = `${state.origin}/v1`;
  state.close = () =>
    new Promise<void>((resolve) => {
      server.closeAllConnections();
      server.close(() => resolve());
    });
  return state;
}

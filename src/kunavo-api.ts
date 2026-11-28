/**
 * What the image and video models share: how the Kunavo API reports an error,
 * what a generation task looks like, and how a file the caller passes becomes
 * something the API takes.
 */

import { APICallError } from "@ai-sdk/provider";
import {
  convertToBase64,
  createJsonErrorResponseHandler,
  delay,
  type FetchFunction,
} from "@ai-sdk/provider-utils";
import { z } from "zod/v4";

/** What every model of the provider is built with. */
export type KunavoModelConfig = {
  /** "kunavo.image", "kunavo.video": the name the AI SDK logs. */
  provider: string;
  baseURL: string;
  headers: () => Record<string, string | undefined>;
  fetch?: FetchFunction;
};

/** A task the API has just created, as `onTaskCreated` is told of it. */
export type KunavoTaskCreated = {
  /** `img_…` or `vid_…`: what GET /v1/images/{id} or /v1/videos/{id} takes. */
  id: string;
  model: string;
};

/** Per-model settings of an image or video model. */
export type KunavoTaskSettings = {
  /**
   * Called as soon as the API has created a task, before it is awaited, once
   * for each task. A task is generated and charged whether or not this
   * process is still there to collect it: a caller that may stop waiting (an
   * abort, a time limit, a crash) can keep the id and read the result later.
   * What it throws, or rejects with, is ignored.
   */
  onTaskCreated?: (task: KunavoTaskCreated) => unknown;
};

/**
 * Every non-2xx answer of the API:
 *   {"error":{"message":"...","type":"...","code":"...","param":null}}
 * A wallet refusal (402) adds balance_usd, needed_usd, topup_url and
 * auto_recharge_url; they are kept on the error's `data`.
 */
export const kunavoErrorSchema = z.object({
  error: z.looseObject({
    message: z.string(),
    type: z.string().nullish(),
    code: z.union([z.string(), z.number()]).nullish(),
    param: z.string().nullish(),
  }),
});

export type KunavoErrorData = z.infer<typeof kunavoErrorSchema>;

export const kunavoFailedResponseHandler = createJsonErrorResponseHandler({
  errorSchema: kunavoErrorSchema,
  errorToMessage: (data) => data.error.message,
});

/**
 * An image or video task, as POST and GET return it. `status` is read as any
 * string: one this code does not know is a task that is not finished yet,
 * not an answer it cannot parse.
 */
export const kunavoTaskSchema = z.looseObject({
  id: z.string(),
  status: z.string(),
  model: z.string().nullish(),
  output: z
    .looseObject({
      url: z.string().nullish(),
      urls: z.array(z.string()).nullish(),
      duration_seconds: z.number().nullish(),
      resolution: z.string().nullish(),
      archived: z.boolean().nullish(),
    })
    .nullish(),
  error: z.looseObject({ code: z.string().nullish(), message: z.string().nullish() }).nullish(),
  stalled: z.boolean().nullish(),
});

export type KunavoTask = z.infer<typeof kunavoTaskSchema>;

/** The result files of a completed task. */
export function taskUrls(task: KunavoTask): string[] {
  const out = task.output;
  if (!out) return [];
  if (Array.isArray(out.urls) && out.urls.length > 0) return out.urls.filter((u) => u.length > 0);
  return typeof out.url === "string" && out.url.length > 0 ? [out.url] : [];
}

/**
 * A file as the API takes a source image: a URL as it is, bytes or base64 as
 * a `data:` URI, which the API hosts itself.
 */
export function toImageReference(
  file:
    | { type: "url"; url: string }
    | { type: "file"; mediaType: string; data: string | Uint8Array }
): string {
  if (file.type === "url") return file.url;
  return `data:${file.mediaType};base64,${convertToBase64(file.data)}`;
}

/**
 * Whether an error is the API saying no before it did anything: an HTTP
 * answer with a 4xx status. Then no task exists and nothing was charged, and
 * the error is passed on as it is (the AI SDK retries the ones that are worth
 * retrying, such as 429).
 *
 * Anything else that goes wrong on a submit leaves it unknown whether the
 * task was created: no answer at all, a 5xx (the route can fail after it
 * made the task), a 200 whose body was cut. So does a 409
 * `idempotency_key_in_use` (keyInUse), although it is a 4xx: another request
 * under the same key is still being submitted, and it may make the task.
 */
export function refusedBeforeCreation(error: unknown): boolean {
  return (
    APICallError.isInstance(error) &&
    error.statusCode != null &&
    error.statusCode >= 400 &&
    error.statusCode < 500 &&
    !keyInUse(error)
  );
}

/**
 * Whether an error is an answer of the API's task submits that made
 * nothing: 503 upstream_unavailable (the provider has not been confirming
 * tasks, and the submit was not sent to it), or 504 upstream_timeout, which a
 * gateway from before 2026-10-19 gives for a submit the provider did not
 * confirm in time (none was recorded, nothing is charged; the gateway now
 * answers such a submit with its task). Each asks for the request again in a
 * minute, under the same key or none.
 */
export function madeNothing(error: unknown): boolean {
  if (!APICallError.isInstance(error)) return false;
  const code = (error.data as { error?: { code?: unknown } } | undefined)?.error?.code;
  return (
    (error.statusCode === 504 && code === "upstream_timeout") ||
    (error.statusCode === 503 && code === "upstream_unavailable")
  );
}

/** The API's 409 for a key that another request is still being submitted under. */
export function keyInUse(error: APICallError): boolean {
  if (error.statusCode !== 409) return false;
  const body = error.data as { error?: { code?: unknown } } | undefined;
  return body?.error?.code === "idempotency_key_in_use";
}

/** The longest Idempotency-Key the API takes; it refuses a longer one with a 400. */
export const MAX_KEY_LENGTH = 128;

/** The Idempotency-Key among a call's headers, named in any case, or null. */
export const idempotencyKeyOf = (headers: Record<string, string | undefined> | undefined): string | null => {
  for (const [name, value] of Object.entries(headers ?? {})) {
    if (name.toLowerCase() === "idempotency-key" && value) return value;
  }
  return null;
};

/** The key of one of a call's tasks: the call's own for a single one, with a number after it for several. */
export const keyOfTask = (base: string, index: number, count: number): string =>
  count === 1 ? base : `${base}:${index + 1}`;

/**
 * The refusal, before anything is sent, of a call key the API would refuse
 * on one of the call's `count` submits: one that is longer than
 * MAX_KEY_LENGTH with the number of the last task after it. Null when it
 * fits.
 */
export function keyTooLong(base: string, count: number, noun: "image" | "video"): Error | null {
  if (keyOfTask(base, count - 1, count).length <= MAX_KEY_LENGTH) return null;
  return new Error(
    `Kunavo takes an Idempotency-Key of at most ${MAX_KEY_LENGTH} characters and refuses a longer one` +
      (count > 1 ? `; for ${count} ${noun}s the key is given a number after it` : "") +
      ". Use a shorter key. Nothing was sent."
  );
}

/** A call's headers without its Idempotency-Key: each submit is given a key of its own, and a poll has no use for one. */
export function withoutIdempotencyKey(
  headers: Record<string, string | undefined> | undefined
): Record<string, string | undefined> | undefined {
  if (!headers) return headers;
  return Object.fromEntries(
    Object.entries(headers).filter(([k]) => k.toLowerCase() !== "idempotency-key")
  );
}

/**
 * The error for a submit whose outcome is not known, and that carried no
 * idempotency key (a video start made without one). It is not retryable: a
 * submit that did arrive would be made, and charged, a second time.
 */
export function submitOutcomeUnknown(opts: {
  cause: unknown;
  url: string;
  requestBodyValues: unknown;
}): APICallError {
  const status = APICallError.isInstance(opts.cause) ? opts.cause.statusCode : undefined;
  const what =
    status == null
      ? "The Kunavo API did not answer this request"
      : `The Kunavo API answered this request with ${status}`;
  return new APICallError({
    message:
      `${what}, so it is not known whether the task was created. ` +
      "It was not sent again, because a second submit would be charged as a second task. " +
      "The API has no way to ask which it was: this request carried no idempotency key, and usage " +
      "(GET /v1/usage) only counts a task once it has finished, as one more request of that model in that hour.",
    url: opts.url,
    requestBodyValues: opts.requestBodyValues,
    statusCode: status,
    cause: opts.cause,
    isRetryable: false,
  });
}

/**
 * Whether a failed poll says nothing about the task: no answer, a 5xx, or a
 * 429. The task is then as far as it was, and the poll is tried again. A 4xx
 * is an answer (the key was refused, the task is not this account's).
 */
export function pollSaidNothing(error: unknown): boolean {
  // Cut off, by a time limit that is not the caller's cancellation.
  if (isCutOff(error)) return true;
  if (!APICallError.isInstance(error)) return false;
  const status = error.statusCode;
  return status == null || status >= 500 || status === 429 || status === 408;
}

/**
 * Whether a call ended because its caller cancelled it. Only the caller's own
 * signal says so. An AbortError or TimeoutError with that signal still open
 * comes from somewhere else (a `fetch` of the caller's that gives each
 * request its own time limit), and is one request that got no answer.
 */
export const isAbort = (_error: unknown, signal?: AbortSignal): boolean => signal?.aborted === true;

const ABORT_NAMES = new Set(["AbortError", "TimeoutError", "ResponseAborted"]);

/** An error a request ends with when it is cut off, whoever cut it. */
export const isCutOff = (error: unknown): boolean =>
  error instanceof Error && ABORT_NAMES.has(error.name);

/**
 * The caller's cancellation, when tasks had already been created. Still an
 * AbortError by its name, which is what the AI SDK and callers go by, and it
 * says which tasks go on without the caller: they are charged if they
 * complete.
 */
export function abortedAfterCreation(opts: {
  cause: unknown;
  kind: "Image" | "Video";
  taskIds: string[];
  readAt: (id: string) => string;
  /** Submits that were on their way when the call was cancelled, and the keys they carried if any. */
  unanswered?: { count: number; keys?: string[] };
}): Error {
  const kind = opts.kind.toLowerCase();
  const many = opts.taskIds.length > 1;
  const parts: string[] = [];
  if (opts.taskIds.length > 0) {
    parts.push(
      `The call was cancelled after ${kind} task${many ? "s" : ""} ${opts.taskIds.join(", ")} ` +
        `${many ? "were" : "was"} created. ${many ? "They go" : "It goes"} on, and ${many ? "are" : "is"} charged ` +
        `if ${many ? "they complete" : "it completes"}: read ${many ? "them" : "it"} at ` +
        `${opts.taskIds.map((id) => `GET ${opts.readAt(id)}`).join(", ")}.`
    );
  } else {
    parts.push("The call was cancelled.");
  }
  const cut = opts.unanswered?.count ?? 0;
  if (cut > 0) {
    const keys = opts.unanswered?.keys ?? [];
    parts.push(
      `${cut} ${kind} submit${cut > 1 ? "s were" : " was"} on ${cut > 1 ? "their" : "its"} way and had not been answered: ` +
        `it is not known whether ${cut > 1 ? "they" : "it"} made ${cut > 1 ? "tasks" : "a task"}` +
        (keys.length > 0
          ? `. Sent again under ${keys.length > 1 ? "their keys" : "its key"} (${keys.join(", ")}), each gets the task it made, if it made one.`
          : `, and ${cut > 1 ? "they" : "it"} carried no key to ask with.`)
    );
  }
  const error = new Error(parts.join(" "), { cause: opts.cause });
  error.name = "AbortError";
  return Object.assign(error, {
    taskIds: opts.taskIds,
    ...(cut > 0 ? { unansweredSubmits: cut } : {}),
    ...(opts.unanswered?.keys?.length ? { idempotencyKeys: opts.unanswered.keys } : {}),
  });
}

/**
 * A gate that lets `limit` pieces of work run at a time. Submits go through
 * one, so that a call for many images does not open as many connections at
 * once; the waiting that follows a submit does not.
 */
export function limiter(limit: number): <T>(work: () => Promise<T>) => Promise<T> {
  let running = 0;
  const waiting: Array<() => void> = [];
  return async (work) => {
    if (running >= limit) await new Promise<void>((resolve) => waiting.push(resolve));
    running += 1;
    try {
      return await work();
    } finally {
      running -= 1;
      waiting.shift()?.();
    }
  };
}

/** How many submits of one call are under way at a time. */
export const SUBMITS_AT_ONCE = 4;

/**
 * A submit, once more when the API answers that there are too many requests
 * (429). That answer comes before anything is made, so sending it again makes
 * nothing twice. The wait is what the answer asks for, ten seconds at most.
 */
export async function overRateLimit<T>(submit: () => Promise<T>, abortSignal?: AbortSignal): Promise<T> {
  try {
    return await submit();
  } catch (error) {
    if (!APICallError.isInstance(error) || error.statusCode !== 429 || abortSignal?.aborted) throw error;
    const asked = Number(error.responseHeaders?.["retry-after"]);
    await delay(Number.isFinite(asked) && asked > 0 ? Math.min(asked * 1000, 10_000) : 1_000, { abortSignal });
    return submit();
  }
}

/** Tell the caller's hook of a task, whatever the hook does with it. */
export function tellOfTask(settings: KunavoTaskSettings, told: Set<string>, task: KunavoTaskCreated): void {
  // A start that is repeated under its idempotency key gets the same task
  // back; the hook hears of it once.
  if (told.has(task.id)) return;
  told.add(task.id);
  try {
    const result = settings.onTaskCreated?.(task);
    // A hook that returns a promise and lets it reject must not become an
    // unhandled rejection of the caller's process.
    if (result != null && typeof (result as PromiseLike<unknown>).then === "function") {
      (result as PromiseLike<unknown>).then(undefined, () => {});
    }
  } catch {
    // A hook that throws must not cost the caller the result.
  }
}

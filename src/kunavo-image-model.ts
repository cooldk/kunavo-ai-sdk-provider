/**
 * A Kunavo image model for the AI SDK's `generateImage`.
 *
 * The API returns an image as a URL, and its synchronous form holds the
 * request open for as long as the model takes (up to nine minutes), which is
 * longer than many runtimes let a request live. So an image is submitted as a
 * task (`async: true`), polled on GET /images/{id}, and its file downloaded:
 * the AI SDK takes image bytes, and the URL is returned beside them in
 * `providerMetadata.kunavo.images`.
 *
 * With files in the prompt the same model object calls POST /images/edits,
 * which is where the models that edit an image are served.
 *
 * THE RULE THIS FILE IS WRITTEN AROUND. A task that exists is generated and
 * charged whether or not anyone collects it. The AI SDK retries `doGenerate`
 * as a whole when it throws a retryable error, and it gives an image call no
 * Idempotency-Key (a video start it gives one), so a second `doGenerate`
 * would be a second paid image. So:
 *
 *  - every submit carries an Idempotency-Key, which the image endpoints read
 *    on a submit with `async: true`: the call's key (an `Idempotency-Key`
 *    header of the caller's, or one made here for the call), with the image's
 *    number after it when the call asks for more than one. The API answers a
 *    key it has seen on the account with the task it made for it, and makes
 *    one only if there is none;
 *  - a submit whose outcome is not known (no answer, a 5xx, a cut body, a
 *    409 for a key that another request is still being submitted under) is
 *    sent again under its key here, SUBMIT_TRIES in all: a retry of the
 *    SDK's would come without the key this code made. What is still not
 *    known after that is a non-retryable error that names the call's key,
 *    under which the same call sent again gets the images the API made. Only
 *    a 4xx, which the API answers before it makes anything, is passed on for
 *    the SDK to retry or not. A 503 of the task submits (or an older
 *    gateway's 504) that says the try made nothing (madeNothing) is sent
 *    again the same way, and when every try was answered so the error says
 *    that nothing was made;
 *  - once a task has been created, nothing retryable leaves `doGenerate`. A
 *    poll that fails says nothing about the task and is tried again until
 *    the time limit; the download is tried again; and what still fails is a
 *    non-retryable error that names the task and, if there is one, its URL;
 *  - several images in one call are several tasks, and one of them failing
 *    does not throw the others away: they are returned, with a warning for
 *    the one that failed. That holds because the whole of a call's `n` is
 *    made in one `doGenerate` (see `maxImagesPerCall`): the AI SDK joins
 *    several `doGenerate` calls all-or-nothing;
 *  - the caller's cancellation is passed on as one, and names the tasks that
 *    were created before it, and the keys of the submits it cut off: they go
 *    on, and are charged.
 */

import { APICallError, type ImageModelV4, type SharedV4Warning } from "@ai-sdk/provider";
import {
  combineHeaders,
  createBinaryResponseHandler,
  createJsonResponseHandler,
  createStatusCodeErrorResponseHandler,
  delay,
  getFromApi,
  parseProviderOptions,
  postJsonToApi,
} from "@ai-sdk/provider-utils";
import { z } from "zod/v4";
import {
  abortedAfterCreation,
  idempotencyKeyOf,
  isAbort,
  keyOfTask,
  keyTooLong,
  kunavoFailedResponseHandler,
  kunavoTaskSchema,
  limiter,
  madeNothing,
  overRateLimit,
  pollSaidNothing,
  refusedBeforeCreation,
  SUBMITS_AT_ONCE,
  taskUrls,
  tellOfTask,
  toImageReference,
  withoutIdempotencyKey,
  type KunavoModelConfig,
  type KunavoTask,
  type KunavoTaskSettings,
} from "./kunavo-api.js";

/** `providerOptions.kunavo` of a `generateImage` call. */
export const kunavoImageOptionsSchema = z.object({
  /**
   * Resolution tier of a model that has them, e.g. "2K". It sets the price.
   * A tier id is matched in any case; any other value is refused with a 400
   * before anything is charged.
   */
  resolution: z.string().optional(),
  /** Render-speed tier of a model priced by it, e.g. "TURBO". */
  renderingSpeed: z.string().optional(),
  /** First wait between polls of the task, in ms. Default 3000; it grows to 15 s. */
  pollIntervalMs: z.number().positive().optional(),
  /** How long to wait for the task before giving up, in ms. Default 600000. */
  pollTimeoutMs: z.number().positive().optional(),
});

export type KunavoImageOptions = z.infer<typeof kunavoImageOptionsSchema>;

/** Settings of `kunavo.image(id, settings)`. */
export type KunavoImageSettings = KunavoTaskSettings;

const DEFAULT_POLL_INTERVAL_MS = 3_000;
const MAX_POLL_INTERVAL_MS = 15_000;
const DEFAULT_POLL_TIMEOUT_MS = 600_000;
/** Tries of a result's download, a moment apart. */
const DOWNLOAD_TRIES = 3;
/** Tries of a submit whose outcome is not known, all under the image's one key. */
const SUBMIT_TRIES = 3;
/** The wait before a submit's second try, doubled before its third, unless the answer asks for another (10 s at most). */
const RESEND_DELAY_MS = 500;

type CallOptions = Parameters<ImageModelV4["doGenerate"]>[0];
type CallResult = Awaited<ReturnType<ImageModelV4["doGenerate"]>>;

/** One image that was made. */
type Made = {
  bytes: Uint8Array;
  url: string;
  taskId: string;
  archived: boolean;
  idempotencyKey: string;
  responseHeaders: Record<string, string> | undefined;
};

/** The key an image of a call is submitted under, and the call's, from which it is made. */
type Keyed = { key: string; callKey: string };

/** The errors of submits whose outcome was still not known after their tries. */
const notKnown = new WeakSet<object>();

export class KunavoImageModel implements ImageModelV4 {
  readonly specificationVersion = "v4";
  /**
   * How many images one `doGenerate` makes: as many as are asked for. Each
   * is a task of its own, and they are kept in one call so that one failing
   * does not lose the others. Were this a small number, the AI SDK would
   * split a larger `n` over several calls and throw every result away when
   * one of the calls failed.
   */
  readonly maxImagesPerCall = Number.MAX_SAFE_INTEGER;

  constructor(
    readonly modelId: string,
    private readonly config: KunavoModelConfig,
    private readonly settings: KunavoImageSettings = {}
  ) {}

  get provider(): string {
    return this.config.provider;
  }

  async doGenerate(options: CallOptions): Promise<CallResult> {
    const { prompt, n, size, aspectRatio, seed, files, mask, providerOptions, abortSignal } = options;
    const warnings: SharedV4Warning[] = [];
    const started = new Date();

    const kunavo =
      (await parseProviderOptions({
        provider: "kunavo",
        providerOptions,
        schema: kunavoImageOptionsSchema,
      })) ?? {};

    if (seed != null) warnings.push({ type: "unsupported", feature: "seed" });
    if (size != null && aspectRatio != null) {
      warnings.push({
        type: "unsupported",
        feature: "aspectRatio",
        details: "size and aspectRatio were both given; size was sent.",
      });
    }

    const sources = (files ?? []).map(toImageReference);
    const editing = sources.length > 0;
    if (mask != null && !editing) {
      warnings.push({
        type: "unsupported",
        feature: "mask",
        details: "A mask needs a source image; it was not sent.",
      });
    }

    // The call's key: the caller's, or one made for this call, which no other
    // call has. Each image is submitted under it, with its number after it
    // when there are several. A key the API would refuse is refused here,
    // before anything is sent.
    const count = Math.max(1, Math.floor(n));
    const callersKey = idempotencyKeyOf(options.headers);
    const tooLong = callersKey != null ? keyTooLong(callersKey, count, "image") : null;
    if (tooLong) throw tooLong;
    const callKey = callersKey ?? `kunavo_img_${crypto.randomUUID()}`;

    // What the model takes (several images, a mask) is the API's to say: it
    // refuses what the model does not take with a 400 that names the field,
    // before anything is made, and that answer is passed on as it is.

    // The API reads a shape as "WxH" or as a ratio, under the one name.
    const shape = size ?? aspectRatio;
    const body: Record<string, unknown> = {
      model: this.modelId,
      prompt: prompt ?? "",
      ...(shape != null ? { size: shape } : {}),
      ...(kunavo.resolution != null ? { resolution: kunavo.resolution } : {}),
      ...(kunavo.renderingSpeed != null ? { rendering_speed: kunavo.renderingSpeed } : {}),
      // One source goes as `image`, several as `image_urls` alone. Sending
      // the first under both names would give it to the model twice: the API
      // hosts each inline image separately and can no longer tell that two
      // of them are the same picture.
      ...(editing ? (sources.length === 1 ? { image: sources[0] } : { image_urls: sources }) : {}),
      ...(editing && mask != null ? { mask: toImageReference(mask) } : {}),
      async: true,
    };

    const url = `${this.config.baseURL}${editing ? "/images/edits" : "/images/generations"}`;
    // Each submit is given its own key; a poll has no use for one.
    const headers = combineHeaders(this.config.headers(), withoutIdempotencyKey(options.headers));
    const wait = {
      headers,
      abortSignal,
      intervalMs: kunavo.pollIntervalMs ?? DEFAULT_POLL_INTERVAL_MS,
      timeoutMs: kunavo.pollTimeoutMs ?? DEFAULT_POLL_TIMEOUT_MS,
    };

    const gate = limiter(SUBMITS_AT_ONCE);
    /** The tasks this call has created, as they are created, and the keys of the submits a cancellation cut off. */
    const call = { gate, created: [] as string[], told: new Set<string>(), cutOff: [] as string[] };
    const outcomes = await Promise.allSettled(
      Array.from({ length: count }, (_, index) =>
        this.one(url, body, { key: keyOfTask(callKey, index, count), callKey }, wait, call)
      )
    );
    const { created } = call;

    const made = outcomes.flatMap((o) => (o.status === "fulfilled" ? [o.value] : []));
    const failures = outcomes.flatMap((o) => (o.status === "rejected" ? [o.reason as unknown] : []));

    if (abortSignal?.aborted) {
      // Cancelled by the caller. What was created before that goes on, and
      // the error says which tasks those are, and the keys of the submits
      // that were on their way.
      throw created.length > 0 || call.cutOff.length > 0
        ? abortedAfterCreation({
            cause: failures[0] ?? abortSignal.reason,
            kind: "Image",
            taskIds: created,
            readAt: (id) => this.taskUrl(id),
            unanswered: { count: call.cutOff.length, keys: call.cutOff },
          })
        : (failures[0] ?? abortSignal.reason);
    }

    const unknown = failures.filter((f) => typeof f === "object" && f !== null && notKnown.has(f));
    /** What finds the images whose submit went unanswered: the same call, under the call's key. */
    const findThem =
      ` Sent again with the same arguments and the header "Idempotency-Key: ${callKey}", the call gets ` +
      "each image the API made under it, and makes only what is missing.";

    if (made.length === 0) {
      // Nothing to return. Once a task of this call exists, or may exist,
      // nothing retryable may leave: the AI SDK would run the whole call
      // again, and the images of it that were made would be made a second
      // time. That is told by what the call did, not by what an error looks
      // like: a task that was created and then could not be read fails with
      // a 404 of its own.
      const open = failures.filter((f) => !refusedBeforeCreation(f));
      if (created.length === 0 && open.length === 0) throw failures[0];
      if (failures.length === 1) throw failures[0];
      const reason = (f: unknown) => (f instanceof Error ? f.message : String(f));
      throw new APICallError({
        message:
          `None of the ${count} images could be returned. ` +
          failures.map((f, i) => `(${i + 1}) ${reason(f)}`).join(" ") +
          (created.length > 0
            ? ` Created, and charged if they complete: ${created.join(", ")}. Read them instead of generating again.`
            : "") +
          (unknown.length > 0 ? findThem : ""),
        url,
        requestBodyValues: redact(body),
        cause: open[0] ?? failures[0],
        isRetryable: false,
        data: { taskIds: created, ...(unknown.length > 0 ? { idempotencyKey: callKey } : {}) },
      });
    }

    outcomes.forEach((o, i) => {
      if (o.status !== "rejected") return;
      const reason = o.reason instanceof Error ? o.reason.message : String(o.reason);
      const maybe = typeof o.reason === "object" && o.reason !== null && notKnown.has(o.reason);
      warnings.push({
        type: "other",
        message: maybe
          ? `Image ${i + 1} of ${count} may have been made, and is missing from the result: ${reason}`
          : `Image ${i + 1} of ${count} could not be made and is missing from the result: ${reason}`,
      });
    });
    if (made.some((m) => !m.archived)) {
      warnings.push({
        type: "other",
        message:
          "An image could not be archived by Kunavo: its URL in providerMetadata is the model provider's temporary one.",
      });
    }

    return {
      images: made.map((m) => m.bytes),
      warnings,
      providerMetadata: {
        kunavo: {
          images: made.map((m) => ({
            url: m.url,
            taskId: m.taskId,
            archived: m.archived,
            idempotencyKey: m.idempotencyKey,
          })),
        },
      },
      response: {
        timestamp: started,
        modelId: this.modelId,
        headers: made[0]!.responseHeaders,
      },
    };
  }

  /** One image: submit, wait, download. */
  private async one(
    url: string,
    body: Record<string, unknown>,
    keyed: Keyed,
    wait: {
      headers: Record<string, string | undefined>;
      abortSignal?: AbortSignal;
      intervalMs: number;
      timeoutMs: number;
    },
    call: {
      gate: <T>(work: () => Promise<T>) => Promise<T>;
      created: string[];
      told: Set<string>;
      cutOff: string[];
    }
  ): Promise<Made> {
    let submitted: { value: KunavoTask; responseHeaders?: Record<string, string> };
    // Whether the request went out at all: a call cancelled while this
    // submit was still waiting its turn has sent nothing.
    let sent = false;
    try {
      submitted = await call.gate(() => {
        wait.abortSignal?.throwIfAborted();
        sent = true;
        return this.submit(url, body, keyed, wait);
      });
    } catch (error) {
      // Cut off on its way: it may have arrived, and its key finds out.
      if (isAbort(error, wait.abortSignal) && sent) call.cutOff.push(keyed.key);
      throw error;
    }

    const id = submitted.value.id;
    call.created.push(id);
    tellOfTask(this.settings, call.told, { id, model: this.modelId });

    // From here the task exists. Whatever goes wrong is told with its id,
    // and never in a way the AI SDK would answer by submitting again. (The
    // caller's own cancellation is gathered up by doGenerate, with the ids
    // of every task of the call.)
    let task: KunavoTask;
    try {
      task = await this.waitFor(submitted.value, wait);
    } catch (error) {
      if (isAbort(error, wait.abortSignal)) throw error;
      throw this.afterCreation(id, error, "could not be followed to its result");
    }

    if (task.status === "failed") {
      throw new APICallError({
        message: `Image task ${id} failed: ${task.error?.message ?? "no reason given"}. A failed task is not charged.`,
        url: this.taskUrl(id),
        requestBodyValues: redact(body),
        isRetryable: false,
        data: task,
      });
    }

    const fileUrl = taskUrls(task)[0];
    if (!fileUrl) {
      throw new APICallError({
        message: `Image task ${id} completed without a file.`,
        url: this.taskUrl(id),
        requestBodyValues: redact(body),
        isRetryable: false,
        data: task,
      });
    }

    let bytes: Uint8Array;
    try {
      bytes = await this.download(fileUrl, wait.abortSignal);
    } catch (error) {
      if (isAbort(error, wait.abortSignal)) throw error;
      throw this.afterCreation(id, error, `completed, and its file is at ${fileUrl}, but could not be downloaded`);
    }

    return {
      bytes,
      url: fileUrl,
      taskId: id,
      archived: task.output?.archived !== false,
      idempotencyKey: keyed.key,
      responseHeaders: submitted.responseHeaders,
    };
  }

  /**
   * One image's submit, under its key. A try whose outcome is not known is
   * followed by another under the same key, SUBMIT_TRIES in all: the API
   * answers a key it has seen with the task it made for it, and makes one
   * only if there is none. A refusal is passed on as it is, unless an
   * earlier try went unanswered: what that one did is not told by a refusal
   * of the next.
   */
  private async submit(
    url: string,
    body: Record<string, unknown>,
    keyed: Keyed,
    wait: { headers: Record<string, string | undefined>; abortSignal?: AbortSignal }
  ): Promise<{ value: KunavoTask; responseHeaders?: Record<string, string> }> {
    const headers = combineHeaders(wait.headers, { "idempotency-key": keyed.key });
    let unanswered = false;
    /** Requests sent, a second one after a rate limit included. */
    let sends = 0;
    for (let attempt = 1; ; attempt++) {
      try {
        return await overRateLimit(() => {
          sends += 1;
          return postJsonToApi({
            url,
            headers,
            body,
            failedResponseHandler: kunavoFailedResponseHandler,
            successfulResponseHandler: createJsonResponseHandler(kunavoTaskSchema),
            abortSignal: wait.abortSignal,
            fetch: this.config.fetch,
          });
        }, wait.abortSignal);
      } catch (error) {
        if (isAbort(error, wait.abortSignal)) throw error;
        const refused = refusedBeforeCreation(error);
        if (refused && !unanswered) throw error;
        if (refused || attempt >= SUBMIT_TRIES) {
          // Every try answered that it made nothing: nothing is open.
          if (madeNothing(error) && !unanswered) throw this.notMade(error as APICallError, url, body, keyed, sends);
          throw this.outcomeUnknown(error, url, body, keyed, sends);
        }
        // A try the API answered with "nothing was made, send it again"
        // leaves no question behind it.
        if (!madeNothing(error)) unanswered = true;
        const asked = APICallError.isInstance(error) ? Number(error.responseHeaders?.["retry-after"]) : NaN;
        await delay(
          Number.isFinite(asked) && asked > 0 ? Math.min(asked * 1000, 10_000) : RESEND_DELAY_MS * 2 ** (attempt - 1),
          { abortSignal: wait.abortSignal }
        );
      }
    }
  }

  /**
   * The error for a submit the API answered, on every try, that it made
   * nothing (madeNothing): the submit was not sent to the provider, or, from
   * a gateway before 2026-10-19, the provider did not confirm it in time. Its
   * message, which the API ends with when to send it again, is kept. Not
   * retryable: the API asks for a minute, and a retry of the AI SDK's comes
   * within seconds.
   */
  private notMade(cause: APICallError, url: string, body: Record<string, unknown>, keyed: Keyed, sends: number): APICallError {
    const said = cause.message.replace(/[.\s]+$/, "");
    return new APICallError({
      message:
        `The image submit was sent ${sends > 1 ? `${sends} times` : "once"} under the Idempotency-Key "${keyed.key}", ` +
        `and its last try was answered ${cause.statusCode}: ${said}. None of those tries made or charged anything. ` +
        `To send the call again under the same key, give it the header "Idempotency-Key: ${keyed.callKey}".`,
      url,
      requestBodyValues: redact(body),
      statusCode: cause.statusCode,
      responseHeaders: cause.responseHeaders,
      responseBody: cause.responseBody,
      cause,
      isRetryable: false,
      data: { idempotencyKey: keyed.callKey },
    });
  }

  /**
   * The error for a submit whose outcome is still not known after it was
   * sent `sends` times under its key. Not retryable: a retry of the AI SDK's
   * would come without a key this code made. It names the call's key, under
   * which the same call sent again gets the image the API made, if it made
   * one.
   */
  private outcomeUnknown(
    cause: unknown,
    url: string,
    body: Record<string, unknown>,
    keyed: Keyed,
    sends: number
  ): APICallError {
    const status = APICallError.isInstance(cause) ? cause.statusCode : undefined;
    const said = (cause instanceof Error ? cause.message : String(cause)).replace(/[.\s]+$/, "");
    const answer = status == null ? "got no answer" : `was answered ${status}`;
    const sent =
      sends > 1
        ? `was sent ${sends} times under the Idempotency-Key "${keyed.key}", and its last try ${answer}`
        : `was sent under the Idempotency-Key "${keyed.key}" and ${answer}`;
    const error = new APICallError({
      message:
        `The image submit ${sent} (${said}), so it is not known whether the task was created. ` +
        `To find out without making a second image, send the call again with the same arguments and the header "Idempotency-Key: ${keyed.callKey}": ` +
        "the API answers a key it has seen with the task it made for it, and makes one only if there is none. " +
        "Usage (GET /v1/usage) cannot tell: it only counts an image once it has finished.",
      url,
      requestBodyValues: redact(body),
      statusCode: status,
      responseHeaders: APICallError.isInstance(cause) ? cause.responseHeaders : undefined,
      responseBody: APICallError.isInstance(cause) ? cause.responseBody : undefined,
      cause,
      isRetryable: false,
      data: { idempotencyKey: keyed.callKey },
    });
    notKnown.add(error);
    return error;
  }

  private taskUrl(id: string): string {
    return `${this.config.baseURL}/images/${encodeURIComponent(id)}`;
  }

  /** An error about a task that exists: not retryable, and it says where the task is. */
  private afterCreation(id: string, cause: unknown, what: string): APICallError {
    const said = cause instanceof Error ? cause.message : String(cause);
    const reason = /[.!?]$/.test(said) ? said : `${said}.`;
    return new APICallError({
      message:
        `Image task ${id} ${what}: ${reason} ` +
        `The task was created, and it is charged if it completes: read it at GET ${this.taskUrl(id)} ` +
        "instead of generating the image again.",
      url: this.taskUrl(id),
      requestBodyValues: undefined,
      // No statusCode of its own: the status of the poll or the download
      // that failed is not an answer to the request that made the task, and
      // would let this pass for a refusal.
      cause,
      isRetryable: false,
      data: {
        taskId: id,
        ...(APICallError.isInstance(cause) && cause.statusCode != null ? { statusCode: cause.statusCode } : {}),
      },
    });
  }

  /**
   * Poll the task until it is completed or failed, or the time is up. A poll
   * that says nothing about the task (no answer, a 5xx, a 429) is not an
   * answer, and the next one is waited for like any other.
   */
  private async waitFor(
    first: KunavoTask,
    opts: {
      headers: Record<string, string | undefined>;
      abortSignal?: AbortSignal;
      intervalMs: number;
      timeoutMs: number;
    }
  ): Promise<KunavoTask> {
    const deadline = Date.now() + opts.timeoutMs;
    let task = first;
    let wait = opts.intervalMs;
    let unread: unknown = null;
    while (task.status !== "completed" && task.status !== "failed") {
      const left = deadline - Date.now();
      if (left <= 0) {
        const why =
          unread == null
            ? `was still ${task.status}`
            : `could not be read (${unread instanceof Error ? unread.message : String(unread)})`;
        throw new Error(`after ${Math.round(opts.timeoutMs / 1000)} s it ${why}.`);
      }
      await delay(Math.min(wait, left), { abortSignal: opts.abortSignal });
      try {
        const { value } = await getFromApi({
          url: this.taskUrl(task.id),
          headers: opts.headers,
          failedResponseHandler: kunavoFailedResponseHandler,
          successfulResponseHandler: createJsonResponseHandler(kunavoTaskSchema),
          abortSignal: opts.abortSignal,
          fetch: this.config.fetch,
          // Built from the configured base URL, not from a response.
          validateUrl: false,
        });
        task = value;
        unread = null;
      } catch (error) {
        if (isAbort(error, opts.abortSignal) || !pollSaidNothing(error)) throw error;
        unread = error;
      }
      wait = Math.min(Math.round(wait * 1.5), MAX_POLL_INTERVAL_MS);
    }
    return task;
  }

  /**
   * The file behind a result URL, tried a few times. It is fetched without
   * the API key: the file host is not the API. The URL comes out of a
   * response, so it is checked as an untrusted one is (not a literal private
   * or loopback address); it is not resolved and pinned first, which would
   * refuse every host behind a proxy that answers DNS with placeholders.
   */
  private async download(url: string, abortSignal?: AbortSignal): Promise<Uint8Array> {
    let last: unknown;
    for (let attempt = 1; attempt <= DOWNLOAD_TRIES; attempt++) {
      if (attempt > 1) await delay(500 * 2 ** (attempt - 2), { abortSignal });
      try {
        const { value } = await getFromApi({
          url,
          failedResponseHandler: createStatusCodeErrorResponseHandler(),
          successfulResponseHandler: createBinaryResponseHandler(),
          abortSignal,
          fetch: this.config.fetch,
          validateUrl: true,
        });
        return value;
      } catch (error) {
        if (isAbort(error, abortSignal)) throw error;
        last = error;
        // A 4xx from the file host will not change on a second try.
        if (APICallError.isInstance(error) && error.statusCode != null && error.statusCode < 500) break;
      }
    }
    throw last;
  }
}

/** A request body for an error report: an inline image is megabytes of base64. */
function redact(body: Record<string, unknown>): Record<string, unknown> {
  const short = (v: unknown): unknown =>
    typeof v === "string" && v.startsWith("data:") ? `${v.slice(0, 40)}… (${v.length} chars)` : v;
  return {
    ...body,
    ...("image" in body ? { image: short(body.image) } : {}),
    ...("mask" in body ? { mask: short(body.mask) } : {}),
    ...(Array.isArray(body.image_urls) ? { image_urls: body.image_urls.map(short) } : {}),
  };
}

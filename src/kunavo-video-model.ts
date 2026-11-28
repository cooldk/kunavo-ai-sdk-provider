/**
 * A Kunavo video model for the AI SDK's `experimental_generateVideo`.
 *
 * It implements the start/status flow and no `doGenerate`: POST /videos
 * returns a task in seconds and GET /videos/{id} is polled, which is the pair
 * the API recommends over its request that stays open for the whole render.
 * The AI SDK does the polling (its `poll` option sets the interval and the
 * time limit).
 *
 * A task that exists is generated and charged whether or not it is collected.
 * What follows from that here:
 *
 *  - The AI SDK (7.0.56 and later) sends `doStart` an Idempotency-Key and
 *    repeats it on a retry; POST /videos answers a key it has seen on the
 *    account with the task it made for it. So a retried start is one video.
 *    Without that header a start whose outcome is not known is not left for
 *    the SDK to send again.
 *  - A call for several videos (`n`) is one operation of several tasks, each
 *    started under a key of its own derived from the call's. One of them
 *    failing does not throw the others away: the clips that were made are
 *    returned, with a warning for each that is missing. (The AI SDK joins
 *    separate operations all-or-nothing, which is why they are kept in one.)
 *  - A status check that says nothing about a task (no answer, a 5xx, a 429:
 *    a deploy of the gateway does this for a few seconds) is reported as
 *    "still pending", and the SDK goes on polling until its own time limit.
 *    In the webhook flow the SDK asks once, so there the failure is passed on
 *    for the SDK to try the question again.
 */

import {
  APICallError,
  UnsupportedFunctionalityError,
  // The AI SDK exports its video specification under these names while
  // `generateVideo` itself is `experimental_generateVideo`.
  type Experimental_VideoModelV4 as VideoModelV4,
  type Experimental_VideoModelV4File as VideoModelV4File,
  type Experimental_VideoModelV4VideoData as VideoModelV4VideoData,
  type JSONValue,
  type SharedV4Warning,
} from "@ai-sdk/provider";
import {
  combineHeaders,
  createJsonResponseHandler,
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
  submitOutcomeUnknown,
  SUBMITS_AT_ONCE,
  taskUrls,
  tellOfTask,
  toImageReference,
  withoutIdempotencyKey,
  type KunavoModelConfig,
  type KunavoTask,
  type KunavoTaskSettings,
} from "./kunavo-api.js";

/** `providerOptions.kunavo` of a `generateVideo` call. */
export const kunavoVideoOptionsSchema = z.object({
  /**
   * The model's resolution tier by its own name, e.g. "720p", "1080p" or
   * "4k". It sets the price and takes the place of the call's `resolution`.
   * A tier id is matched in any case; any other value is refused with a 400,
   * except on the Veo models, which read a value that contains 720, 1080, 4k
   * or 2160 as that tier, where the model has it.
   */
  resolution: z.string().optional(),
});

export type KunavoVideoOptions = z.infer<typeof kunavoVideoOptionsSchema>;

/** Settings of `kunavo.video(id, settings)`. */
export type KunavoVideoSettings = KunavoTaskSettings;

/** The tasks a model instance remembers having told its hook of. */
const TOLD_AT_MOST = 1_000;

/**
 * The API delivers a webhook to an https URL only. Until 2026-10-17 it
 * dropped any other without a word: the task was made and charged, and the
 * wait for its webhook ended at the time limit. It now refuses one with a
 * 400; this says so before anything is sent.
 */
function requireHttps(url: string): void {
  if (!url.startsWith("https://")) {
    throw new Error(
      `Kunavo delivers webhooks to https URLs only; got ${JSON.stringify(url)}. Leave the webhook out to poll instead.`
    );
  }
}

type StartOptions = Parameters<NonNullable<VideoModelV4["doStart"]>>[0];
type StartResult = Awaited<ReturnType<NonNullable<VideoModelV4["doStart"]>>>;
type StatusOptions = Parameters<NonNullable<VideoModelV4["doStatus"]>>[0];
type StatusResult = Awaited<ReturnType<NonNullable<VideoModelV4["doStatus"]>>>;
type WebhookOption = NonNullable<VideoModelV4["handleWebhookOption"]>;

/**
 * A "1920x1080" as the name of a resolution tier: the shorter side with a
 * "p", and "4k" for 2160. The API takes a tier's name, not a pixel size.
 */
export function resolutionTier(resolution: string): string | null {
  const m = /^(\d+)x(\d+)$/.exec(resolution);
  if (!m) return null;
  const shorter = Math.min(Number(m[1]), Number(m[2]));
  if (shorter <= 0) return null;
  return shorter === 2160 ? "4k" : `${shorter}p`;
}

function mediaTypeOf(url: string): string {
  const path = url.split(/[?#]/)[0]!.toLowerCase();
  if (path.endsWith(".webm")) return "video/webm";
  if (path.endsWith(".mov")) return "video/quicktime";
  return "video/mp4";
}

const isImage = (file: VideoModelV4File): boolean =>
  file.mediaType == null || file.mediaType.startsWith("image/");

export class KunavoVideoModel implements VideoModelV4 {
  readonly specificationVersion = "v4";
  /**
   * How many videos one start makes: as many as are asked for, as one
   * operation. Were this 1, the AI SDK would run a call for several videos
   * as separate operations and throw every clip away when one of them
   * failed.
   */
  readonly maxVideosPerCall = Number.MAX_SAFE_INTEGER;

  /** Ids the hook was told of, so that a repeated start does not tell it twice. */
  private readonly told = new Set<string>();

  constructor(
    readonly modelId: string,
    private readonly config: KunavoModelConfig,
    private readonly settings: KunavoVideoSettings = {}
  ) {}

  get provider(): string {
    return this.config.provider;
  }

  private taskUrl(id: string): string {
    return `${this.config.baseURL}/videos/${encodeURIComponent(id)}`;
  }

  /**
   * The API delivers a signed `video.completed` or `video.failed` event to a
   * `webhook_url`. Its presence here tells the AI SDK to wait for that event
   * instead of polling.
   */
  handleWebhookOption: WebhookOption = async ({ webhook }) => {
    const { url, received } = await webhook();
    requireHttps(url);
    return { webhookUrl: url, received };
  };

  async doStart(options: StartOptions): Promise<StartResult> {
    const warnings: SharedV4Warning[] = [];
    const started = new Date();

    const kunavo =
      (await parseProviderOptions({
        provider: "kunavo",
        providerOptions: options.providerOptions,
        schema: kunavoVideoOptionsSchema,
      })) ?? {};

    if (options.fps != null) warnings.push({ type: "unsupported", feature: "fps" });
    if (options.seed != null) warnings.push({ type: "unsupported", feature: "seed" });
    if (options.generateAudio != null) {
      warnings.push({ type: "unsupported", feature: "generateAudio" });
    }

    // A webhook URL can also arrive without handleWebhookOption having seen
    // it (the SDK's start call takes one directly).
    if (options.webhookUrl != null) requireHttps(options.webhookUrl);

    const count = Math.max(1, Math.floor(options.n ?? 1));
    if (options.webhookUrl != null && count > 1) {
      // The SDK waits for one event and then asks once. Several tasks send
      // several events, and at the first the rest are still being made.
      throw new UnsupportedFunctionalityError({
        functionality: "a webhook with more than one video",
        message:
          `With a webhook, ask for one video in a call: ${count} were asked for. ` +
          "Leave the webhook out to have them polled, or make the calls one by one. Nothing was sent.",
      });
    }

    const baseKey = idempotencyKeyOf(options.headers);
    // A key the API would refuse is refused here, before any of the call's
    // starts is sent.
    const tooLong = baseKey != null ? keyTooLong(baseKey, count, "video") : null;
    if (tooLong) throw tooLong;

    // Sent as written, "adaptive" included: what a model does with a shape
    // it does not take is the API's to say.
    const aspectRatio: string | undefined = options.aspectRatio ?? undefined;

    let resolution = kunavo.resolution;
    if (resolution == null && options.resolution != null) {
      const tier = resolutionTier(options.resolution);
      if (tier == null) {
        warnings.push({ type: "unsupported", feature: "resolution" });
      } else {
        resolution = tier;
        warnings.push({
          type: "other",
          message:
            `resolution ${options.resolution} was sent as the tier "${tier}". ` +
            "A tier the model does not have is refused with a 400; " +
            "pass providerOptions.kunavo.resolution to name a tier exactly.",
        });
      }
    }

    // Images: frames (the first, or the first and the last) or references.
    // One request is one or the other, as the API's image_mode says.
    //
    // The AI SDK passes a first frame twice, as `image` and inside
    // `frameImages`; it is sent once. The API reads one image as the first
    // frame and two as the first and the last, so a last frame with no first
    // one cannot be said, and is left out with a warning.
    const firstFrame =
      options.frameImages?.find((f) => f.frameType === "first_frame")?.image ?? options.image;
    const lastFrame = options.frameImages?.find((f) => f.frameType === "last_frame")?.image;
    const frames: VideoModelV4File[] = [];
    if (firstFrame) {
      frames.push(firstFrame);
      if (lastFrame) frames.push(lastFrame);
    } else if (lastFrame) {
      warnings.push({
        type: "unsupported",
        feature: "frameImages",
        details: "A last frame needs a first frame; it was not sent.",
      });
    }
    const references = (options.inputReferences ?? []).filter((file) => {
      if (isImage(file)) return true;
      warnings.push({
        type: "unsupported",
        feature: "inputReferences",
        details: `A ${file.mediaType} reference was not sent: references are images.`,
      });
      return false;
    });
    let images: string[] = [];
    let imageMode: "frame" | "reference" | undefined;
    if (frames.length > 0) {
      images = frames.map(toImageReference);
      imageMode = "frame";
      if (references.length > 0) {
        warnings.push({
          type: "unsupported",
          feature: "inputReferences",
          details: "Frame images and references cannot be combined; the references were not sent.",
        });
      }
    } else if (references.length > 0) {
      images = references.map(toImageReference);
      imageMode = "reference";
    }

    // Whether the model takes these images (a first frame, a last one,
    // references, and how many) is the API's to say: it refuses what the
    // model does not take with a 400 that names the field, before anything is
    // made, and that answer is passed on as it is.

    const body: Record<string, unknown> = {
      model: this.modelId,
      prompt: options.prompt ?? "",
      ...(images.length > 0 ? { image_urls: images, image_mode: imageMode } : {}),
      ...(options.duration != null ? { duration: options.duration } : {}),
      ...(aspectRatio != null ? { aspect_ratio: aspectRatio } : {}),
      ...(resolution != null ? { resolution } : {}),
      ...(options.webhookUrl != null ? { webhook_url: options.webhookUrl } : {}),
    };

    const url = `${this.config.baseURL}/videos`;
    const gate = limiter(SUBMITS_AT_ONCE);
    /** Submits that went out, and those under way when the caller cancelled, by their place in the call. */
    const sent = new Set<number>();
    const cutOff: number[] = [];
    const outcomes = await Promise.allSettled(
      Array.from({ length: count }, (_, index) =>
        gate(() => {
          // A call cancelled while this start waited its turn has sent nothing.
          options.abortSignal?.throwIfAborted();
          sent.add(index);
          return overRateLimit(
            () =>
              postJsonToApi({
                url,
                headers: combineHeaders(
                  this.config.headers(),
                  withoutIdempotencyKey(options.headers),
                  baseKey != null ? { "idempotency-key": keyOfTask(baseKey, index, count) } : {}
                ),
                body,
                failedResponseHandler: kunavoFailedResponseHandler,
                successfulResponseHandler: createJsonResponseHandler(kunavoTaskSchema),
                abortSignal: options.abortSignal,
                fetch: this.config.fetch,
              }),
            options.abortSignal
          );
        }).then(
          (answer) => {
            // Told the moment its own answer is in, not when the slowest
            // of the call's submits is: a process that dies in between has
            // been given the id.
            this.tell(answer.value.id);
            return answer;
          },
          (error: unknown) => {
            if (isAbort(error, options.abortSignal) && sent.has(index)) cutOff.push(index);
            throw error;
          }
        )
      )
    );

    const created = outcomes.flatMap((o) => (o.status === "fulfilled" ? [o.value] : []));
    const ids = created.map((c) => c.value.id);
    const failures = outcomes.flatMap((o, index) =>
      o.status === "rejected" ? [{ index, reason: o.reason as unknown }] : []
    );

    if (options.abortSignal?.aborted) {
      throw ids.length > 0 || cutOff.length > 0
        ? abortedAfterCreation({
            cause: failures[0]?.reason ?? options.abortSignal.reason,
            kind: "Video",
            taskIds: ids,
            readAt: (id) => this.taskUrl(id),
            unanswered: {
              count: cutOff.length,
              keys: baseKey != null ? cutOff.map((index) => keyOfTask(baseKey, index, count)) : undefined,
            },
          })
        : (failures[0]?.reason ?? options.abortSignal.reason);
    }

    const unknown = failures.find((f) => !refusedBeforeCreation(f.reason));
    if (unknown) {
      const made = ids.length > 0 ? ` Created before that, and charged if they complete: ${ids.join(", ")}.` : "";
      if (baseKey == null) {
        // No key to make a second start safe: it is not left to the AI SDK.
        const error = submitOutcomeUnknown({ cause: unknown.reason, url, requestBodyValues: body });
        throw new APICallError({
          message: `${error.message}${made}`,
          url,
          requestBodyValues: body,
          statusCode: error.statusCode,
          cause: unknown.reason,
          isRetryable: false,
          data: { taskIds: ids },
        });
      }
      // Under its key the start can be sent again as it is: the API answers
      // each key with the task it made for it, and makes one where there is
      // none. So the error is retryable, whatever it was, and the AI SDK
      // sends the start again. For the case that the SDK gives up, the error
      // says what its caller then needs: that the outcome is not known, the
      // tasks that do exist, and the key that finds the rest.
      const cause = unknown.reason;
      const said = (cause instanceof Error ? cause.message : String(cause)).replace(/[.\s]+$/, "");
      const api = APICallError.isInstance(cause) ? cause : null;
      // A 503 of the task submits (or an older gateway's 504) says that
      // nothing was made.
      const nothing = failures.every((f) => refusedBeforeCreation(f.reason) || madeNothing(f.reason));
      throw new APICallError({
        message:
          (nothing
            ? `${said}. ${count > 1 ? "Those starts" : "This start"} made nothing and charged nothing.${made} `
            : `${said}. It is not known whether ${count > 1 ? "every video" : "the video"} was started.${made} `) +
          `The start carried the Idempotency-Key "${baseKey}"` +
          (count > 1 ? `, with a number after it for each video ("${baseKey}:1" …)` : "") +
          ": sent again under it, the API answers with what it made and makes only what is missing.",
        url: api?.url ?? url,
        requestBodyValues: api?.requestBodyValues ?? body,
        statusCode: api?.statusCode,
        responseHeaders: api?.responseHeaders,
        responseBody: api?.responseBody,
        cause,
        isRetryable: true,
        data: { taskIds: ids, idempotencyKey: baseKey },
      });
    }

    // What is left to have gone wrong is a refusal, which made nothing.
    if (created.length === 0) throw failures[0]!.reason;
    for (const failure of failures) {
      const reason = failure.reason instanceof Error ? failure.reason.message : String(failure.reason);
      warnings.push({
        type: "other",
        message: `Video ${failure.index + 1} of ${count} was refused and is missing from the result: ${reason}`,
      });
    }

    return {
      operation: { ids, ...(options.webhookUrl != null ? { webhook: true } : {}) },
      warnings,
      providerMetadata: { kunavo: { taskId: ids[0]!, taskIds: ids } },
      response: { timestamp: started, modelId: this.modelId, headers: created[0]!.responseHeaders },
    };
  }

  async doStatus(options: StatusOptions): Promise<StatusResult> {
    const started = new Date();
    const { ids, webhook } = operationOf(options.operation);

    const reads = await Promise.allSettled(
      ids.map((id) =>
        getFromApi({
          url: this.taskUrl(id),
          headers: combineHeaders(this.config.headers(), withoutIdempotencyKey(options.headers)),
          failedResponseHandler: kunavoFailedResponseHandler,
          successfulResponseHandler: createJsonResponseHandler(kunavoTaskSchema),
          abortSignal: options.abortSignal,
          fetch: this.config.fetch,
          // Built from the configured base URL and the id, not from a response.
          validateUrl: false,
        })
      )
    );

    const metadata = { taskId: ids[0]!, taskIds: ids };
    const unread = reads.flatMap((r) => (r.status === "rejected" ? [r.reason as unknown] : []));

    if (options.abortSignal?.aborted) {
      // The caller's cancellation, or the SDK's time limit for the whole
      // wait. The tasks go on either way.
      throw abortedAfterCreation({
        cause: unread[0] ?? options.abortSignal.reason,
        kind: "Video",
        taskIds: ids,
        readAt: (id) => this.taskUrl(id),
      });
    }

    // An answer that is one (the key refused, a task that is not this
    // account's) is passed on. So is, in the webhook flow, a read that said
    // nothing: the SDK asks once there, and tries again what it is thrown.
    const telling = unread.find((reason) => !pollSaidNothing(reason));
    if (telling !== undefined) throw telling;
    if (unread.length > 0 && webhook) throw unread[0];

    const tasks = reads.flatMap((r) => (r.status === "fulfilled" ? [r.value] : []));
    const headers = tasks[0]?.responseHeaders;
    const response = { timestamp: started, modelId: this.modelId, headers };

    const finished = (task: KunavoTask) => task.status === "completed" || task.status === "failed";
    if (unread.length > 0 || tasks.some((t) => !finished(t.value))) {
      // Nothing was learned about one of them, or one is still being made.
      return { status: "pending", providerMetadata: { kunavo: metadata }, response };
    }

    const completed: Array<{ task: KunavoTask; urls: string[] }> = [];
    const missing: Array<{ taskId: string; message: string }> = [];
    for (const { value: task } of tasks) {
      const urls = task.status === "completed" ? taskUrls(task) : [];
      if (urls.length > 0) completed.push({ task, urls });
      else {
        missing.push({
          taskId: task.id,
          message:
            task.status === "failed"
              ? `Video task ${task.id} failed: ${task.error?.message ?? "no reason given"}. A failed task is not charged.`
              : `Video task ${task.id} completed without a file.`,
        });
      }
    }

    if (completed.length === 0) {
      return {
        status: "error",
        error: missing.map((m) => m.message).join(" "),
        providerMetadata: { kunavo: { ...metadata, failed: missing } },
        response,
      };
    }

    const videos: VideoModelV4VideoData[] = completed.flatMap(({ urls }) =>
      urls.map((url) => ({ type: "url" as const, url, mediaType: mediaTypeOf(url) }))
    );
    const warnings: SharedV4Warning[] = missing.map((m) => ({
      type: "other" as const,
      message: `${m.message} It is missing from the result.`,
    }));
    if (completed.some(({ task }) => task.output?.archived === false)) {
      warnings.push({
        type: "other",
        message: "A video could not be archived by Kunavo: its URL is the model provider's temporary one.",
      });
    }

    return {
      status: "completed",
      videos,
      warnings,
      providerMetadata: {
        kunavo: {
          ...metadata,
          videos: completed.flatMap(({ task, urls }) =>
            urls.map((url) => ({
              url,
              taskId: task.id,
              archived: task.output?.archived !== false,
              durationSeconds: task.output?.duration_seconds ?? null,
              resolution: task.output?.resolution ?? null,
            }))
          ),
          ...(missing.length > 0 ? { failed: missing } : {}),
        },
      },
      response,
    };
  }

  /** Tell the hook of a task, once, without keeping every id for ever. */
  private tell(id: string): void {
    if (this.told.size >= TOLD_AT_MOST && !this.told.has(id)) {
      const oldest = this.told.values().next().value;
      if (oldest !== undefined) this.told.delete(oldest);
    }
    tellOfTask(this.settings, this.told, { id, model: this.modelId });
  }
}

/** The tasks of an operation `doStart` returned, and whether a webhook was asked for. */
function operationOf(operation: JSONValue): { ids: string[]; webhook: boolean } {
  const fields =
    operation && typeof operation === "object" && !Array.isArray(operation)
      ? (operation as Record<string, JSONValue>)
      : null;
  const listed = fields && Array.isArray(fields.ids) ? fields.ids : null;
  // `{ id }` and a bare string are read too: an id kept from a task and
  // handed to the status call by hand.
  const ids = listed ?? [fields ? fields.id : operation];
  const names = ids.filter((id): id is string => typeof id === "string" && id.length > 0);
  if (names.length === 0 || names.length !== ids.length) {
    throw new Error('Not a Kunavo video operation: expected { ids: ["vid_…"] } from doStart.');
  }
  return { ids: names, webhook: fields?.webhook === true };
}

/**
 * The Kunavo provider for the AI SDK.
 *
 * Kunavo is an AI API gateway (https://kunavo.com). Its text models are
 * served on an OpenAI-compatible Chat Completions endpoint, so a language
 * model here is the AI SDK's own OpenAI-compatible chat model pointed at
 * https://api.kunavo.com/v1. Image and video models have their own classes,
 * because the API hands back a URL from a task rather than bytes from a
 * request.
 *
 * No model id is known to this package. Any id is passed to the API, which
 * answers one it does not serve with a 404 that says where it is served;
 * `listModels()` returns the ids it serves now.
 */

import { OpenAICompatibleChatLanguageModel } from "@ai-sdk/openai-compatible";
import {
  LoadAPIKeyError,
  NoSuchModelError,
  type EmbeddingModelV4,
  type Experimental_VideoModelV4 as VideoModelV4,
  type ImageModelV4,
  type LanguageModelV4,
  type ProviderV4,
} from "@ai-sdk/provider";
import {
  createJsonResponseHandler,
  getFromApi,
  loadApiKey,
  withoutTrailingSlash,
  type FetchFunction,
} from "@ai-sdk/provider-utils";
import { z } from "zod/v4";
import {
  kunavoErrorSchema,
  kunavoFailedResponseHandler,
  type KunavoErrorData,
  type KunavoModelConfig,
} from "./kunavo-api.js";
import { KunavoImageModel, type KunavoImageSettings } from "./kunavo-image-model.js";
import { KunavoVideoModel, type KunavoVideoSettings } from "./kunavo-video-model.js";
import { VERSION } from "./version.js";

export const KUNAVO_BASE_URL = "https://api.kunavo.com/v1";

export interface KunavoProviderSettings {
  /** A Kunavo API key (sk-kn-…). Defaults to the KUNAVO_API_KEY environment variable. */
  apiKey?: string;
  /** Defaults to https://api.kunavo.com/v1. */
  baseURL?: string;
  /** Extra headers for every request. */
  headers?: Record<string, string>;
  /** A fetch to use in place of the global one, e.g. in tests. */
  fetch?: FetchFunction;
  /**
   * Whether `generateObject` and `Output.object` send the schema as an
   * OpenAI `json_schema` response format (default true). Kunavo enforces it
   * on Claude models; see https://kunavo.com/docs/chat#json-output for the
   * GPT models. Set false to send `json_object` instead.
   */
  structuredOutputs?: boolean;
}

/** One entry of GET /v1/models. */
export type KunavoModelInfo = {
  /** The id to pass to `kunavo(...)`, `kunavo.image(...)` or `kunavo.video(...)`. */
  id: string;
  name?: string;
  description?: string;
  owned_by?: string;
  context_length?: number;
  kunavo?: {
    category?: string;
    /** chat, image, image_edit, video, audio_music, … */
    endpoint?: string;
    capabilities?: string[];
    context_window?: number | null;
    max_output_tokens?: number | null;
    /** Prices in units of 1e-8 US dollars. */
    billing?: Record<string, unknown>;
    [key: string]: unknown;
  };
  [key: string]: unknown;
};

const modelListSchema = z.object({
  data: z.array(z.looseObject({ id: z.string() })),
});

export interface KunavoProvider extends ProviderV4 {
  /** A text model, by an id whose `kunavo.endpoint` is `chat`. */
  (modelId: string): LanguageModelV4;
  languageModel(modelId: string): LanguageModelV4;
  /** The same as `languageModel`. */
  chat(modelId: string): LanguageModelV4;
  /** An image model: endpoint `image`, or `image_edit` for a prompt with images. */
  imageModel(modelId: string, settings?: KunavoImageSettings): ImageModelV4;
  /** The same as `imageModel`. */
  image(modelId: string, settings?: KunavoImageSettings): ImageModelV4;
  /** A video model: endpoint `video`. For `experimental_generateVideo`. */
  videoModel(modelId: string, settings?: KunavoVideoSettings): VideoModelV4;
  /** The same as `videoModel`. */
  video(modelId: string, settings?: KunavoVideoSettings): VideoModelV4;
  /** Kunavo serves no embedding model: this throws NoSuchModelError. */
  embeddingModel(modelId: string): EmbeddingModelV4;
  /** The models the key can call right now, from GET /v1/models. */
  listModels(options?: { abortSignal?: AbortSignal }): Promise<KunavoModelInfo[]>;
}

/**
 * A fetch that ends the User-Agent with this package's name and version.
 *
 * The AI SDK writes its own User-Agent over whatever a provider puts in its
 * headers, so the only place left to say which provider made a call is the
 * request itself. Kunavo's logs tell clients apart by this header.
 */
function withProviderUserAgent(base: FetchFunction | undefined): FetchFunction {
  const marker = `kunavo-ai-sdk-provider/${VERSION}`;
  return (async (input, init) => {
    const headers = new Headers(init?.headers);
    const existing = headers.get("user-agent");
    if (!existing?.includes(marker)) {
      headers.set("user-agent", existing ? `${existing} ${marker}` : marker);
    }
    return (base ?? globalThis.fetch)(input, { ...init, headers });
  }) as FetchFunction;
}

export function createKunavo(settings: KunavoProviderSettings = {}): KunavoProvider {
  const baseURL = withoutTrailingSlash(settings.baseURL) ?? KUNAVO_BASE_URL;
  const fetch = withProviderUserAgent(settings.fetch);

  // The key is read when a request is made, not when the provider is built,
  // so importing the default `kunavo` without a key set is not an error.
  const headers = (): Record<string, string> => {
    const apiKey = loadApiKey({
      apiKey: settings.apiKey,
      environmentVariableName: "KUNAVO_API_KEY",
      description: "Kunavo",
    }).trim();
    // A key with a line break or a blank in it is a key pasted wrong. `fetch`
    // refuses such a header by quoting it, key and all, in an error that ends
    // up in logs; it is refused here, without being repeated.
    if (!/^[\x21-\x7e]+$/.test(apiKey)) {
      throw new LoadAPIKeyError({
        message:
          "The Kunavo API key has a character no key has (a blank, a line break, a quote). " +
          "Set KUNAVO_API_KEY, or the apiKey setting, to the key exactly as https://kunavo.com/app/keys shows it.",
      });
    }
    return { Authorization: `Bearer ${apiKey}`, ...settings.headers };
  };

  const readModels = async (abortSignal?: AbortSignal): Promise<KunavoModelInfo[]> => {
    const { value } = await getFromApi({
      url: `${baseURL}/models`,
      headers: headers(),
      failedResponseHandler: kunavoFailedResponseHandler,
      successfulResponseHandler: createJsonResponseHandler(modelListSchema),
      abortSignal,
      fetch,
      // Built from the configured base URL.
      validateUrl: false,
    });
    return value.data as KunavoModelInfo[];
  };

  const config = (kind: string): KunavoModelConfig => ({
    provider: `kunavo.${kind}`,
    baseURL,
    headers,
    fetch,
  });

  const languageModel = (modelId: string): LanguageModelV4 =>
    new OpenAICompatibleChatLanguageModel(modelId, {
      provider: "kunavo.chat",
      url: ({ path }) => `${baseURL}${path}`,
      headers,
      fetch,
      // The API's errors as they are, so that a wallet refusal keeps its
      // balance_usd, needed_usd and topup_url on the error's `data`.
      errorStructure: {
        errorSchema: kunavoErrorSchema,
        errorToMessage: (data: KunavoErrorData) => data.error.message,
      },
      // Ask for the token counts at the end of a stream.
      includeUsage: true,
      supportsStructuredOutputs: settings.structuredOutputs ?? true,
      // No `supportedUrls`: an image given as a URL is downloaded by the AI
      // SDK and sent inline, as for any provider that declares none. The API
      // would fetch a URL itself, but under its own limits and only from the
      // public internet, and a URL that only the caller can reach would fail.
    });

  const imageModel = (modelId: string, modelSettings?: KunavoImageSettings): ImageModelV4 =>
    new KunavoImageModel(modelId, config("image"), modelSettings);

  const videoModel = (modelId: string, modelSettings?: KunavoVideoSettings): VideoModelV4 =>
    new KunavoVideoModel(modelId, config("video"), modelSettings);

  const provider = ((modelId: string) => languageModel(modelId)) as KunavoProvider;
  Object.assign(provider, {
    specificationVersion: "v4" as const,
    languageModel,
    chat: languageModel,
    imageModel,
    image: imageModel,
    videoModel,
    video: videoModel,
    embeddingModel: (modelId: string): EmbeddingModelV4 => {
      throw new NoSuchModelError({
        modelId,
        modelType: "embeddingModel",
        message: `Kunavo serves no embedding model (asked for "${modelId}").`,
      });
    },
    listModels: (options: { abortSignal?: AbortSignal } = {}): Promise<KunavoModelInfo[]> =>
      readModels(options.abortSignal),
  });
  return provider;
}

/** The provider with the default settings: the key from KUNAVO_API_KEY. */
export const kunavo = createKunavo();

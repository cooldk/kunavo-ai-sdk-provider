# Kunavo provider for the AI SDK

Use [Kunavo](https://kunavo.com) from the [Vercel AI SDK](https://ai-sdk.dev).
Kunavo is an AI API gateway: text, image and video models from several
providers behind one API key and one prepaid balance.

This provider gives the AI SDK three kinds of model from that one key:

- **text** models, for `generateText`, `streamText`, tools and structured output;
- **image** models, for `generateImage`, image editing included;
- **video** models, for `experimental_generateVideo`.

It implements version 4 of the AI SDK's provider specification, the one
AI SDK 7 uses.

## Install

```bash
npm install kunavo-ai-sdk-provider ai
```

Needs AI SDK 7.0.56 or newer, Node.js 22 or newer, and `zod`, which is a peer
dependency of this package as it is of the AI SDK. (7.0.56 is the version from
which the AI SDK gives a video start an `Idempotency-Key`; see Video.) Get an
API key at <https://kunavo.com/app/keys> and put it in the environment:

```bash
export KUNAVO_API_KEY="sk-kn-your-key"
```

## Text

```ts
import { kunavo } from "kunavo-ai-sdk-provider";
import { generateText } from "ai";

const { text, usage } = await generateText({
  model: kunavo("claude-sonnet-5"),
  system: "Be brief.",
  prompt: "Why is the sky blue?",
});

console.log(text, usage);
```

Streaming, with the token counts at the end:

```ts
import { kunavo } from "kunavo-ai-sdk-provider";
import { streamText } from "ai";

const result = streamText({
  model: kunavo("claude-sonnet-5"),
  prompt: "Count to three, slowly.",
});

for await (const delta of result.textStream) process.stdout.write(delta);
console.log(await result.usage);
```

Tools:

```ts
import { kunavo } from "kunavo-ai-sdk-provider";
import { generateText, tool } from "ai";
import { z } from "zod";

const { toolCalls } = await generateText({
  model: kunavo("claude-sonnet-5"),
  prompt: "What is the weather in Kyiv?",
  tools: {
    weather: tool({
      description: "The weather in a city",
      inputSchema: z.object({ city: z.string() }),
    }),
  },
});

console.log(toolCalls);
```

Structured output:

```ts
import { kunavo } from "kunavo-ai-sdk-provider";
import { generateText, Output } from "ai";
import { z } from "zod";

const { output } = await generateText({
  model: kunavo("claude-sonnet-5"),
  prompt: "The weather in Kyiv, as JSON.",
  output: Output.object({
    schema: z.object({ city: z.string(), celsius: z.number() }),
  }),
});

console.log(output);
```

The schema is sent as an OpenAI `json_schema` response format. What that
guarantees depends on the model family; it is stated at
<https://kunavo.com/docs/chat#json-output>. Pass `structuredOutputs: false` to
`createKunavo` to send `json_object` instead.

A text model is called on Kunavo's OpenAI-compatible Chat Completions
endpoint. An image in a message is sent inline; one given as a URL is
downloaded by the AI SDK first.

A reasoning effort, asked for with the AI SDK's `reasoning` option or with
`providerOptions.kunavo.reasoningEffort`, is sent as `reasoning_effort`.
Kunavo passes it on for GPT models. On this endpoint it does not for Claude
models, which answer as if none had been asked for:
<https://kunavo.com/docs/chat#reasoning>.

## Images

```ts
import { kunavo } from "kunavo-ai-sdk-provider";
import { generateImage } from "ai";

const { image, providerMetadata } = await generateImage({
  model: kunavo.image("nano-banana"),
  prompt: "A red bicycle on a wet street",
  aspectRatio: "16:9",
});

// image.uint8Array is the file; this is where Kunavo keeps its copy:
const [first] = providerMetadata.kunavo.images as Array<{ url: string }>;
console.log(first.url);
```

The provider submits the image as a task, polls it and downloads the file, so
no request stays open for the whole render. `providerMetadata.kunavo.images`
has, for each image, its `url`, its `taskId`, `archived` (`true` when the URL
is Kunavo's own copy, which does not expire) and the `idempotencyKey` it was
submitted under.

Every image submit carries an `Idempotency-Key`, which the API reads on a
submit that asks for a task, as the provider's always do. It answers a key it
has seen on the account with the task it made for it, and makes one only if
there is none. The key is the call's: one you give `generateImage` in its
`headers`, or one the provider makes for the call (`kunavo_img_` and a UUID).
With `n` above 1 each image is given the call's key with its number after it
(`…:1`, `…:2`). A key stands for one request: sent again with another prompt,
other options or another model, it is refused with a 400, which makes
nothing. A key of yours that is longer than 128 characters, its number
included, is refused before anything is sent.

A task that exists is generated and charged whether or not anyone collects
it. So the provider sends a submit a second time only under the key it
carries (see Errors), and `onTaskCreated` tells you a task's id as soon as
there is one:

```ts
import { kunavo } from "kunavo-ai-sdk-provider";
import { generateImage } from "ai";

const taskIds: string[] = [];

const { image } = await generateImage({
  model: kunavo.image("nano-banana", {
    // Called as soon as the API has created the task, before it is awaited.
    onTaskCreated: (task) => taskIds.push(task.id),
  }),
  prompt: "A red bicycle on a wet street",
});

console.log(taskIds, image.mediaType);
```

A process that stops waiting (an abort, a time limit, a crash) can read the
image later at `GET /v1/images/{id}`; a task can be read for at least 30 days.
A call you cancel ends with an `AbortError` whose message and `taskIds` name
the tasks that were created before that: they go on, and are charged if they
complete. It also says how many submits were on their way when you cancelled
(`unansweredSubmits`), and the keys they carried (`idempotencyKeys`): those
may have made tasks too, and a submit sent again under its key gets the task
it made, if it made one. What the hook throws, or rejects with, is ignored.

A key of your own lets the same call be sent again after anything, a crash
of your process included, without paying for a second image:

```ts
import { randomUUID } from "node:crypto";
import { kunavo } from "kunavo-ai-sdk-provider";
import { generateImage } from "ai";

// Kept until the image is in hand: the same call sent again under it gets
// the image this one made, if it made one, instead of a second one.
const key = randomUUID();

const { image } = await generateImage({
  model: kunavo.image("nano-banana"),
  prompt: "A red bicycle on a wet street",
  headers: { "Idempotency-Key": key },
});

console.log(key, image.mediaType);
```

A resolution or render-speed tier, on a model that has them, sets the price.
`GET /v1/models` lists each model's tiers and their prices under
`kunavo.tiers`; send one of those ids:

```ts
import { kunavo } from "kunavo-ai-sdk-provider";
import { generateImage } from "ai";

const { image } = await generateImage({
  model: kunavo.image("nano-banana-pro"),
  prompt: "A mountain at dawn",
  size: "1536x1024",
  providerOptions: { kunavo: { resolution: "4K" } },
});

console.log(image.mediaType);
```

Editing: give the prompt images, and use a model whose endpoint is
`image_edit`. Bytes are sent inline, a URL as it is. Kunavo stores an inline
image under a public address with a random name for the model to fetch, so do
not use a picture as a source that must stay private.

```ts
import { readFile } from "node:fs/promises";
import { kunavo } from "kunavo-ai-sdk-provider";
import { generateImage } from "ai";

const { image } = await generateImage({
  model: kunavo.image("nano-banana-edit"),
  prompt: {
    text: "Put a hat on the cat",
    images: [await readFile("./cat.png")],
  },
});

console.log(image.uint8Array.length);
```

| `generateImage` | Sent to Kunavo |
| --- | --- |
| `size`, or `aspectRatio` | `size` (a `WxH` or a ratio, which the API turns into a shape the model takes; `size` when both are given). An edit model that keeps its source's shape does not read it |
| `n` | one task for each image, all of them in one call, four submits at a time |
| `prompt.images` | on the edit endpoint: one image as `image`, several as `image_urls` |
| `prompt.mask` | `mask`, on the edit endpoint |
| `providerOptions.kunavo.resolution` | `resolution`, one of the model's tiers in `kunavo.tiers` (an id in any case). Any other value is refused with a 400, before anything is charged |
| `providerOptions.kunavo.renderingSpeed` | `rendering_speed` |
| `providerOptions.kunavo.pollIntervalMs`, `pollTimeoutMs` | how the task is awaited (3 s growing to 15 s; 10 minutes) |
| `seed` | not sent; reported as a warning |

What a model takes is in its entry of `listModels()` (below):
`kunavo.capabilities` (several images need `multi-image-input`, a mask needs
`inpainting`) and `kunavo.max_input_images`. A request that brings what the
model does not take is refused by the API with a 400 that names the field
(`data.error.param`), before anything is made or charged. The provider sends
the request as it is and passes that answer on: it reads no catalog of its
own first.

With `n` above 1, an image that could not be made does not cost you the
others: the ones that were made are returned, with a warning for each that is
missing. That holds because the provider makes all of a call's images in one
go. If you give `generateImage` a `maxImagesPerCall` of your own, the AI SDK
splits the call and joins the parts all or nothing: one part failing then
loses the images of the others, which were made and charged. Do not combine
that with an `Idempotency-Key` header of your own: the SDK sends each part
with that one key, and the parts get the same images.

## Video

```ts
import { kunavo } from "kunavo-ai-sdk-provider";
import { experimental_generateVideo as generateVideo } from "ai";

const { video, providerMetadata } = await generateVideo({
  model: kunavo.video("seedance-2-mini"),
  prompt: "A kite over a beach",
  duration: 5,
  aspectRatio: "16:9",
  providerOptions: { kunavo: { resolution: "480p" } },
});

const [clip] = providerMetadata.kunavo.videos as Array<{ url: string }>;
console.log(video.mediaType, clip.url);
```

The model implements the AI SDK's start and status calls, so the SDK polls
(its `poll` option sets the interval and the time limit) and downloads the
clip. The SDK (7.0.56 and later) sends the start an `Idempotency-Key` and
repeats it on a retry; Kunavo answers a key it has seen on the account with
the task it made for it, so a retried start is one video. A start that comes
without a key, and whose outcome is not known, is not left for the SDK to send
again: its error is not retryable. A key longer than 128 characters is one the
API refuses, and is refused here before anything is sent.

When a start's outcome is not known (no answer, a 5xx, an answer that is no
task, a 409 for a key another start is still being submitted under), the SDK
sends it again under the same key. If the SDK gives up, what it throws says
that the outcome is not known and names the key the start carried (also as
`data.idempotencyKey` on the last error): a start sent again under that key
gets the video it made, if it made one. A 503 that says the start made
nothing (it was not sent to the provider, which has not been confirming
tasks) is sent again the same way, and the error says that the start made
nothing; so is the 504 that a gateway from before 2026-10-19 gives for a start
the provider did not confirm in time. The API now answers such a start with
its task: the video comes if the provider made it, and otherwise the task
fails at no charge with `upstream_unconfirmed`, and the start can be made
again as it was.

A status check that fails without saying anything about the task (no answer,
a 5xx, a 429) is reported as still pending, and the SDK goes on polling.

`providerMetadata.kunavo.videos` has, for each clip, its `url`, `taskId`,
`archived`, `durationSeconds` and `resolution`; `taskIds` has every task of
the call. `kunavo.video(id, { onTaskCreated })` works as it does for an image:
the hook hears of each task when the start that made it is answered. A task is
read at `GET /v1/videos/{id}`.

Keep the ids `onTaskCreated` gives you. The waiting for a video is the AI
SDK's, and when it ends early (your abort, the `poll` time limit, a download
that fails) the SDK's error names no task. The clip is made and charged all
the same: read the task instead of generating again.

With `n` above 1 the videos are one operation of several tasks, each started
under a key of its own. One of them failing, or being refused, does not cost
you the others: the clips that were made are returned, with a warning for each
that is missing, and `providerMetadata.kunavo.failed` lists the tasks that
failed. If you give `generateVideo` a `maxVideosPerCall` of your own, the SDK
runs separate operations and joins them all or nothing. Do not combine that
with an `Idempotency-Key` header of your own: the SDK then starts each
operation under that one key, and they are all the same video.

| `generateVideo` | Sent to Kunavo |
| --- | --- |
| `duration` | `duration`, in whole seconds. A model billed per second charges for them, and for its default length when it is left out; a model billed per video does not read it |
| `aspectRatio` | `aspect_ratio`, as written |
| `providerOptions.kunavo.resolution` | `resolution`, a tier by its name such as `"720p"`, one of the model's tiers in `kunavo.tiers`. An id is matched in any case; any other value is refused with a 400, except on the Veo models, which read a value that contains 720, 1080, 4k or 2160 as that tier, where the model has it |
| `resolution` (`"1920x1080"`) | `resolution`, as the tier named after the shorter side (`"1080p"`), with a warning |
| `prompt.image`, a `first_frame` and a `last_frame` | `image_urls` with `image_mode: "frame"`: one image is the first frame, two are the first and the last |
| `inputReferences` (images) | `image_urls` with `image_mode: "reference"` |
| `webhook` | `webhook_url`. It has to be an https URL, and the call has to be for one video: anything else is refused before anything is sent. An https URL the API cannot send an event to, such as one with a user name or password in it, is the API's 400, passed on: nothing was made. A status read that fails after the event is passed on for the SDK to try again |
| `fps`, `seed`, `generateAudio` | not sent; reported as warnings |

As with images, what a model does not take is the API's to refuse, with a 400
that names the field and makes nothing: a first frame needs a model with the
`image-to-video` capability, a first and a last frame `first-last-frame`,
references `reference-image`, and no more of them than its
`kunavo.max_reference_images`.

The AI SDK downloads the finished clip itself, and refuses a host name that
resolves to a non-public address. Behind a proxy that answers DNS with
placeholder addresses (`198.18.x.x`) that check fails with "resolved to
disallowed IP address". Give `generateVideo` your own `download` then:

```ts
import { kunavo } from "kunavo-ai-sdk-provider";
import { experimental_generateVideo as generateVideo } from "ai";

const { video } = await generateVideo({
  model: kunavo.video("seedance-2-mini"),
  prompt: "A kite over a beach",
  download: async ({ url, abortSignal }) => {
    const res = await fetch(url, { signal: abortSignal });
    return {
      data: new Uint8Array(await res.arrayBuffer()),
      mediaType: res.headers.get("content-type") ?? undefined,
    };
  },
});

console.log(video.uint8Array.length);
```

## The models

No model id is built into this package: any id is passed to the API, which
answers one it does not serve with a 404 that says where the model is served.
To see what the key can call now:

```ts
import { kunavo } from "kunavo-ai-sdk-provider";

const models = await kunavo.listModels();

for (const m of models) console.log(m.id, m.kunavo?.endpoint);
```

A model's `kunavo.endpoint` says how to use it: `chat` with `kunavo(id)`,
`image` and `image_edit` with `kunavo.image(id)`, `video` with
`kunavo.video(id)`.

<!-- catalog:start (generated from Kunavo's model catalog; do not edit) -->

Listed prices in US dollars on 2026-11-27, from Kunavo's own catalog: 47 models. Models are switched on and off and prices change, so the live list, `GET /v1/models`, is the one to act on.

**Text** (`chat`)

| Model | `model` id | Input, per 1M tokens | Output, per 1M tokens | Context window |
| --- | --- | --- | --- | --- |
| Claude Sonnet 5 | `claude-sonnet-5` | $1.40 | $7.00 | 1,000,000 |
| Claude Fable 5.2 | `claude-fable-5-2` | $5.60 | $28.00 | 1,000,000 |
| Claude Fable 5.1 | `claude-fable-5-1` | $7.00 | $35.00 | 1,000,000 |
| Claude Fable 5 | `claude-fable-5` | $7.00 | $35.00 | 1,000,000 |
| Claude Opus 5.5 | `claude-opus-5-5` | $2.80 | $14.00 | 1,000,000 |
| Claude Opus 5 | `claude-opus-5` | $3.50 | $17.50 | 1,000,000 |
| Claude Opus 4.8 | `claude-opus-4-8` | $3.50 | $17.50 | 1,000,000 |
| Claude Opus 4.7 | `claude-opus-4-7` | $3.50 | $17.50 | 1,000,000 |
| Claude Opus 4.6 | `claude-opus-4-6` | $3.50 | $17.50 | 1,000,000 |
| Claude Sonnet 5.5 | `claude-sonnet-5-5` | $1.40 | $7.00 | 1,000,000 |
| Claude Sonnet 4.6 | `claude-sonnet-4-6` | $2.10 | $10.50 | 1,000,000 |
| Claude Haiku 5.5 | `claude-haiku-5-5` | $0.07 | $0.35 | 1,000,000 |
| Claude Haiku 4.5 | `claude-haiku-4-5` | $0.70 | $3.50 | 200,000 |
| GPT-6.2 Astra | `gpt-6-2-astra` | $3.20 | $16.00 | 1,050,000 |
| GPT-6.2 Sol | `gpt-6-2-sol` | $0.80 | $4.00 | 1,050,000 |
| GPT-6.1 Sol | `gpt-6-1-sol` | $0.80 | $4.00 | 1,050,000 |
| GPT-6.1 Terra | `gpt-6-1-terra` | $0.40 | $2.00 | 1,050,000 |
| GPT-6 Astra | `gpt-6-astra` | $4.00 | $20.00 | 1,050,000 |
| GPT-6 Sol | `gpt-6-sol` | $0.80 | $4.00 | 1,050,000 |
| GPT-6 Luna | `gpt-6-luna` | $0.04 | $0.20 | 1,050,000 |
| GPT-5.6 Sol | `gpt-5-6-sol` | $2.00 | $12.00 | 1,050,000 |
| GPT-5.6 Terra | `gpt-5-6-terra` | $0.70 | $4.20 | 1,050,000 |
| GPT-5.5 | `gpt-5-5` | $2.00 | $12.00 | 1,050,000 |

On `claude-haiku-5-5`, a request with more than 100,000 input tokens is billed whole at 5x the input price and 5x the output price. On `gpt-6-2-astra`, `gpt-6-2-sol`, `gpt-6-1-sol`, `gpt-6-1-terra`, `gpt-6-astra`, `gpt-6-sol`, `gpt-6-luna`, `gpt-5-6-sol`, `gpt-5-6-terra`, `gpt-5-5`, a request with more than 272,000 input tokens is billed whole at 2x the input price and 1.5x the output price.

**Image generation** (`image`)

| Model | `model` id | Listed price |
| --- | --- | --- |
| Nano Banana | `nano-banana` | $0.0273 per image |
| Nano Banana 2 | `nano-banana-2` | $0.0469 at 1K (default), $0.0707 at 2K, $0.1057 at 4K per image |
| Nano Banana 2.1 | `nano-banana-2-1` | $0.079 per image |
| Nano Banana 2 Lite | `nano-banana-2-lite` | $0.0255 per image |
| Nano Banana Pro | `nano-banana-pro` | $0.067 at 2K (default), $0.12 at 4K per image |
| GPT-Image-2 | `gpt-image-2` | $0.0633 at 1K, 2K, 4K per image |
| Ideogram v3 | `ideogram-v3` | $0.02625 at TURBO, $0.0525 at BALANCED (default), $0.075 at QUALITY per image |
| Grok Imagine Image 2.0 | `grok-imagine-image-2` | $0.028 per image |

**Image editing** (`image_edit`)

| Model | `model` id | Listed price |
| --- | --- | --- |
| Nano Banana Edit | `nano-banana-edit` | $0.0273 per image |
| GPT-Image-2 Edit | `gpt-image-2-edit` | $0.0633 at 1K, 2K, 4K per image |
| Ideogram v3 Edit | `ideogram-v3-edit` | $0.02625 at TURBO, $0.0525 at BALANCED (default), $0.075 at QUALITY per image |

**Video** (`video`)

| Model | `model` id | Listed price |
| --- | --- | --- |
| Veo 3.1 Fast | `veo-3` | $0.36 at 720p (default), $0.42 at 1080p, $1.08 at 4k per video |
| Veo 3.1 Quality | `veo-3-quality` | $1.60 at 720p (default), $1.60 at 1080p, $2.40 at 4k per video |
| Veo 3.1 Lite | `veo-3-lite` | $0.18 at 720p (default), $0.224 at 1080p per video |
| Seedance 2 | `seedance-2` | $0.114 at 480p, $0.246 at 720p (default), $0.612 at 1080p per second |
| Seedance 2 Fast | `seedance-2-fast` | $0.093 at 480p, $0.198 at 720p (default) per second |
| Seedance 2.5 | `seedance-2-5` | $0.1764 at 480p, $0.3784 at 720p (default), $0.7392 at 1080p per second |
| Seedance 2.0 Mini | `seedance-2-mini` | $0.0245 at 480p, $0.0526 at 720p (default) per second |
| Wan 2.7 | `wan-2-7` | $0.096 at 720p (default), $0.144 at 1080p per second |
| Gemini Omni 1.2 Flash | `gemini-omni-flash-1-2` | $0.0624 per second |
| MiniMax H3 | `minimax-h3` | $0.05 at 768P (default), $0.08 at 2K per second |
| Grok Imagine Video 1.5 | `grok-imagine-video-1-5` | $0.024 at 480p, $0.042 at 720p (default), $0.075 at 1080p per second |

**Music** (`audio_music`)

| Model | `model` id | Listed price |
| --- | --- | --- |
| Suno V5 | `suno-v5` | $0.09 per song |
| Suno V5.5 | `suno-v5-5` | $0.09 per song |

A media price is the listed price of one request at each resolution or render-speed tier; "default" marks the tier of a request that names none. What a request was charged is what the usage endpoint reports.

No model is on sale today for: text to speech, speech to text, embeddings. The API has those endpoints; nothing is behind them.

<!-- catalog:end -->

## Settings

```ts
import { createKunavo } from "kunavo-ai-sdk-provider";

const kunavo = createKunavo({
  apiKey: process.env.MY_KUNAVO_KEY, // default: KUNAVO_API_KEY
  baseURL: "https://api.kunavo.com/v1", // the default
  headers: { "x-app": "my-app" }, // added to every request
});
```

`fetch` replaces the global fetch, and `structuredOutputs: false` switches the
`json_schema` response format off.

## Errors

A refused request is the AI SDK's `APICallError`, with the API's status and
message. Its `data.error` is the API's error object. For a balance that is too
low (402) that includes `code: "insufficient_balance"`, `balance_usd`,
`needed_usd` and `topup_url`. A 402 for a monthly spend limit carries none of
them: its message says which limit it was, and `GET /v1/balance` shows what
is left under each, beside the wallet and what running tasks hold, at any
time and at no cost. A
refusal (a 4xx) made no task and cost nothing.
(An inline source image may already have been stored by then: the API stores
it before it checks the rest.)

`generateImage` does not let the AI SDK's retries make a second image:

- A submit that got no answer, a 5xx, or an answer that is no task may have
  been received all the same, and so may one answered 409 because another
  request under its key is still being submitted. The provider sends it again
  under the same key, three tries in all, half a second and then a second
  apart (or as long as the answer's `Retry-After` asks, ten seconds at most):
  the API answers with the task the first one made, if it made one. So is a
  503 `upstream_unavailable`, which says the try made nothing: it was not
  sent to the provider, which has not been confirming tasks. So is a 504
  `upstream_timeout`, which a gateway from before 2026-10-19 gives for a
  submit the provider did not confirm in time. The API now answers such a
  submit with its task, which completes if the provider made it and
  otherwise fails at no charge with `upstream_unconfirmed`.
- What is still not known after the last try is an error that is not
  retryable (a retry of the AI SDK's would not carry the key the provider
  made) and says that the outcome is not known. It names the call's key, also
  as `data.idempotencyKey`: sent again with the same arguments and that key in
  `headers`, the call gets the image the API made, if it made one, and makes
  one only if it did not. `GET /v1/usage` cannot tell which it was: it only
  counts an image once it has finished, as one more request of that model in
  that hour.
- When every try was answered with such a 503 or 504, none of them made or
  charged anything, and the error says so, with the API's message (which asks
  for the call again in a minute) and the call's key. It is not retryable either: a
  retry of the AI SDK's would come within seconds.
- A submit turned away for the rate (429) made nothing, and is sent once more
  after the wait the answer asks for.
- Once the task exists, a poll that fails is tried again until the time limit,
  and the download is tried up to three times. What still fails is an error
  that is not retryable, names the task (`data.taskId`, and the file's URL
  when there is one) and says to read it at `GET /v1/images/{id}` instead of
  generating again.
- When none of a call's several images can be returned and one of them was
  made, the error is not retryable either, whatever happened to the others,
  and `data.taskIds` names what was made.
- A task that ends `failed` is not charged.

The prices in this file are listed prices. What a call was charged is what
`GET /v1/usage` reports.

## What is not here

- Embeddings, speech and transcription: Kunavo has no model on sale for them
  today, so `kunavo.embeddingModel()` throws `NoSuchModelError`.
- Music: Kunavo has music models, and the AI SDK has no interface for music.
  They are reached through the API (`POST /v1/audio/music/jobs`) or the
  [Kunavo MCP server](https://www.npmjs.com/package/kunavo-mcp).
- Kunavo's Anthropic Messages endpoint and its OpenAI Responses endpoint. This
  provider speaks Chat Completions.

## Development

```bash
npm install
npm test
```

The tests call the AI SDK's own `generateText`, `streamText`, `generateImage`
and `experimental_generateVideo` against a stand-in for the API on
`127.0.0.1`. They also type-check every code sample of this file as printed
and run it against the stand-in. One sample is run with one thing handed to
it: the first video sample leaves the clip's download to the AI SDK, which a
stand-in cannot answer, so the test gives it a download.

## License

MIT

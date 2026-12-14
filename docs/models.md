# Models Configuration

Pi loads available models from a built-in registry and an optional user-defined `models.json`.

## Updating an active model

A catalog refresh updates available choices while the active provider keeps its
installed configuration. Reselect the same provider/model to apply changed
endpoints, compatibility settings, model limits, or configured credential
fallbacks. These settings move together with the provider instance; a failed
selection save leaves the previous runtime configuration in place. Normal
account credential refresh still resolves against the installed configuration.

RPC `get_state` describes the installed model, while `get_available_models`
reports the current catalog. Retaining the last installed model in state does
not restore a removed extension registration's authority for requests or
selection.

## Planning model in the default terminal

The default terminal can use a dedicated planning model while keeping the model
you selected for execution. Set `modelRoles.plan` in your settings, or override it
for one launch with `--plan provider/model[:thinking]`:

```json
{
  "modelRoles": {
    "plan": "anthropic/claude-opus-4-7:high"
  }
}
```

`/plan enter` first enables the read-only planning gate and checkpoints it, then
selects the configured planning model. `--plan-mode` starts the terminal in this
mode. The model must exist in the live registry, including your custom models.
Automatic planning selection respects `disabledProviders` and the most specific
`modelScopeOverrides` for the current session's working directory. `enabledModels`
continues to limit the picker and model cycling, without excluding an explicitly
assigned planning model.
Its credentials, headers, context limit, output limit, and image support come
from its own registered provider. With no planning model configured, planning
uses your current model. An omitted thinking suffix retains your current level,
clamped to the planning model's supported levels.

After the agent submits a proposal, use `/plan review` and approve the displayed
review ID. Approval pins that proposal and restores your previous model and
thinking level; `/plan off` also restores them. These controls do not start an
execution turn or change tool permissions. A successful explicit model or
thinking selection while planning takes precedence over restoration, including
reselecting the current value. Automatic planning transitions preserve an armed
`/prewalk`; explicit selections keep their existing disarm behavior. A provider
failover during planning remains part of that planning role, so approving or
leaving the plan still restores the execution model.

If a checkpoint or model restoration fails, the terminal reports the failure
and does not advertise execution readiness. Resolve a checkpoint or credential
error and use `/plan save` to retry; an accepted approval does not need to be
repeated. If entering plan mode could not save its checkpoint, a later
successful `/plan save` finishes the deferred planning-model selection unless
you explicitly selected a model or thinking level in the meantime. An
indeterminate native model save blocks provider access separately:
resolve the storage error, reopen the saved session, and select the intended
model explicitly. `/plan save` cannot clear that block. If the configured
planning model cannot be selected, the read-only gate remains active and the
terminal reports the current model. An explicit API key stays with the provider
selected when the key was supplied, including when that provider is restored.

Automatic restoration belongs to the current running session and branch. A
session replacement, navigation to a different branch, or a newer model
selection retires that restoration. After restarting during planning, explicitly
select your intended execution model when leaving plan mode.

## Location

| Path | Description |
|------|-------------|
| `~/.pi/agent/models.json` | User-defined model overrides and custom providers |
| `~/.pi/agent/models.fetched.json` | Generated v2 live-catalog membership, reasoning tiers, and serving tiers; managed only by `--persist-models` |

Do not hand-edit `models.fetched.json`. Its provider/model IDs are bound to the
fetching endpoint and transport shape by a non-secret fingerprint and timestamp. The
fingerprint excludes credential values, URL query values, and header values, so it
cannot serve as an offline credential verifier. It binds recognized credential-query
ordered name/presence shape (including exact query-name casing) and
case-insensitive header name/presence shape. A non-empty query/header value
outside a recognized credential channel may select a tenant or deployment; Pi
therefore refuses persistence for that route and ignores legacy generated membership
under such a current route. Pi ignores mismatched generated rows and asks you to
refresh them. Because the fingerprint deliberately excludes credential values,
switching accounts without changing the endpoint/transport shape does not
invalidate saved membership automatically; rerun
`--fetch-models <provider> --refresh-models --persist-models` after such a switch.
Inference requests still resolve the current account's credential, while only
the opt-in saved model list can remain stale. Hand-authored `models.json` remains
authoritative.

Each generated model row contains its `id` and may contain `reasoningLevels`,
normally a non-empty list of at most seven distinct canonical thinking tiers.
Discovery reads `supported_reasoning_levels` from the model row or its `metadata`
object (metadata takes precedence), accepting tier strings or objects with an
`effort` string. `none` becomes `off`; unknown values are ignored. Empty, malformed,
unknown-only, or oversized advertisements leave existing capabilities unchanged
for these providers. Morse's explicit empty effort list has a separate meaning:
fixed reasoning is saved as an empty `reasoningLevels` with
`reasoningRequired: true`; a nonreasoning model is saved with only `off`. Conflicting advertisements
for the same normalized model ID are ignored.

Usable tiers update thinking choices and request encoding while preserving
bundled context limits, pricing, input types, and other model metadata. Unsupported
tiers are explicitly disabled so sparse ladders such as only `xhigh` clamp
correctly. The selected effort still comes from your configuration; a provider's
`default_reasoning_level` does not change it. Manual provider and model overrides
load last, including explicit `reasoning: false`, `supportsReasoningEffort: false`,
and null `thinkingLevelMap` entries. A provider's `compat` merges field by field
with the discovered settings, and each `thinkingLevelMap` entry refines the
discovered map for its level only. Generated rows cannot supply endpoints,
credentials, headers, or arbitrary compatibility settings.

Discovery also reads `service_tiers` from model rows or their `metadata` objects
(nested metadata takes precedence). Entries may be strings or objects with an
`id`, such as `"ultrafast"` or `{"id":"ultrafast"}`. The recognized values are
`auto`, `default`, `flex`, `scale`, `priority`, and `ultrafast`. Valid declarations
survive the process cache and are saved as `serviceTiers` in generated rows.
Unknown values, malformed or oversized advertisements, and conflicting rows for
the same model cannot grant support. Serving tiers are independent of reasoning
tiers: discovering either never selects one for your requests.

Both terminal frontends accept `/fast ultrafast` (also `/fast ultra`), `/fast priority`, `/fast flex`,
`/fast scale`, and `/fast default`, as well as `/fast on`, `/fast off`, and
`/fast status`. Bare `/fast` toggles priority on or the selected tier off;
`/fast on` preserves an already selected priority or ultrafast tier. These are
live-session settings. Unsupported choices leave your selection unchanged.
After a model switch, each request checks whether the selected model supports
that tier and omits unsupported fields.

Custom OpenAI Completions and Responses routes must advertise a tier before Pi
sends it. Codex requires an advertisement for `ultrafast`; a non-empty Codex
advertisement also controls `priority` and `scale`. Existing first-party and
OpenRouter defaults remain available, and Anthropic priority still maps to
`speed: "fast"` on models that support it. For a route whose catalog omits its
capabilities, declare them explicitly in your hand-authored `models.json`:

```json
{
  "providers": {
    "my-relay": {
      "api": "openai-responses",
      "baseUrl": "https://relay.example/v1",
      "modelOverrides": {
        "my-model": { "serviceTiers": ["priority", "ultrafast"] }
      }
    }
  }
}
```

An exact model's `serviceTiers` overrides its `compat.serviceTiers`; either can
override discovered capabilities. Provider-wide `compat.serviceTiers` applies to
all its models unless overridden per model. An empty manual list withdraws
advertised custom-route support. Catalog refresh never rewrites these manual
declarations or the active request's selected tier.

Legacy `pi.models.fetched.v1` files lack the endpoint and transport provenance
required by v2 and are preserved rather than overwritten automatically. Move
the legacy file aside to `models.fetched.v1.backup.json`, then run a verified
live `--fetch-models <provider> --refresh-models --persist-models` command to
create a v2 catalog.

## Schema

The root object contains a `providers` map.

```json
{
  "providers": {
    "openai": { ... },
    "anthropic": { ... },
    "ollama": { ... }
  }
}
```

### Provider Config

| Field | Type | Description |
|-------|------|-------------|
| `baseUrl` | string | Base API URL (e.g. `https://api.openai.com/v1`) |
| `api` | string | Protocol adapter (e.g. `openai-completions`, `openai-responses`, `anthropic-messages`, `google-generative-ai`, `google-vertex`) |
| `apiKey` | string | Fallback API key, env var name, or shell command after normal runtime credential resolution (see Secret Resolution) |
| `models` | object[] | List of models. If omitted, provider settings override built-in config for that provider. |
| `modelOverrides` | object | Per-model patches keyed by model id (any Model Config field except `id`, plus `compat`). Never replaces the catalog: a known id is patched, an unknown id under a bundled provider is added from that provider's defaults. |
| `headers` | object | Custom HTTP headers |
| `authHeader` | boolean | If true, sends key in `Authorization: Bearer <key>` |
| `compat` | object | Compatibility flags |

If `models` is provided, built-in models for that provider are replaced with the list in `models.json`.

`modelOverrides` is the way to tune one model of a bundled provider without redefining the provider. The common case is pinning OpenRouter routing for an account with an upstream-provider allow-list (same spelling as upstream pi, so a shared `models.json` works for both):

```json
{
  "providers": {
    "openrouter": {
      "modelOverrides": {
        "deepseek/deepseek-v4-pro": {
          "maxTokens": 65536,
          "compat": {
            "openRouterRouting": { "provider": { "only": ["deepseek"], "allow_fallbacks": false } }
          }
        }
      }
    }
  }
}
```

Every key of `compat.openRouterRouting` is copied verbatim onto the top level of the OpenRouter request body (`provider`, `models`, `route`, …). `pi --model openrouter/deepseek/deepseek-v4-pro` then resolves to the patched entry.

### Model Config

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Model ID sent to API |
| `name` | string | Display name |
| `contextWindow` | number | Context window size in tokens |
| `maxTokens` | number | Max output tokens |
| `reasoning` | boolean | True if model supports extended thinking |
| `input` | string[] | Any of `"text"`, `"image"`, `"video"`, `"audio"`. Unknown labels are dropped with a warning. Gemini-family transports accept native audio/video. OpenAI Chat Completions accepts native WAV/MP3 when the model declares `"audio"` and supplies audio pricing; unsupported media becomes a visible text placeholder. Custom models and `modelOverrides` both preserve these capabilities |
| `cost` | object | Text/cache cost per million tokens, with optional separate `audio` rates |

### Native audio with OpenAI Chat Completions

The bundled `openai/gpt-audio-1.5` model accepts native WAV and MP3 input and
returns text, including tool calls. Select it with `pi --model openai/gpt-audio-1.5`.
Audio can come from an attached file, `read_media`, or an SDK/RPC/ACP native media
block. Audio returned by a tool is sent after the complete group of tool replies.
Saved session media is replayed through the same transport.

For a custom audio-capable Chat Completions model, declare `"audio"` in `input`
and provide separate rates in `cost.audio`. For example, the bundled model uses:

```json
{
  "id": "gpt-audio-1.5",
  "api": "openai-completions",
  "input": ["text", "audio"],
  "cost": {
    "input": 2.5,
    "output": 10,
    "audio": { "input": 32, "output": 64 }
  }
}
```

All rates are per million tokens. Omitted audio rates are unknown; an explicit
`0` means free. Audio requests require a known input rate and streamed usage.
Pi prices text and audio separately and keeps context-token totals separate from
billable token counts. If the provider omits required audio billing or reports
cached tokens without enough detail to price the modalities, the spending
account refuses further requests unless an authoritative provider bill resolves
the amount. Accounting failures remain recorded when the session is resumed.

The Chat transport validates native payloads before dispatch, including provider
request hooks: at most 10 MiB decoded per audio block, 32 audio blocks, and 64 MiB
decoded audio per request. The configured ingress limit (64 MiB per media item by
default) still applies. Video and unsupported audio formats retain omission
placeholders; OpenAI Responses and Codex do not use this Chat audio path.

Provider contract and published rates:
[audio in Chat Completions](https://developers.openai.com/api/docs/guides/audio-chat-completions)
and [GPT-Audio-1.5](https://developers.openai.com/api/docs/models/gpt-audio-1.5).

### Compatibility Flags (`compat`)

| Field | Description |
|-------|-------------|
| `supportsStore` | Enable OpenAI `store` parameter (where supported) |
| `supportsDeveloperRole` | Use `developer` role instead of `system` (OpenAI o1/o3) |
| `supportsReasoningEffort` | Send `reasoning_effort` param (OpenAI) |
| `supportsUsageInStreaming` | Expect usage fields in streaming responses |
| `maxTokensField` | Override param name (e.g., `max_completion_tokens`) |
| `systemRoleName` | Role used for the system prompt message (e.g. `developer`) |
| `customHeaders` | Extra HTTP headers for every request to this model/provider |
| `openRouterRouting` | OpenRouter routing metadata (JSON object), merged verbatim into the request body top level (e.g. `{"provider": {"only": ["deepseek"], "allow_fallbacks": false}}`). Merged after everything else, so a `reasoning` or `store` key here overrides what pi would send |
| `vercelGatewayRouting` | Vercel gateway routing metadata (JSON object) |
| `thinkingFormat` | Request-side reasoning dialect on the `openai-completions` transport. `"deepseek"` sends DeepSeek's `thinking: {type}` + `reasoning_effort`; `"openrouter"` sends OpenRouter's normalized `reasoning: {effort}` object (the default for reasoning models on the `openrouter` provider or any `openrouter.ai` base URL); any other value (`"openai"`, `"zai"`, `"qwen"`) sends no reasoning controls. Vendor dialects are never sent through the OpenRouter gateway |
| `thinkingLevelMap` | Per-level override of the value a transport emits for pi's `off`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`, e.g. `{"xhigh": "max"}`. Declaring `xhigh`/`max` also unclamps them for that model. On OpenRouter a positive integer becomes `reasoning.max_tokens` (for models that take a budget), any other string is sent as `reasoning.effort`, and mapping `off` (e.g. `{"off": "none"}`) forces thinking off on a model that reasons by default |

#### OpenRouter reasoning

Reasoning models on the `openrouter` provider forward pi's thinking level as OpenRouter's normalized `reasoning` object — `--thinking high` sends `"reasoning": {"effort": "high"}`; `off` sends nothing unless mapped. To hand a token budget to a model that takes one instead:

```json
{
  "providers": {
    "openrouter": {
      "modelOverrides": {
        "anthropic/claude-sonnet-4.6": {
          "thinkingLevelMap": { "low": "2048", "medium": "8192", "high": "16000", "off": "none" }
        }
      }
    }
  }
}
```

A custom OpenAI-compatible proxy that speaks the same shape can opt in with `"compat": {"thinkingFormat": "openrouter"}`.

### DeepSeek tool calls emitted as text

Some DeepSeek endpoints return tool markup in the assistant's text channel
instead of the structured `tool_calls` field. The OpenAI-compatible transport
recovers those calls automatically for the `deepseek` provider and for models
whose path components explicitly identify DeepSeek, such as
`deepseek/deepseek-chat`. Unrelated models keep their ordinary text behavior.

Recovery recognizes DeepSeek's DSML invocation/parameter format and V3
template markers, including the documented fullwidth-bar and separator
variants. String parameters remain strings; DSML parameters marked
`string="false"` must contain complete JSON. Template arguments must be a
complete JSON object. Duplicate JSON keys, repeated DSML parameters, invalid
function names, incomplete envelopes, and oversized captures are rejected.
The parser never repairs missing arguments or invents values.

Ordinary prose streams as it arrives. Once a possible tool envelope begins,
its tail is withheld until the terminal response so incomplete markup does
not enter conversation replay. Code fences and closed inline-code examples
are protected by a conservative quotation guard: a fence opens only at the
start of a line, and an inline-code span closes on its own line, so a stray
backtick in earlier prose does not hide a later call. `<think>` envelopes remain
text, and their contents are excluded from tool recovery even when a closing
tag never arrives. Captured markup is limited to 1 MiB and 128 recovered calls
per response.

Structured native calls remain authoritative if the endpoint supplies them:
the text copy is not executed again, and a malformed text copy does not
invalidate otherwise valid native calls. Native arguments still undergo
their existing strict validation. Without native calls, malformed recovered
markup fails the response before any completed tool call is emitted.
Token-limited, failed, and aborted responses cannot gain recovered calls.

Successful recovery creates the same tool events and assistant content as a
structured call. Normal tool registration, argument validation, approvals,
execution, and session persistence still apply. No tools are enabled or
executed by the parser itself.

Implementation: `src/providers/openai_deepseek.rs`, integrated by
`src/providers/openai.rs`. Streaming regressions live in
`src/providers/openai_deepseek_tests.rs`. These regression tests were authored
and source-reviewed; DSR execution was unavailable in the implementation
environment, so a passing quality gate is not claimed.

## Morse

Run `pi --fetch-models morse --refresh-models` to list the public catalog.
With `MORSE_API_KEY` configured, the same command lists models available to
your account. Select a returned ID with `pi --provider morse --model <id>`.
Inference uses the API key. [Morse model catalog](https://trymorse.ai/inference/docs/models)

To use the discovered models' capabilities in subsequent sessions, persist the
catalog:

```bash
pi --fetch-models morse --refresh-models --persist-models
```

The generated catalog retains chat models' text/image input support, context
and output limits, tool availability, and advertised reasoning efforts. Morse
can serve a model at several privacy tiers with different capabilities. Pi uses
the smallest advertised token limits and input types supported across those
tiers, since a model selection does not pin a particular tier. Explicit
`models.json` settings remain authoritative over discovered capabilities.
Discovered output limits reduce the default request budget when necessary, but
do not raise it above the preset's 16,384 tokens: Morse reserves credit for the
requested output budget. Set a model's `maxTokens` explicitly in `models.json`
to opt into a larger budget supported by that model and route.

An explicit empty `reasoning_efforts` list with `always_reasons: true` means the
model always reasons and has no adjustable effort. Pi shows `fixed (always on)`
in thinking commands and `fixed` in terminal badges, omits `reasoning_effort`,
and rejects attempts to change or disable that reasoning. An empty list without
`always_reasons: true` identifies a nonreasoning model. Missing or malformed
metadata leaves existing capabilities unchanged.
[Morse reasoning capabilities](https://trymorse.ai/inference/docs/api/models)

For models that advertise `none` as a selectable effort, thinking `off` sends
`reasoning_effort: "none"`; omitting the field would select the model's default.
Assistant reasoning is retained across tool continuations only when it belongs
to the same provider, API, and model, including models with fixed reasoning.

## Bundled Provider Registry

The canonical list of bundled providers, aliases, auth environment keys, and
onboarding modes, generated from `PROVIDER_METADATA` in
`src/provider_metadata.rs`. Do not edit the table by hand — regenerate with
`PI_BLESS_MODELS_DOC=1 cargo test --test provider_metadata_comprehensive docs_models_provider_table_matches_registry`.

<!-- PROVIDER_TABLE:BEGIN -->

| Provider ID | Name | Aliases | Auth env keys | Onboarding |
|---|---|---|---|---|
| `anthropic` | Anthropic | - | `ANTHROPIC_API_KEY` | native |
| `openai` | OpenAI | - | `OPENAI_API_KEY` | native |
| `openai-codex` | OpenAI Codex (ChatGPT) | codex, chatgpt-codex | - | native adapter |
| `google` | Google Gemini | gemini | `GOOGLE_API_KEY`, `GEMINI_API_KEY` | native |
| `google-gemini-cli` | Google Cloud Code Assist | gemini-cli | - | native adapter |
| `google-antigravity` | Google Antigravity | antigravity | - | native adapter |
| `cohere` | Cohere | - | `COHERE_API_KEY` | native |
| `cursor` | Cursor | cursor-agent | `CURSOR_API_KEY`, `CURSOR_ACCESS_TOKEN` | native |
| `groq` | Groq | - | `GROQ_API_KEY` | openai-compatible preset |
| `deepinfra` | Deep Infra | deep-infra | `DEEPINFRA_API_KEY` | openai-compatible preset |
| `cerebras` | Cerebras | - | `CEREBRAS_API_KEY` | openai-compatible preset |
| `atlascloud` | Atlas Cloud | atlas-cloud, atlas | `ATLASCLOUD_API_KEY`, `ATLAS_CLOUD_API_KEY` | openai-compatible preset |
| `openrouter` | OpenRouter | open-router | `OPENROUTER_API_KEY` | openai-compatible preset |
| `orcarouter` | OrcaRouter | orca | `ORCAROUTER_API_KEY` | openai-compatible preset |
| `mistral` | Mistral AI | mistralai | `MISTRAL_API_KEY` | openai-compatible preset |
| `moonshotai` | Moonshot AI | moonshot, kimi | `MOONSHOT_API_KEY`, `KIMI_API_KEY` | openai-compatible preset |
| `alibaba` | Alibaba (Qwen) | dashscope, qwen | `DASHSCOPE_API_KEY`, `QWEN_API_KEY` | openai-compatible preset |
| `deepseek` | DeepSeek | deep-seek | `DEEPSEEK_API_KEY` | openai-compatible preset |
| `fireworks` | Fireworks AI | fireworks-ai | `FIREWORKS_API_KEY` | openai-compatible preset |
| `togetherai` | Together AI | together, together-ai | `TOGETHER_API_KEY`, `TOGETHER_AI_API_KEY` | openai-compatible preset |
| `perplexity` | Perplexity | pplx | `PERPLEXITY_API_KEY` | openai-compatible preset |
| `xai` | xAI (Grok) | grok, x-ai | `XAI_API_KEY` | openai-compatible preset |
| `302ai` | 302.AI | - | `302AI_API_KEY` | openai-compatible preset |
| `abacus` | Abacus AI | - | `ABACUS_API_KEY` | openai-compatible preset |
| `aihubmix` | AIHubMix | - | `AIHUBMIX_API_KEY` | openai-compatible preset |
| `bailing` | Bailing | - | `BAILING_API_TOKEN` | openai-compatible preset |
| `berget` | Berget | - | `BERGET_API_KEY` | openai-compatible preset |
| `chutes` | Chutes | - | `CHUTES_API_KEY` | openai-compatible preset |
| `cortecs` | Cortecs | - | `CORTECS_API_KEY` | openai-compatible preset |
| `fastrouter` | FastRouter | - | `FASTROUTER_API_KEY` | openai-compatible preset |
| `firmware` | Firmware | - | `FIRMWARE_API_KEY` | openai-compatible preset |
| `friendli` | Friendli | - | `FRIENDLI_TOKEN` | openai-compatible preset |
| `helicone` | Helicone | - | `HELICONE_API_KEY` | openai-compatible preset |
| `huggingface` | Hugging Face | hf, hugging-face | `HF_TOKEN` | openai-compatible preset |
| `iflowcn` | iFlow | - | `IFLOW_API_KEY` | openai-compatible preset |
| `inception` | Inception | - | `INCEPTION_API_KEY` | openai-compatible preset |
| `inference` | Inference | - | `INFERENCE_API_KEY` | openai-compatible preset |
| `io-net` | io.net | - | `IOINTELLIGENCE_API_KEY` | openai-compatible preset |
| `jiekou` | Jiekou | - | `JIEKOU_API_KEY` | openai-compatible preset |
| `lucidquery` | LucidQuery | - | `LUCIDQUERY_API_KEY` | openai-compatible preset |
| `moark` | Moark | - | `MOARK_API_KEY` | openai-compatible preset |
| `morph` | Morph | - | `MORPH_API_KEY` | openai-compatible preset |
| `morse` | Morse | - | `MORSE_API_KEY` | openai-compatible preset |
| `nano-gpt` | NanoGPT | nanogpt | `NANO_GPT_API_KEY` | openai-compatible preset |
| `nova` | Nova | - | `NOVA_API_KEY` | openai-compatible preset |
| `novita-ai` | Novita AI | novita | `NOVITA_API_KEY` | openai-compatible preset |
| `nvidia` | NVIDIA NIM | nim, nvidia-nim | `NVIDIA_API_KEY` | openai-compatible preset |
| `poe` | Poe | - | `POE_API_KEY` | openai-compatible preset |
| `privatemode-ai` | PrivateMode AI | - | `PRIVATEMODE_API_KEY` | openai-compatible preset |
| `requesty` | Requesty | - | `REQUESTY_API_KEY` | openai-compatible preset |
| `submodel` | Submodel | - | `SUBMODEL_INSTAGEN_ACCESS_KEY` | openai-compatible preset |
| `synthetic` | Synthetic | - | `SYNTHETIC_API_KEY` | openai-compatible preset |
| `vivgrid` | Vivgrid | - | `VIVGRID_API_KEY` | openai-compatible preset |
| `vultr` | Vultr | - | `VULTR_API_KEY` | openai-compatible preset |
| `wandb` | Weights & Biases | - | `WANDB_API_KEY` | openai-compatible preset |
| `xiaomi` | Xiaomi | - | `XIAOMI_API_KEY` | openai-compatible preset |
| `alibaba-cn` | Alibaba China | - | `DASHSCOPE_API_KEY` | openai-compatible preset |
| `alibaba-us` | Alibaba US | - | `DASHSCOPE_API_KEY`, `QWEN_API_KEY` | openai-compatible preset |
| `kimi-for-coding` | Kimi for Coding | kimi-coding, kimi-code | `KIMI_API_KEY` | openai-compatible preset |
| `minimax` | MiniMax | - | `MINIMAX_API_KEY` | openai-compatible preset |
| `minimax-cn` | MiniMax China | - | `MINIMAX_CN_API_KEY` | openai-compatible preset |
| `minimax-coding-plan` | MiniMax Coding Plan | - | `MINIMAX_API_KEY` | openai-compatible preset |
| `minimax-cn-coding-plan` | MiniMax China Coding Plan | - | `MINIMAX_CN_API_KEY` | openai-compatible preset |
| `modelscope` | ModelScope | - | `MODELSCOPE_API_KEY` | openai-compatible preset |
| `moonshotai-cn` | Moonshot AI China | - | `MOONSHOT_API_KEY` | openai-compatible preset |
| `nebius` | Nebius | - | `NEBIUS_API_KEY` | openai-compatible preset |
| `ovhcloud` | OVHcloud | - | `OVHCLOUD_API_KEY` | openai-compatible preset |
| `scaleway` | Scaleway | - | `SCALEWAY_API_KEY` | openai-compatible preset |
| `stackit` | STACKIT | - | `STACKIT_API_KEY` | openai-compatible preset |
| `siliconflow` | SiliconFlow | silicon-flow | `SILICONFLOW_API_KEY` | openai-compatible preset |
| `siliconflow-cn` | SiliconFlow China | - | `SILICONFLOW_CN_API_KEY` | openai-compatible preset |
| `upstage` | Upstage | - | `UPSTAGE_API_KEY` | openai-compatible preset |
| `venice` | Venice AI | - | `VENICE_API_KEY` | openai-compatible preset |
| `zai` | Zai | - | `ZHIPU_API_KEY` | openai-compatible preset |
| `zai-coding-plan` | Zai Coding Plan | - | `ZHIPU_API_KEY` | openai-compatible preset |
| `zhipuai` | Zhipu AI | zhipu, glm | `ZHIPU_API_KEY` | openai-compatible preset |
| `zhipuai-coding-plan` | Zhipu AI Coding Plan | - | `ZHIPU_API_KEY` | openai-compatible preset |
| `baseten` | Baseten | - | `BASETEN_API_KEY` | openai-compatible preset |
| `llama` | Meta Llama | - | `LLAMA_API_KEY` | openai-compatible preset |
| `lmstudio` | LM Studio | lm-studio | `LMSTUDIO_API_KEY` | openai-compatible preset |
| `ollama` | Ollama | - | - | openai-compatible preset |
| `llamacpp` | llama.cpp | llama-cpp, llama.cpp, llama-server | - | openai-compatible preset |
| `mistralrs` | mistral.rs | mistral.rs, mistral-rs | - | openai-compatible preset |
| `ollama-cloud` | Ollama Cloud | - | `OLLAMA_API_KEY` | openai-compatible preset |
| `opencode` | OpenCode | opencode-zen | `OPENCODE_API_KEY` | openai-compatible preset |
| `vercel` | Vercel AI | vercel-ai-gateway | `AI_GATEWAY_API_KEY` | openai-compatible preset |
| `zenmux` | ZenMux | - | `ZENMUX_API_KEY` | openai-compatible preset |
| `gmi` | GMI Cloud | gmi-cloud, gmi-serving | `GMI_API_KEY` | openai-compatible preset |
| `coreweave` | CoreWeave Serverless Inference | coreweave-serverless | `COREWEAVE_API_KEY`, `WANDB_API_KEY` | openai-compatible preset |
| `sakana` | Sakana AI | sakana-ai | `SAKANA_API_KEY`, `FUGU_API_KEY` | openai-compatible preset |
| `wafer` | Wafer Serverless | wafer-serverless | `WAFER_SERVERLESS_API_KEY` | openai-compatible preset |
| `qianfan` | Qianfan (Baidu) | baidu-qianfan | `QIANFAN_API_KEY` | openai-compatible preset |
| `umans` | Umans AI Coding Plan | umans-ai | `UMANS_AI_CODING_PLAN_API_KEY` | openai-compatible preset |
| `kilo` | Kilo Gateway | kilo-gateway, kilo-ai | `KILO_API_KEY` | openai-compatible preset |
| `opencode-go` | OpenCode Go | - | `OPENCODE_API_KEY` | openai-compatible preset |
| `cloudflare-ai-gateway` | Cloudflare AI Gateway | - | `CLOUDFLARE_API_TOKEN` | openai-compatible preset |
| `cloudflare-workers-ai` | Cloudflare Workers AI | - | `CLOUDFLARE_API_TOKEN` | openai-compatible preset |
| `google-vertex` | Google Vertex AI | vertexai, google-vertex-anthropic | `GOOGLE_CLOUD_API_KEY`, `VERTEX_API_KEY` | native |
| `amazon-bedrock` | Amazon Bedrock | bedrock | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_BEARER_TOKEN_BEDROCK`, `AWS_PROFILE`, `AWS_REGION` | native adapter |
| `sap-ai-core` | SAP AI Core | sap | `AICORE_SERVICE_KEY`, `SAP_AI_CORE_CLIENT_ID`, `SAP_AI_CORE_CLIENT_SECRET`, `SAP_AI_CORE_TOKEN_URL`, `SAP_AI_CORE_SERVICE_URL` | native adapter |
| `v0` | v0 by Vercel | - | `V0_API_KEY` | native adapter |
| `azure-openai` | Azure OpenAI | azure, azure_openai, azure-cognitive-services, azure-openai-responses | `AZURE_OPENAI_API_KEY` | native adapter |
| `github-copilot` | GitHub Copilot | copilot, github-copilot-enterprise | `GITHUB_COPILOT_API_KEY`, `GITHUB_TOKEN` | native adapter |
| `gitlab` | GitLab Duo | gitlab-duo | `GITLAB_TOKEN`, `GITLAB_API_KEY` | native adapter |

<!-- PROVIDER_TABLE:END -->

## Examples

### 1. Override OpenAI Base URL (e.g. for Groq)

```json
{
  "providers": {
    "openai": {
      "baseUrl": "https://api.groq.com/openai/v1",
      "apiKey": "gsk_...",
      "models": [
        {
          "id": "llama3-70b-8192",
          "name": "Groq Llama 3 70B",
          "contextWindow": 8192
        }
      ]
    }
  }
}
```

### 2. Azure OpenAI

Azure requires resource-specific URLs and `api-key` header instead of Bearer token.

```json
{
  "providers": {
    "azure-openai": {
      "api": "openai-completions",
      "baseUrl": "https://my-resource.openai.azure.com/openai/deployments/my-deployment",
      "apiKey": "...",
      "authHeader": false,
      "headers": {
        "api-key": "..."
      },
      "models": [
        {
          "id": "gpt-4",
          "contextWindow": 128000
        }
      ]
    }
  }
}
```

### 3. Local LLM (Ollama)

```json
{
  "providers": {
    "ollama": {
      "api": "openai-completions",
      "baseUrl": "http://localhost:11434/v1",
      "apiKey": "ollama",
      "models": [
        {
          "id": "llama3",
          "contextWindow": 8192
        }
      ]
    }
  }
}
```

## Secret Resolution

API keys can be plain strings, environment variables, or shell commands.

Normal runtime credentials—explicit overrides, provider environment variables,
stored auth, and supported external-provider credentials—take precedence over
the provider route's `apiKey`. The `models.json` value is used only when normal
runtime resolution finds no non-empty credential.

- **Environment Variable**: If the string matches an env var name (e.g. `OPENAI_API_KEY`), it is resolved.
- **Shell Command**: Prefix with `!` to execute a command.

```json
{
  "providers": {
    "openai": {
      "apiKey": "!pass show api/openai"
    }
  }
}
```

Shell commands run via `sh -c` on Unix and `cmd /C` on Windows.

### Local providers (no API key)

`ollama`, `llamacpp` (llama.cpp's `llama-server`), `mistralrs` (mistral.rs), and
`lmstudio` are recognized built-in **local** providers. `ollama`, `llamacpp`, and
`mistralrs` require **no API key** — they expose an OpenAI-compatible server on
localhost and are called without an `Authorization` header. They work
out-of-the-box without a `models.json` entry:

```bash
# Defaults: llama-server -> http://127.0.0.1:8080/v1, mistral.rs -> http://127.0.0.1:1234/v1
pi --provider llamacpp  --model ggml-org/gemma-4-E4B-it-GGUF -p "hi"
pi --provider mistralrs --model default -p "hi"
```

Provider aliases are accepted: `llama.cpp` / `llama-cpp` / `llama-server` ->
`llamacpp`, and `mistral.rs` / `mistral-rs` -> `mistralrs`.

To point at a non-default host/port, add a `models.json` entry (no `apiKey`
needed):

```json
{
  "providers": {
    "llamacpp": {
      "baseUrl": "http://127.0.0.1:9090/v1",
      "models": [ { "id": "my-model" } ]
    }
  }
}
```

## User Model Override (extending the bundled snapshot)

Pi ships with a snapshot of every provider's discovery endpoint at
`docs/provider-upstream-model-ids-snapshot.json`. The snapshot is regenerated
ahead of releases, but a new model from a provider (e.g. Anthropic shipping a
new Opus version) is invisible to `/model` until the next release.

Drop a JSON file at `<config_dir>/pi/models-override.json` to extend the
snapshot at runtime. The file uses the same shape as the bundled snapshot:

```json
{
  "anthropic": ["claude-opus-4-7"],
  "openrouter": ["anthropic/claude-opus-4-7"]
}
```

`<config_dir>` is whatever `dirs::config_dir()` reports — `~/.config` on Linux,
`~/Library/Application Support` on macOS, `%APPDATA%` on Windows. Set
`PI_MODELS_OVERRIDE=/path/to/file.json` in the environment to point pi at a
file outside the standard config directory.

Behavior:

- **Additive only.** Override entries union with the bundled snapshot. There
  is no way to *remove* a bundled model via the override file; the provider's
  next refresh will reintroduce anything you delete.
- **Survives upgrades.** The override file is in your user config directory,
  not in pi's binary, so model entries you add stay across releases until the
  bundled snapshot catches up — then they dedupe automatically.
- **Fail-safe.** A missing or malformed override file logs a debug/warning
  line and is treated as empty so a typo never breaks pi startup.
- **Provider IDs must match canonical names.** Use `anthropic`, `openai`,
  `openrouter`, etc. (the keys you see in
  `docs/provider-upstream-model-ids-snapshot.json`).

The override only affects the `/model` autocomplete catalog. To actually call
a model that pi does not yet have a built-in route for, also configure the
provider in `models.json` (sections above) — pi already routes any
`anthropic/<id>` value through the Anthropic API regardless of whether the ID
is in the snapshot.

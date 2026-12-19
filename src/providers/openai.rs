//! OpenAI Chat Completions API provider implementation.
//!
//! This module implements the Provider trait for the OpenAI Chat Completions API,
//! supporting streaming responses and tool use. Compatible with:
//! - OpenAI direct API (api.openai.com)
//! - Azure OpenAI
//! - Any OpenAI-compatible API (Groq, Together, etc.)

use std::borrow::Cow;

use crate::auth::{
    AUTH_RESOLUTION_LOCK_TIMEOUT, AuthStorage, AuthStorageLoadFailure,
    resolve_ambient_sap_auth_token_with_client, resolve_sap_auth_candidate_with_client,
    resolve_sap_auth_token_with_client,
};
use crate::config::Config;
use crate::error::{Error, Result};
use crate::http::client::Client;
use crate::model::{
    AssistantMessage, BillingTokenCounts, BillingUsage, ContentBlock, Message, StopReason,
    StreamEvent, TextContent, ThinkingContent, ThinkingLevel, ToolCall, Usage, UserContent,
};
use crate::models::CompatConfig;
use crate::provider::{Context, Provider, StreamOptions, ToolDef};
use crate::provider_metadata::canonical_provider_id;
use crate::sse::SseStream;
use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::{self, Stream};
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::pin::Pin;

#[path = "openai_completion.rs"]
pub(super) mod completion;
#[path = "openai_deepseek.rs"]
mod deepseek;
#[path = "openai_openrouter.rs"]
mod openrouter;

// ============================================================================
// Constants
// ============================================================================

const OPENAI_API_URL: &str = "https://api.openai.com/v1/chat/completions";
const DEFAULT_MAX_TOKENS: u32 = 4096;
const MAX_API_ERROR_BODY_BYTES: usize = 64 * 1024;
const MAX_READY_EVENTS_PER_YIELD: usize = 64;
// Local transport bounds, independent of the upstream service's limits.
// Ingress still applies media.maxBytes (64 MiB by default) before session edits.
const MAX_AUDIO_BLOCK_BYTES: u64 = 10 * 1024 * 1024;
const MAX_AUDIO_REQUEST_BYTES: u64 = 64 * 1024 * 1024;
const MAX_AUDIO_BLOCKS: usize = 32;
const OPENROUTER_DEFAULT_HTTP_REFERER: &str = "https://github.com/Dicklesworthstone/pi_agent_rust";
const OPENROUTER_DEFAULT_X_TITLE: &str = "Pi Agent Rust";

type EventStream = Pin<Box<dyn Stream<Item = Result<StreamEvent>> + Send>>;

#[derive(Default)]
struct AudioInputBudget {
    blocks: usize,
    bytes: u64,
}

impl AudioInputBudget {
    fn admit(&mut self, data: &str) -> Result<()> {
        if self.blocks == MAX_AUDIO_BLOCKS {
            return Err(Error::validation(
                "OpenAI audio input exceeds 32 blocks per request",
            ));
        }
        if data.is_empty() {
            return Err(Error::validation("OpenAI audio input must not be empty"));
        }
        if u64::try_from(data.len()).unwrap_or(u64::MAX) > MAX_AUDIO_BLOCK_BYTES.div_ceil(3) * 4 {
            return Err(Error::validation(
                "OpenAI audio input exceeds the 10 MiB per-block transport limit",
            ));
        }
        let engine = if data.ends_with('=') {
            &base64::engine::general_purpose::STANDARD
        } else {
            &base64::engine::general_purpose::STANDARD_NO_PAD
        };
        // Validate incrementally, without allocating a decoded payload copy.
        let mut reader = base64::read::DecoderReader::new(data.as_bytes(), engine);
        let bytes = std::io::copy(&mut reader, &mut std::io::sink())
            .map_err(|_| Error::validation("OpenAI audio input is not valid standard base64"))?;
        if bytes == 0 || bytes > MAX_AUDIO_BLOCK_BYTES {
            return Err(Error::validation(
                "OpenAI audio input must contain 1 byte to 10 MiB per block",
            ));
        }
        self.bytes = self
            .bytes
            .checked_add(bytes)
            .filter(|bytes| *bytes <= MAX_AUDIO_REQUEST_BYTES)
            .ok_or_else(|| Error::validation("OpenAI audio input exceeds 64 MiB per request"))?;
        self.blocks += 1;
        Ok(())
    }
}

fn native_audio_format(media: &crate::model::MediaContent) -> Option<&'static str> {
    let mime = media.mime_type.split(';').next()?.trim();
    match mime.to_ascii_lowercase().as_str() {
        "audio/wav" | "audio/wave" | "audio/x-wav" | "audio/vnd.wave" => Some("wav"),
        "audio/mpeg" | "audio/mp3" | "audio/x-mp3" => Some("mp3"),
        _ => None,
    }
}

fn native_audio_part(
    media: &crate::model::MediaContent,
    enabled: bool,
) -> Option<OpenAIContentPart<'_>> {
    let format = enabled.then(|| native_audio_format(media)).flatten()?;
    // Persisted unpadded media remains unchanged; only its wire representation
    // receives the padding required by a strict standard-base64 decoder.
    let data = match media.data.len() % 4 {
        2 => Cow::Owned(format!("{}==", media.data)),
        3 => Cow::Owned(format!("{}=", media.data)),
        _ => Cow::Borrowed(media.data.as_str()),
    };
    Some(OpenAIContentPart::InputAudio {
        input_audio: OpenAIInputAudio { data, format },
    })
}

/// Map a role string (which may come from compat config at runtime) to a `Cow<'_, str>`.
///
/// The OpenAI API uses a small, well-known set of role names.  When the value
/// matches one of these we return the corresponding string literal (zero
/// allocation).  For an unknown role name (extremely rare – only possible via
/// exotic compat overrides) we return an owned String.
fn to_cow_role(role: &str) -> Cow<'_, str> {
    match role {
        "system" => Cow::Borrowed("system"),
        "developer" => Cow::Borrowed("developer"),
        "user" => Cow::Borrowed("user"),
        "assistant" => Cow::Borrowed("assistant"),
        "tool" => Cow::Borrowed("tool"),
        "function" => Cow::Borrowed("function"),
        other => Cow::Owned(other.to_string()),
    }
}

fn map_has_any_header(headers: &std::collections::HashMap<String, String>, names: &[&str]) -> bool {
    headers
        .keys()
        .any(|key| names.iter().any(|name| key.eq_ignore_ascii_case(name)))
}

fn authorization_override(
    options: &StreamOptions,
    compat: Option<&CompatConfig>,
) -> Option<String> {
    super::first_non_empty_header_value_case_insensitive(&options.headers, &["authorization"])
        .or_else(|| {
            compat
                .and_then(|compat| compat.custom_headers.as_ref())
                .and_then(|headers| {
                    super::first_non_empty_header_value_case_insensitive(
                        headers,
                        &["authorization"],
                    )
                })
        })
}

fn redacted_api_error_body(body: &str, secrets: &[&str]) -> String {
    crate::auth::redact_known_secrets_bounded(body, secrets, MAX_API_ERROR_BODY_BYTES)
}

fn push_api_error_secret(secrets: &mut Vec<String>, value: &str, authorization: bool) {
    let value = value.trim();
    if value.is_empty() {
        return;
    }
    secrets.push(value.to_string());
    if authorization && let Some(separator) = value.find(char::is_whitespace) {
        let credential = value[separator..].trim();
        if !credential.is_empty() {
            secrets.push(credential.to_string());
        }
    }
}

fn first_non_empty_env(keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|key| {
        std::env::var(key)
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
    })
}

fn openrouter_default_http_referer() -> String {
    first_non_empty_env(&["OPENROUTER_HTTP_REFERER", "PI_OPENROUTER_HTTP_REFERER"])
        .unwrap_or_else(|| OPENROUTER_DEFAULT_HTTP_REFERER.to_string())
}

fn openrouter_default_x_title() -> String {
    first_non_empty_env(&["OPENROUTER_X_TITLE", "PI_OPENROUTER_X_TITLE"])
        .unwrap_or_else(|| OPENROUTER_DEFAULT_X_TITLE.to_string())
}

// ============================================================================
// OpenAI Provider
// ============================================================================

/// OpenAI Chat Completions API provider.
pub struct OpenAIProvider {
    client: Client,
    model: String,
    base_url: String,
    provider: String,
    compat: Option<CompatConfig>,
    auth_path_override: Option<PathBuf>,
    auth_header: bool,
    /// Whether the model is a reasoning model. Gates the DeepSeek thinking
    /// dialect so non-reasoning DeepSeek models (e.g. `deepseek-chat`) never
    /// emit `thinking`/`reasoning_effort` (gh #114). Defaults to `false`; the
    /// registry sets it from `ModelEntry::model.reasoning` via `with_reasoning`.
    reasoning: bool,
    /// Native audio is opt-in per model, never inferred from a compatible URL.
    audio_input: bool,
    model_cost: Option<crate::provider::ModelCost>,
}

impl OpenAIProvider {
    /// Create a new OpenAI provider.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            model: model.into(),
            base_url: OPENAI_API_URL.to_string(),
            provider: "openai".to_string(),
            compat: None,
            auth_path_override: None,
            auth_header: true,
            reasoning: false,
            audio_input: false,
            model_cost: None,
        }
    }

    /// Install the selected model's declared input capabilities.
    #[must_use]
    pub fn with_input_types(mut self, input: &[crate::provider::InputType]) -> Self {
        self.audio_input = input.contains(&crate::provider::InputType::Audio);
        self
    }

    /// Keep native audio admission and usage pricing bound to the selected
    /// model's rates, including an explicitly free audio rate.
    #[must_use]
    pub fn with_model_cost(mut self, cost: crate::provider::ModelCost) -> Self {
        self.model_cost = Some(cost);
        self
    }

    /// Set whether the underlying model is a reasoning model.
    ///
    /// Only consulted by the DeepSeek thinking dialect (`reasoning_style`): a
    /// non-reasoning DeepSeek model serializes with no `thinking`/`reasoning_effort`
    /// (byte-for-byte as before #113), while a reasoning one forwards the level.
    #[must_use]
    pub const fn with_reasoning(mut self, reasoning: bool) -> Self {
        self.reasoning = reasoning;
        self
    }

    /// Override the provider name reported in streamed events.
    ///
    /// This is useful for OpenAI-compatible backends (Groq, Together, etc.) that use this
    /// implementation but should still surface their own provider identifier in session logs.
    #[must_use]
    pub fn with_provider_name(mut self, provider: impl Into<String>) -> Self {
        self.provider = provider.into();
        self
    }

    /// Create with a custom base URL (for Azure, Groq, etc.).
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Create with a custom HTTP client (VCR, test harness, etc.).
    #[must_use]
    pub fn with_client(mut self, client: Client) -> Self {
        self.client = client;
        self
    }

    #[cfg(test)]
    #[must_use]
    fn with_auth_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.auth_path_override = Some(path.into());
        self
    }

    fn auth_path(&self) -> PathBuf {
        self.auth_path_override
            .clone()
            .unwrap_or_else(Config::auth_path)
    }

    /// Attach provider-specific compatibility overrides.
    ///
    /// Overrides are applied during request building (field names, headers,
    /// capability flags) and response parsing (stop-reason mapping).
    #[must_use]
    pub fn with_compat(mut self, compat: Option<CompatConfig>) -> Self {
        self.compat = compat;
        self
    }

    /// Control whether this route generates a Bearer Authorization header.
    /// Custom Authorization headers remain authoritative regardless of this flag.
    #[must_use]
    pub const fn with_auth_header(mut self, enabled: bool) -> Self {
        self.auth_header = enabled;
        self
    }

    /// Detect a provider-specific reasoning dialect for this transport.
    ///
    /// The OpenRouter gateway (by provider id or an `openrouter.ai` base URL)
    /// always uses its normalized `reasoning` object (gh #220): with no
    /// declared `thinkingFormat` it defaults on for reasoning models, and a
    /// declared format other than `"openrouter"` opts out entirely — vendor
    /// dialects such as DeepSeek's `thinking`/`reasoning_effort` never go
    /// through the gateway, which translates `reasoning` itself.
    ///
    /// Elsewhere an explicit catalog `compat.thinkingFormat` declaration wins
    /// (gh #166): `"deepseek"` opts any custom OpenAI-compatible provider into
    /// the DeepSeek dialect regardless of provider id or base URL,
    /// `"openrouter"` opts a proxy into the OpenRouter shape, while any other
    /// declared format opts out. A provider that explicitly declares
    /// `supportsReasoningEffort: true` may use the plain OpenAI effort field,
    /// either with `"openai"` or without a declared format (pi-freeflow).
    ///
    /// When no `thinkingFormat` is declared, DeepSeek is identified the same
    /// way `ModelEntry::is_deepseek_reasoning_model` does it — by the
    /// canonical provider id (so the `deep-seek` alias also matches) or a
    /// `deepseek.com` base URL. Either path applies only to reasoning models,
    /// so a non-reasoning DeepSeek model (e.g. `deepseek-chat`) emits no
    /// `thinking`/`reasoning_effort` (byte-for-byte as before #113, gh #114).
    /// Every other OpenAI-compatible provider is left untouched.
    fn reasoning_style(&self) -> Option<ReasoningStyle> {
        if !self.reasoning {
            return None;
        }
        let declared = self
            .compat
            .as_ref()
            .and_then(|c| c.thinking_format.as_deref())
            .map(str::trim)
            .filter(|format| !format.is_empty());
        if self.is_openrouter() {
            return match declared {
                None => Some(ReasoningStyle::OpenRouter),
                Some(format) if format.eq_ignore_ascii_case("openrouter") => {
                    Some(ReasoningStyle::OpenRouter)
                }
                Some(_) => None,
            };
        }
        if let Some(format) = declared {
            if format.eq_ignore_ascii_case("deepseek") {
                return Some(ReasoningStyle::DeepSeek);
            }
            if format.eq_ignore_ascii_case("openrouter") {
                return Some(ReasoningStyle::OpenRouter);
            }
            if format.eq_ignore_ascii_case("openai") && self.supports_plain_reasoning_effort() {
                return Some(ReasoningStyle::OpenAI);
            }
            return None;
        }
        let provider_is_deepseek = canonical_provider_id(&self.provider)
            .is_some_and(|canonical| canonical == "deepseek")
            || self.provider.eq_ignore_ascii_case("deepseek");
        let base_is_deepseek = self.base_url.to_ascii_lowercase().contains("deepseek.com");
        if provider_is_deepseek || base_is_deepseek {
            Some(ReasoningStyle::DeepSeek)
        } else if self.supports_plain_reasoning_effort() {
            Some(ReasoningStyle::OpenAI)
        } else {
            None
        }
    }

    fn supports_plain_reasoning_effort(&self) -> bool {
        // Morse speaks the plain OpenAI reasoning_effort field, not DeepSeek's
        // thinking toggle or OpenRouter's reasoning object. Keep an explicit
        // compat override authoritative for models and custom deployments.
        self.compat
            .as_ref()
            .and_then(|compat| compat.supports_reasoning_effort)
            .unwrap_or_else(|| canonical_provider_id(&self.provider) == Some("morse"))
    }

    fn is_sap_ai_core(&self) -> bool {
        canonical_provider_id(&self.provider).is_some_and(|canonical| canonical == "sap-ai-core")
    }

    fn require_audio_pricing(&self) -> Result<()> {
        if self
            .compat
            .as_ref()
            .and_then(|compat| compat.supports_usage_in_streaming)
            == Some(false)
        {
            return Err(Error::validation(
                "Native OpenAI audio requires streamed usage accounting",
            ));
        }
        let rate = self
            .model_cost
            .as_ref()
            .and_then(|cost| cost.audio.as_ref())
            .and_then(|audio| audio.input);
        if !rate.is_some_and(|rate| rate.is_finite() && rate >= 0.0) {
            return Err(Error::validation(
                "Native OpenAI audio requires a finite nonnegative cost.audio.input rate in models.json; zero is an explicit free rate",
            ));
        }
        Ok(())
    }

    fn validate_audio_context(&self, context: &Context<'_>) -> Result<()> {
        if !self.audio_input {
            return Ok(());
        }
        let mut budget = AudioInputBudget::default();
        for message in context.messages.iter() {
            let blocks = match message {
                Message::User(user) => match &user.content {
                    UserContent::Blocks(blocks) => blocks.as_slice(),
                    UserContent::Text(_) => continue,
                },
                Message::ToolResult(result) => result.content.as_slice(),
                Message::Assistant(_) | Message::Custom(_) => continue,
            };
            for block in blocks {
                if let ContentBlock::Media(media) = block
                    && native_audio_format(media).is_some()
                {
                    budget.admit(&media.data)?;
                }
            }
        }
        if budget.blocks > 0 {
            self.require_audio_pricing()?;
        }
        Ok(())
    }

    /// Inspect the actual selected body after extension rewriting, so a hook
    /// cannot inject an unbounded payload or switch the priced audio model.
    fn validate_audio_request(&self, body: &serde_json::Value) -> Result<bool> {
        let mut budget = AudioInputBudget::default();
        if let Some(messages) = body.get("messages").and_then(serde_json::Value::as_array) {
            for message in messages {
                let Some(parts) = message.get("content").and_then(serde_json::Value::as_array)
                else {
                    continue;
                };
                for part in parts {
                    if part.get("type").and_then(serde_json::Value::as_str) != Some("input_audio") {
                        continue;
                    }
                    if !self.audio_input {
                        return Err(Error::validation(
                            "The selected model does not declare audio input",
                        ));
                    }
                    if message.get("role").and_then(serde_json::Value::as_str) != Some("user") {
                        return Err(Error::validation(
                            "OpenAI input_audio is only valid in user content",
                        ));
                    }
                    let audio = part.get("input_audio").ok_or_else(|| {
                        Error::validation("OpenAI input_audio is missing its data and format")
                    })?;
                    if !matches!(
                        audio.get("format").and_then(serde_json::Value::as_str),
                        Some("wav" | "mp3")
                    ) {
                        return Err(Error::validation(
                            "OpenAI input_audio requires wav or mp3 format",
                        ));
                    }
                    let data = audio
                        .get("data")
                        .and_then(serde_json::Value::as_str)
                        .ok_or_else(|| {
                            Error::validation("OpenAI input_audio requires base64 data")
                        })?;
                    budget.admit(data)?;
                }
            }
        }
        if budget.blocks > 0 {
            self.require_audio_pricing()?;
            if body.get("stream").and_then(serde_json::Value::as_bool) == Some(true)
                && body
                    .pointer("/stream_options/include_usage")
                    .and_then(serde_json::Value::as_bool)
                    != Some(true)
            {
                return Err(Error::validation(
                    "Native OpenAI audio requires stream_options.include_usage",
                ));
            }
            if body.get("model").and_then(serde_json::Value::as_str) != Some(self.model.as_str()) {
                return Err(Error::validation(
                    "An audio request hook cannot replace the selected priced model",
                ));
            }
        }
        if self.audio_input
            && body.get("modalities").is_some_and(|modalities| {
                modalities
                    .as_array()
                    .is_none_or(|values| values.len() != 1 || values[0].as_str() != Some("text"))
            })
        {
            return Err(Error::validation(
                "Native OpenAI audio input requires text-only output modalities",
            ));
        }
        Ok(budget.blocks > 0)
    }

    /// Build the request body for the OpenAI API.
    pub fn build_request<'a>(
        &'a self,
        context: &'a Context<'_>,
        options: &StreamOptions,
    ) -> OpenAIRequest<'a> {
        let system_role = self
            .compat
            .as_ref()
            .and_then(|c| c.system_role_name.as_deref())
            .unwrap_or("system");

        let tools_supported = self
            .compat
            .as_ref()
            .and_then(|c| c.supports_tools)
            .unwrap_or(true);

        let tools: Option<Vec<OpenAITool<'a>>> = if context.tools.is_empty() || !tools_supported {
            None
        } else {
            Some(context.tools.iter().map(convert_tool_to_openai).collect())
        };
        // Morse carries reasoning_content through tool-result continuations,
        // even when the next request disables thinking or offers no more tools.
        // DeepSeek requires the field on requests that admit tools. The replay
        // helper accepts only unsigned history from this provider, API and model.
        let replay_reasoning = canonical_provider_id(&self.provider) == Some("morse")
            || (tools.is_some() && self.reasoning_style() == Some(ReasoningStyle::DeepSeek));
        let messages = self.build_messages_with_role(context, system_role, replay_reasoning);

        // Determine which max-tokens field to populate based on compat config.
        let use_alt_field = self
            .compat
            .as_ref()
            .and_then(|c| c.max_tokens_field.as_deref())
            .is_some_and(|f| f == "max_completion_tokens");

        let token_limit = options.max_tokens.or(Some(DEFAULT_MAX_TOKENS));
        let (max_tokens, max_completion_tokens) = if use_alt_field {
            (None, token_limit)
        } else {
            (token_limit, None)
        };

        let include_usage = self
            .compat
            .as_ref()
            .and_then(|c| c.supports_usage_in_streaming)
            .unwrap_or(true);

        let stream = self.streams_responses();
        let stream_options = stream.then_some(OpenAIStreamOptions { include_usage });
        // OpenRouter usage accounting (gh #221): `usage.include` makes the
        // final usage chunk carry the billed `cost`, which is the only cost
        // source for models the local catalog has no pricing for.
        let usage = self
            .is_openrouter()
            .then_some(OpenAIUsageAccounting { include: true });

        // Forward the reasoning level for providers with a request-side reasoning
        // dialect: DeepSeek's vendor fields, OpenRouter's normalized
        // `reasoning` object, or an explicitly enabled plain OpenAI effort.
        // Undeclared transports keep their existing body. DeepSeek collapses `low`/`medium`
        // into `high` itself, so we only emit the values it documents and let
        // `off` request the explicit non-thinking path. Both `xhigh` and `max`
        // map to DeepSeek's top `"max"` tier (xhigh kept its historical mapping
        // when the first-class `max` level was added; gh #139). A catalog
        // `thinkingLevelMap` overrides the emitted `reasoning_effort` value for
        // enabled levels (gh #117/#165), matching the anthropic-messages and
        // openai-responses transports. Morse needs an explicit "none" for Off:
        // omitting the field selects the model's default, which can be thinking.
        let level = options.thinking_level.unwrap_or_default();
        let mapped_effort = self
            .compat
            .as_ref()
            .and_then(|compat| compat.thinking_level_map.as_ref())
            .and_then(|map| map.get(level.to_string().as_str()));
        let style = if mapped_effort.is_some_and(Option::is_none) {
            None
        } else {
            self.reasoning_style()
        };
        let (thinking, reasoning_effort, reasoning) = match style {
            Some(ReasoningStyle::DeepSeek) => {
                if level == ThinkingLevel::Off {
                    (Some(OpenAIThinking { kind: "disabled" }), None, None)
                } else {
                    let mapped = mapped_effort.and_then(Option::as_deref);
                    let effort = mapped.or(match level {
                        ThinkingLevel::High => Some("high"),
                        ThinkingLevel::XHigh | ThinkingLevel::Max => Some("max"),
                        ThinkingLevel::Off
                        | ThinkingLevel::Minimal
                        | ThinkingLevel::Low
                        | ThinkingLevel::Medium => None,
                    });
                    (Some(OpenAIThinking { kind: "enabled" }), effort, None)
                }
            }
            Some(ReasoningStyle::OpenRouter) => (None, None, self.openrouter_reasoning(level)),
            Some(ReasoningStyle::OpenAI) => {
                let effort = mapped_effort.and_then(Option::as_deref).or(match level {
                    ThinkingLevel::Off => {
                        (canonical_provider_id(&self.provider) == Some("morse")).then_some("none")
                    }
                    ThinkingLevel::Minimal => Some("minimal"),
                    ThinkingLevel::Low => Some("low"),
                    ThinkingLevel::Medium => Some("medium"),
                    ThinkingLevel::High => Some("high"),
                    ThinkingLevel::XHigh => Some("xhigh"),
                    ThinkingLevel::Max => Some("max"),
                });
                (None, effort, None)
            }
            None => (None, None, None),
        };

        OpenAIRequest {
            model: &self.model,
            messages,
            max_tokens,
            max_completion_tokens,
            temperature: options.temperature,
            tools,
            stream,
            stream_options,
            usage,
            thinking,
            reasoning_effort,
            reasoning,
            modalities: self.audio_input.then_some(["text"]),
            prompt_cache_key: options.prompt_cache_key.clone(),
            service_tier: crate::provider::openai_service_tier(
                &self.provider,
                "openai-completions",
                options.service_tier.as_deref(),
                self.compat
                    .as_ref()
                    .and_then(|compat| compat.service_tiers.as_deref()),
            ),
        }
    }

    /// OpenRouter's normalized `reasoning` request object for a thinking
    /// level (gh #220; https://openrouter.ai/docs/use-cases/reasoning-tokens).
    ///
    /// pi's level names are OpenRouter's `effort` vocabulary
    /// (`minimal`/`low`/`medium`/`high`/`xhigh`/`max`), so the level is sent
    /// as-is and the gateway translates it for models that take a token
    /// budget instead. A catalog `thinkingLevelMap` entry overrides the value
    /// per level: a positive integer becomes `reasoning.max_tokens` (the two
    /// are mutually exclusive on the wire), anything else is sent as
    /// `reasoning.effort` (e.g. `{"off": "none"}` to force thinking off on a
    /// model that reasons by default). Unmapped `off` sends no `reasoning`
    /// key, leaving the model's default.
    fn openrouter_reasoning(&self, level: ThinkingLevel) -> Option<OpenRouterReasoning<'_>> {
        let mapped = self
            .compat
            .as_ref()
            .and_then(|c| c.thinking_level_map.as_ref())
            .and_then(|map| map.get(level.to_string().as_str()))
            .and_then(Option::as_deref)
            .map(str::trim)
            .filter(|value| !value.is_empty());
        match mapped {
            Some(value) => match value.parse::<u32>() {
                Ok(max_tokens) if max_tokens > 0 => Some(OpenRouterReasoning {
                    effort: None,
                    max_tokens: Some(max_tokens),
                }),
                _ => Some(OpenRouterReasoning {
                    effort: Some(Cow::Borrowed(value)),
                    max_tokens: None,
                }),
            },
            None if level == ThinkingLevel::Off => None,
            None => Some(OpenRouterReasoning {
                effort: Some(Cow::Owned(level.to_string())),
                max_tokens: None,
            }),
        }
    }

    /// True for the OpenRouter gateway, by provider id (canonical or alias)
    /// or by base URL for custom providers pointed at `openrouter.ai`.
    fn is_openrouter(&self) -> bool {
        self.provider.eq_ignore_ascii_case("openrouter")
            || canonical_provider_id(&self.provider)
                .is_some_and(|canonical| canonical == "openrouter")
            || url::Url::parse(&self.base_url)
                .is_ok_and(|url| url.host_str() == Some("openrouter.ai"))
    }

    fn build_request_json(
        &self,
        context: &Context<'_>,
        options: &StreamOptions,
    ) -> Result<serde_json::Value> {
        let request = self.build_request(context, options);
        let mut value = serde_json::to_value(request)
            .map_err(|e| Error::api(format!("Failed to serialize OpenAI request: {e}")))?;
        self.apply_openrouter_routing_overrides(&mut value)?;
        self.validate_response_mode(&value)?;
        Ok(value)
    }

    fn streams_responses(&self) -> bool {
        self.compat
            .as_ref()
            .and_then(|compat| compat.supports_streaming)
            .unwrap_or(true)
    }

    fn validate_response_mode(&self, body: &serde_json::Value) -> Result<()> {
        if body.get("stream").and_then(serde_json::Value::as_bool) != Some(self.streams_responses())
        {
            return Err(Error::validation(
                "OpenAI request must preserve the configured streaming mode",
            ));
        }
        if !self.streams_responses() && body.get("stream_options").is_some() {
            return Err(Error::validation(
                "OpenAI non-streaming requests must omit stream_options",
            ));
        }
        Ok(())
    }

    fn apply_openrouter_routing_overrides(&self, request: &mut serde_json::Value) -> Result<()> {
        if !self.provider.eq_ignore_ascii_case("openrouter") {
            return Ok(());
        }

        let Some(routing) = self
            .compat
            .as_ref()
            .and_then(|compat| compat.open_router_routing.as_ref())
        else {
            return Ok(());
        };

        let Some(request_obj) = request.as_object_mut() else {
            return Err(Error::api(
                "OpenAI request body must serialize to a JSON object",
            ));
        };
        let Some(routing_obj) = routing.as_object() else {
            return Err(Error::config(
                "openRouterRouting must be a JSON object when configured",
            ));
        };

        for (key, value) in routing_obj {
            request_obj.insert(key.clone(), value.clone());
        }
        Ok(())
    }

    /// Build the messages array with system prompt prepended using the given role name.
    fn build_messages_with_role<'a>(
        &self,
        context: &'a Context<'_>,
        system_role: &'a str,
        replay_reasoning: bool,
    ) -> Vec<OpenAIMessage<'a>> {
        let mut messages = Vec::with_capacity(context.messages.len() + 1);

        // Add system prompt as first message
        if let Some(system) = &context.system_prompt {
            messages.push(OpenAIMessage {
                role: to_cow_role(system_role),
                content: Some(OpenAIContent::Text(Cow::Borrowed(system))),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
                reasoning_details: None,
            });
        }

        // Every tool call in an assistant turn must be answered before a new
        // user message. Collect images across the consecutive tool-result run
        // and attach them only after all of its tool replies (GH #248).
        let mut tool_images = Vec::new();
        let openrouter_origin = if self.is_openrouter() {
            openrouter::origin(&self.base_url)
        } else {
            None
        };
        for message in context.messages.iter() {
            if !matches!(message, Message::ToolResult(_)) {
                append_tool_result_attachments(&mut messages, &mut tool_images);
            }
            let mut converted =
                convert_message_to_openai(message, &mut tool_images, self.audio_input);
            if replay_reasoning && let Message::Assistant(assistant) = message {
                converted.reasoning_content = Some(replay_reasoning_content(
                    assistant,
                    &self.provider,
                    &self.model,
                ));
            }
            if let (Some(origin), Message::Assistant(assistant)) =
                (openrouter_origin.as_deref(), message)
            {
                converted.reasoning_details =
                    openrouter::replay(assistant, &self.provider, &self.model, origin);
            }
            messages.push(converted);
        }
        append_tool_result_attachments(&mut messages, &mut tool_images);

        messages
    }
}

#[async_trait]
impl Provider for OpenAIProvider {
    fn name(&self) -> &str {
        &self.provider
    }

    fn api(&self) -> &'static str {
        "openai-completions"
    }

    fn model_id(&self) -> &str {
        &self.model
    }

    fn model_cost(&self) -> Option<crate::provider::ModelCost> {
        self.model_cost
            .as_ref()
            .filter(|cost| cost.is_priced())
            .cloned()
    }

    #[allow(clippy::too_many_lines)]
    async fn stream(
        &self,
        context: &Context<'_>,
        options: &StreamOptions,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamEvent>> + Send>>> {
        self.validate_audio_context(context)?;
        let authorization_override = authorization_override(options, self.compat.as_ref());

        let auth_value = if authorization_override.is_some() || !self.auth_header {
            None
        } else {
            // SAP supports either a direct bearer or a service-key JSON candidate. Classify every
            // candidate before constructing the Authorization header so legacy ApiKey entries can
            // never leak a service key verbatim. The explicit lane remains highest precedence and
            // bypasses auth-file loading when it contains a direct bearer.
            let resolved = if self.is_sap_ai_core() {
                if let Some(candidate) = options
                    .api_key
                    .as_deref()
                    .map(str::trim)
                    .filter(|key| !key.is_empty())
                {
                    resolve_sap_auth_candidate_with_client(&self.client, candidate).await?
                } else {
                    match AuthStorage::load_with_lock_timeout_classified(
                        self.auth_path(),
                        AUTH_RESOLUTION_LOCK_TIMEOUT,
                    ) {
                        Ok(auth) => {
                            resolve_sap_auth_token_with_client(&self.client, &auth, None).await?
                        }
                        Err(failure @ AuthStorageLoadFailure::LockTimeout(_)) => {
                            return Err(failure.into_error());
                        }
                        Err(AuthStorageLoadFailure::Other(load_error)) => {
                            let ambient =
                                resolve_ambient_sap_auth_token_with_client(&self.client).await?;
                            if ambient.is_some() {
                                tracing::warn!(
                                    error = %load_error,
                                    "stored SAP credentials are unavailable; using complete ambient credentials"
                                );
                                ambient
                            } else {
                                return Err(Error::auth(format!(
                                    "Failed to load SAP AI Core credentials: {load_error}"
                                )));
                            }
                        }
                    }
                }
            } else if let Some(key) = options
                .api_key
                .as_deref()
                .map(str::trim)
                .filter(|key| !key.is_empty())
            {
                Some(key.to_string())
            } else {
                std::env::var("OPENAI_API_KEY")
                    .ok()
                    .map(|key| key.trim().to_string())
                    .filter(|key| !key.is_empty())
            };
            match resolved {
                Some(key) => Some(key),
                // Local / self-hosted providers (ollama, llamacpp, mistralrs, …)
                // expose an OpenAI-compatible server on localhost and require NO
                // API key. For these we proceed without an Authorization header
                // instead of failing, matching how ollama already works. (#104)
                None if crate::provider_metadata::provider_is_keyless_local(self.name()) => None,
                None if self.is_sap_ai_core() => {
                    return Err(Error::auth(
                        "SAP AI Core requires AICORE_SERVICE_KEY, the SAP_AI_CORE_* split credential variables, a stored service key, or an explicit bearer token.",
                    ));
                }
                None => {
                    return Err(Error::provider(
                        self.name(),
                        "Missing API key for provider. Configure credentials with /login <provider> or set the provider's API key env var.",
                    ));
                }
            }
        };

        let request_body = self.build_request_json(context, options)?;

        // Note: Content-Type is set by .json() below; setting it here too
        // produces a duplicate header that OpenAI's server rejects.
        let streaming = self.streams_responses();
        let mut request = self.client.post(&self.base_url).header(
            "Accept",
            if streaming {
                "text/event-stream"
            } else {
                "application/json"
            },
        );

        if let Some(auth_value) = auth_value.as_deref() {
            request = request.header("Authorization", format!("Bearer {auth_value}"));
        }

        if self.provider.eq_ignore_ascii_case("openrouter") {
            let compat_headers = self
                .compat
                .as_ref()
                .and_then(|compat| compat.custom_headers.as_ref());
            let has_referer = map_has_any_header(&options.headers, &["http-referer", "referer"])
                || compat_headers.is_some_and(|headers| {
                    map_has_any_header(headers, &["http-referer", "referer"])
                });
            if !has_referer {
                request = request.header("HTTP-Referer", openrouter_default_http_referer());
            }

            let has_title = map_has_any_header(&options.headers, &["x-title"])
                || compat_headers.is_some_and(|headers| map_has_any_header(headers, &["x-title"]));
            if !has_title {
                request = request.header("X-Title", openrouter_default_x_title());
            }
        }

        // Apply provider-specific custom headers from compat config.
        if let Some(compat) = &self.compat
            && let Some(custom_headers) = &compat.custom_headers
        {
            request = super::apply_headers_ignoring_blank_auth_overrides(
                request,
                custom_headers,
                &["authorization"],
            );
        }

        // Per-request headers from StreamOptions (highest priority).
        request = super::apply_headers_ignoring_blank_auth_overrides(
            request,
            &options.headers,
            &["authorization"],
        );

        let rewritten_body = super::offer_before_provider_request(
            options,
            self.name(),
            self.api(),
            self.model_id(),
            &self.base_url,
            &request_body,
            |value| {
                let value = super::validate_streamed_json_rewrite(
                    value,
                    &["model"],
                    &["messages"],
                    &[("stream", serde_json::Value::Bool(streaming))],
                )?;
                self.validate_response_mode(&value)
                    .map_err(|error| error.to_string())?;
                self.validate_audio_request(&value)
                    .map_err(|error| error.to_string())?;
                Ok(value)
            },
        )
        .await;
        let actual_body = rewritten_body.as_ref().unwrap_or(&request_body);
        let native_audio = self.validate_audio_request(actual_body)?;
        let request = match &rewritten_body {
            Some(body) => request.json(body)?,
            None => request.json(&request_body)?,
        };

        let response = Box::pin(request.send()).await?;
        let status = response.status();
        if !(200..300).contains(&status) {
            let body = response
                .text_limited(MAX_API_ERROR_BODY_BYTES)
                .await
                .unwrap_or_else(|e| format!("<failed to read body: {e}>"));
            let mut secrets = Vec::new();
            for value in [auth_value.as_deref(), authorization_override.as_deref()]
                .into_iter()
                .flatten()
            {
                push_api_error_secret(&mut secrets, value, true);
            }
            if let Some(headers) = self
                .compat
                .as_ref()
                .and_then(|compat| compat.custom_headers.as_ref())
            {
                for (name, value) in headers {
                    push_api_error_secret(
                        &mut secrets,
                        value,
                        name.eq_ignore_ascii_case("authorization"),
                    );
                }
            }
            for (name, value) in &options.headers {
                push_api_error_secret(
                    &mut secrets,
                    value,
                    name.eq_ignore_ascii_case("authorization"),
                );
            }
            if let Ok(url) = url::Url::parse(&self.base_url) {
                secrets.extend(
                    url.query_pairs()
                        .map(|(_, value)| value.into_owned())
                        .filter(|value| !value.is_empty()),
                );
                push_api_error_secret(&mut secrets, url.username(), false);
                if let Some(password) = url.password() {
                    push_api_error_secret(&mut secrets, password, false);
                }
            }
            let secret_refs = secrets.iter().map(String::as_str).collect::<Vec<_>>();
            let body = redacted_api_error_body(&body, &secret_refs);
            return Err(Error::provider(
                &self.provider,
                format!("OpenAI API error (HTTP {status}): {body}"),
            ));
        }

        let content_type = response
            .headers()
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("content-type"))
            .map(|(_, value)| value.to_ascii_lowercase());
        let expected_type = if streaming {
            "text/event-stream"
        } else {
            "application/json"
        };
        let valid_type = content_type.as_deref().is_some_and(|value| {
            let media_type = value.split(';').next().unwrap_or_default().trim();
            media_type == expected_type
                || (!streaming
                    && media_type.starts_with("application/")
                    && media_type.ends_with("+json"))
        });
        if !valid_type {
            let message = content_type.map_or_else(
                || {
                    format!(
                        "OpenAI API protocol error (HTTP {status}): missing Content-Type (expected {expected_type})"
                    )
                },
                |value| {
                    format!(
                        "OpenAI API protocol error (HTTP {status}): unexpected Content-Type {value} (expected {expected_type})"
                    )
                },
            );
            return Err(Error::api(message));
        }

        if !streaming {
            return Ok(completion::wire_response(
                response,
                self.model.clone(),
                self.api().to_string(),
                self.name().to_string(),
                options.usage_observer.clone(),
                completion::Dialect::OpenAI {
                    audio_input: native_audio,
                    openrouter_origin: self
                        .is_openrouter()
                        .then(|| openrouter::origin(&self.base_url))
                        .flatten(),
                },
            ));
        }

        Ok(wire_stream(
            response.bytes_stream(),
            self.model.clone(),
            self.api().to_string(),
            self.name().to_string(),
            native_audio,
            options.usage_observer.clone(),
            self.is_openrouter()
                .then(|| openrouter::origin(&self.base_url))
                .flatten(),
        ))
    }
}

/// Silent metadata and heartbeat frames must not monopolize one executor poll.
/// Wake the existing consumer without creating a timer or detached task.
async fn yield_stream_turn() {
    let mut yielded = false;
    std::future::poll_fn(|task| {
        if yielded {
            std::task::Poll::Ready(())
        } else {
            yielded = true;
            task.waker().wake_by_ref();
            std::task::Poll::Pending
        }
    })
    .await;
}

fn wire_stream<S>(
    source: S,
    model: String,
    api: String,
    provider: String,
    audio_input_in_request: bool,
    usage_observer: Option<crate::provider::UsageObserver>,
    openrouter_origin: Option<String>,
) -> EventStream
where
    S: Stream<Item = std::io::Result<Vec<u8>>> + Unpin + Send + 'static,
{
    let mut state = StreamState::new(SseStream::new(source), model, api, provider);
    state.audio_input_in_request = audio_input_in_request;
    state.usage_observer = usage_observer;
    state.openrouter_reasoning = openrouter_origin.map(openrouter::ReasoningDetails::new);
    let output = stream::unfold(Some(state), |active| async move {
        let mut state = active?;
        loop {
            // Retain this budget across public events: a consumer collecting
            // ready text or tool deltas must yield just like silent metadata.
            if state.ready_work_since_yield == MAX_READY_EVENTS_PER_YIELD {
                yield_stream_turn().await;
                state.ready_work_since_yield = 0;
            }
            if let Some(event) = state.pending_events.pop_front() {
                state.ready_work_since_yield += 1;
                let terminal =
                    matches!(&event, StreamEvent::Done { .. } | StreamEvent::Error { .. });
                // Drop the socket, captured owner and buffered tail before
                // exposing the terminal event. The caller may retain this
                // stream without polling it again.
                let active = (!terminal).then_some(state);
                return Some((Ok(event), active));
            }
            // A terminal frame can enqueue block-end events before Done.
            // Drain that queue even after the transport is finished.
            if state.done {
                return None;
            }
            state.ready_work_since_yield += 1;

            match state.event_source.next().await {
                Some(Ok(msg)) => {
                    state.transient_error_count = 0;
                    // Final usage may follow finish_reason. [DONE] seals a
                    // successful response; Morse's explicit error event can
                    // terminate a failed response without that sentinel.
                    if msg.data.trim() == "[DONE]" {
                        state.finish_response();
                        continue;
                    }
                    if let Err(error) = state.process_event(&msg.data) {
                        return Some((Err(error), None));
                    }
                }
                Some(Err(error)) => {
                    // Retain the existing bounded transient-error policy.
                    const MAX_CONSECUTIVE_TRANSIENT_ERRORS: usize = 5;
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::WriteZero
                            | std::io::ErrorKind::WouldBlock
                            | std::io::ErrorKind::TimedOut
                    ) {
                        state.transient_error_count += 1;
                        if state.transient_error_count <= MAX_CONSECUTIVE_TRANSIENT_ERRORS {
                            tracing::warn!(
                                kind = ?error.kind(),
                                count = state.transient_error_count,
                                "Transient error in SSE stream, continuing"
                            );
                            continue;
                        }
                        tracing::warn!(
                            kind = ?error.kind(),
                            "Error persisted after {MAX_CONSECUTIVE_TRANSIENT_ERRORS} \
                             consecutive attempts, treating as fatal"
                        );
                    }
                    return Some((Err(Error::sse(&error)), None));
                }
                // A clean EOF is not a completion without [DONE]. The agent
                // retains the partial content delivered before this error.
                None => {
                    return Some((
                        Err(Error::api(
                            "OpenAI stream ended before [DONE] sentinel (unexpected EOF)",
                        )),
                        None,
                    ));
                }
            }
        }
    });
    Box::pin(output.fuse())
}

// ============================================================================
// Stream State
// ============================================================================

struct StreamState<S>
where
    S: Stream<Item = std::result::Result<Vec<u8>, std::io::Error>> + Unpin,
{
    event_source: SseStream<S>,
    partial: AssistantMessage,
    tool_calls: Vec<ToolCallState>,
    deepseek_recovery: Option<deepseek::Recovery>,
    openrouter_reasoning: Option<openrouter::ReasoningDetails>,
    openrouter_reasoning_index: Option<usize>,
    openrouter_text_started: bool,
    pending_events: VecDeque<StreamEvent>,
    started: bool,
    done: bool,
    /// Block-end events and strict tool arguments have been finalized once.
    finalized: bool,
    /// A text-only reply's finish_reason=stop arrived; sealing waits for
    /// [DONE] because some gateways send the stop before the text (#305).
    stop_deferred: bool,
    /// Text or reasoning arrived after that stop. It is kept as text and can
    /// never become a recovered tool call.
    text_after_stop: bool,
    /// Consecutive WriteZero errors seen without a successful event in between.
    transient_error_count: usize,
    /// Shared by wire reads and queued event delivery across next() calls.
    ready_work_since_yield: usize,
    audio_input_in_request: bool,
    usage_received: bool,
    complete_billing_received: bool,
    usage_observer: Option<crate::provider::UsageObserver>,
}

impl<S> Drop for StreamState<S>
where
    S: Stream<Item = std::result::Result<Vec<u8>, std::io::Error>> + Unpin,
{
    fn drop(&mut self) {
        // This state exists only after a successful HTTP response opened an
        // audio source. Setup refusals (including HTTP 429) keep their normal
        // recovery behavior. An interrupted accepted request can be billable
        // without delivering the final usage frame; preserve known spend and
        // block further capped work rather than treating that omission as free.
        if self.audio_input_in_request
            && !self.complete_billing_received
            && let Some(observer) = &self.usage_observer
        {
            let usage = Usage {
                billing: Some(BillingUsage::Unavailable {
                    reason: "The native audio response closed without complete billing evidence"
                        .to_string(),
                }),
                ..Default::default()
            };
            let _ = observer.observe(&usage);
        }
    }
}

struct ToolCallState {
    index: usize,
    content_index: usize,
    id: String,
    name: String,
    arguments: String,
}

/// Best-effort completion of a partial JSON document into the most-complete
/// valid `Value` it can represent (#124).
///
/// Streaming tool-call `arguments` arrive as a growing prefix of a JSON object
/// (e.g. `{"path": "src/li`). Snapshot-based clients render the partial
/// message's `arguments`, so leaving it `Null` until the terminal event makes a
/// large tool call pop in all at once instead of streaming like text. This
/// closes an open string and any open objects/arrays, dropping a dangling
/// trailing comma or `"key":` (a key with no value yet) so the prefix parses.
///
/// Safety: it only ever CLOSES structure that is already open — it never
/// fabricates content — and returns `None` when the prefix still can't be
/// parsed, so the caller keeps the last good value. The result is therefore
/// always either a valid `Value` that is a faithful completion of the prefix,
/// or `None`; it can never surface wrong data.
///
/// Shared with the agent loop (#126): the agent rebuilds the partial message
/// that RPC/ACP clients actually receive from `StreamEvent`s, so the same
/// completion must be applied there (for every provider), not only inside this
/// provider's internal partial.
pub(crate) fn complete_partial_json(input: &str) -> Option<serde_json::Value> {
    let s = input.trim();
    if s.is_empty() {
        return None;
    }
    // Fast path: the accumulated prefix is already valid JSON.
    match parse_unique_json_value(s) {
        Ok(value) => return Some(value),
        Err(err) if err.is_data() => return None,
        Err(_) => {}
    }

    // Structural scan to learn what is still open.
    let mut closers: Vec<char> = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    for byte in s.bytes() {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' => closers.push('}'),
            b'[' => closers.push(']'),
            b'}' | b']' => {
                closers.pop();
            }
            _ => {}
        }
    }

    let mut out = String::from(s);
    if in_string {
        if escaped {
            // Dangling escape backslash (`..."ab\`) — drop it before closing.
            out.pop();
        }
        out.push('"');
    }

    // Close each open container, trimming a dangling tail before its closer so
    // the result parses.
    while let Some(closer) = closers.pop() {
        trim_dangling_json_tail(&mut out, closer == '}');
        out.push(closer);
    }

    parse_unique_json_value(&out).ok()
}

/// Before appending a container's closer, drop a trailing comma, and (for an
/// object) a dangling `"key":` or bare `"key"` (a key with no value yet), so the
/// closed container is valid JSON. A complete `"key": "value"` member is left
/// intact — a trailing string preceded by `:` is a value, not a dangling key.
fn trim_dangling_json_tail(out: &mut String, is_object: bool) {
    loop {
        let before = out.len();
        while out.ends_with(char::is_whitespace) {
            out.pop();
        }
        if out.ends_with(',') {
            out.pop();
            continue;
        }
        if is_object {
            // `"key":` with no value yet → drop the colon and the key string.
            if out.ends_with(':') {
                out.pop();
                while out.ends_with(char::is_whitespace) {
                    out.pop();
                }
                remove_trailing_json_string(out);
                continue;
            }
            // A trailing string: a value (preceded by `:`) means the member is
            // complete — stop and close. Otherwise (preceded by `,`/`{`) it's a
            // dangling key with no colon yet → drop it.
            if let Some(start) = trailing_json_string_start(out) {
                let preceded_by_colon = out[..start].trim_end().ends_with(':');
                if preceded_by_colon {
                    break;
                }
                out.truncate(start);
                continue;
            }
        }
        if out.len() == before {
            break;
        }
    }
}

/// Byte index of the opening quote of the JSON string literal that `out` ends
/// with (honoring backslash escapes), or `None` if `out` does not end with a
/// closing quote.
fn trailing_json_string_start(out: &str) -> Option<usize> {
    let bytes = out.as_bytes();
    if bytes.last() != Some(&b'"') {
        return None;
    }
    let mut i = bytes.len() - 1; // the closing quote
    while i > 0 {
        i -= 1;
        if bytes[i] == b'"' {
            // Count preceding backslashes to tell an escaped quote from the open.
            let mut backslashes = 0usize;
            let mut j = i;
            while j > 0 && bytes[j - 1] == b'\\' {
                backslashes += 1;
                j -= 1;
            }
            if backslashes.is_multiple_of(2) {
                return Some(i);
            }
        }
    }
    None
}

/// Remove a complete trailing JSON string literal (`"..."`, honoring escapes)
/// from `out`. No-op if `out` does not end with a closing quote.
fn remove_trailing_json_string(out: &mut String) {
    if let Some(start) = trailing_json_string_start(out) {
        out.truncate(start);
    }
}

impl<S> StreamState<S>
where
    S: Stream<Item = std::result::Result<Vec<u8>, std::io::Error>> + Unpin,
{
    fn new(event_source: SseStream<S>, model: String, api: String, provider: String) -> Self {
        let deepseek_recovery =
            deepseek::is_target(&provider, &model).then(deepseek::Recovery::default);
        Self {
            event_source,
            partial: AssistantMessage {
                content: Vec::new(),
                api,
                provider,
                model,
                usage: Usage::default(),
                stop_reason: StopReason::Stop,
                stop_details: None,
                error_message: None,
                timestamp: chrono::Utc::now().timestamp_millis(),
            },
            tool_calls: Vec::new(),
            deepseek_recovery,
            openrouter_reasoning: None,
            openrouter_reasoning_index: None,
            openrouter_text_started: false,
            pending_events: VecDeque::new(),
            started: false,
            done: false,
            finalized: false,
            stop_deferred: false,
            text_after_stop: false,
            transient_error_count: 0,
            ready_work_since_yield: 0,
            audio_input_in_request: false,
            usage_received: false,
            complete_billing_received: false,
            usage_observer: None,
        }
    }

    fn ensure_started(&mut self) {
        if !self.started {
            self.started = true;
            self.pending_events.push_back(StreamEvent::Start {
                partial: self.partial.clone(),
            });
        }
    }

    fn process_event(&mut self, data: &str) -> Result<()> {
        let chunk: OpenAIStreamChunk = serde_json::from_str(data).map_err(|error| {
            // A malformed frame may contain opaque reasoning or credentials.
            // Serde's error text can echo field values; expose only its location.
            Error::api(format!(
                "Invalid OpenAI stream JSON at line {}, column {}",
                error.line(),
                error.column()
            ))
        })?;
        self.process_chunk(chunk, false)
    }

    fn process_chunk(&mut self, chunk: OpenAIStreamChunk, response_complete: bool) -> Result<()> {
        let selected = select_primary_choice(chunk.choices, |choice| choice.index);
        // A deferred stop (#305) has seen its finish reason as surely as a
        // sealed one, so usage after it is the final report either way.
        let authoritative_usage = response_complete
            || self.finalized
            || self.stop_deferred
            || matches!(&selected, Ok(Some(choice)) if choice.finish_reason.is_some());

        // Handle usage in final chunk
        if let Some(usage) = chunk.usage {
            self.usage_received = true;
            let cached = usage
                .prompt_tokens_details
                .as_ref()
                .and_then(|details| details.cached_tokens)
                .unwrap_or(0);
            self.partial.usage.cache_read = cached;
            // Anthropic convention (used across all transports): `usage.input`
            // EXCLUDES cache reads so that `input + cache_read` reconstructs the
            // full prompt. OpenAI-style APIs report `prompt_tokens` INCLUDING
            // cached tokens, so subtract the cached count (saturating to avoid
            // underflow if a provider ever reports cached > prompt). DeepSeek
            // exposes the miss count directly via `prompt_cache_miss_tokens`;
            // prefer it when present as a more robust source.
            self.partial.usage.input = usage
                .prompt_cache_miss_tokens
                .unwrap_or_else(|| usage.prompt_tokens.saturating_sub(cached));
            self.partial.usage.output = usage.completion_tokens.unwrap_or(0);
            self.partial.usage.total_tokens = usage.total_tokens;
            self.partial.usage.billing = usage.billing(self.audio_input_in_request);
            // A wire snapshot must not reuse an earlier local estimate or
            // bill. Explicit USD/tick totals, including zero, are authoritative;
            // catalog pricing can fill the component breakdown afterward.
            self.partial.usage.cost = crate::model::Cost {
                total: match &self.partial.usage.billing {
                    Some(
                        BillingUsage::ReportedTotal { total }
                        | BillingUsage::Tokens {
                            reported_total: Some(total),
                            ..
                        },
                    ) => *total,
                    _ => 0.0,
                },
                ..Default::default()
            };
            if let Some(observer) = &self.usage_observer {
                if authoritative_usage && self.partial.usage.has_explicit_billing() {
                    observer.observe_authoritative(&mut self.partial.usage)?;
                } else {
                    observer.observe(&self.partial.usage)?;
                }
            }
            if authoritative_usage && self.partial.usage.has_explicit_billing() {
                self.complete_billing_received = true;
            }
        }

        if let Some(error) = chunk.error {
            self.record_error(error.diagnostic());
            // Morse ends a failed HTTP-200 stream with an error object and
            // no [DONE]. Finish at that event rather than losing the actual
            // failure to a later EOF or waiting indefinitely for more data.
            // Usage above is observed first, and Error withholds staged tools.
            // Other gateways may still send usage after their error frame.
            if !response_complete
                && canonical_provider_id(&self.partial.provider) == Some("morse")
            {
                self.finish_response();
                return Ok(());
            }
        }

        // A choice is an independent generated candidate, not another fragment
        // of this reply. Its terminal marker cannot complete the primary call.
        let selected = selected.map_err(|message| {
            let message = format!("OpenAI stream choice error: {message}");
            self.record_error(message.clone());
            Error::api(message)
        })?;
        if let Some(mut choice) = selected {
            choice.delta.normalize_reasoning();
            if self.openrouter_reasoning.is_none() {
                choice.delta.reasoning_details = None;
            }
            if !self.started
                && choice.finish_reason.is_none()
                && choice.delta.content.is_none()
                && choice.delta.reasoning_content.is_none()
                && choice.delta.reasoning_details.is_none()
                && choice.delta.tool_calls.is_none()
            {
                self.ensure_started();
                return Ok(());
            }

            self.process_choice(choice);
        }

        Ok(())
    }

    fn record_error(&mut self, message: String) {
        self.partial.stop_reason = StopReason::Error;
        // A trailing finish reason or secondary parse error must not conceal
        // the provider's original failure.
        if self.partial.error_message.is_none() {
            self.partial.error_message = Some(message);
        }
    }

    fn finalize_tool_call_arguments(&mut self) -> Result<()> {
        // Validate the whole batch before exposing any completed tool call.
        // Best-effort streaming snapshots are for display, never execution.
        let mut ids = HashSet::new();
        let arguments = self
            .tool_calls
            .iter()
            .map(|tc| {
                validate_final_tool_identity(&mut ids, &tc.id, &tc.name)
                    .and_then(|()| parse_final_tool_arguments(&tc.arguments))
                    .map_err(|message| {
                        Error::api(format!(
                            "Invalid OpenAI tool call at index {}: {message}",
                            tc.index
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?;

        for (tc, arguments) in self.tool_calls.iter().zip(arguments) {
            if let Some(ContentBlock::ToolCall(block)) =
                self.partial.content.get_mut(tc.content_index)
            {
                block.arguments = arguments;
            }
        }
        Ok(())
    }

    /// Append only text that is safe to expose to streaming clients and replay.
    fn append_text(&mut self, content: String) {
        let content_index = if matches!(self.partial.content.last(), Some(ContentBlock::Text(_))) {
            self.partial.content.len() - 1
        } else {
            let index = self.partial.content.len();
            self.partial
                .content
                .push(ContentBlock::Text(TextContent::new("")));
            self.pending_events.push_back(StreamEvent::TextStart {
                content_index: index,
            });
            index
        };
        if let Some(ContentBlock::Text(text)) = self.partial.content.get_mut(content_index) {
            text.text.push_str(&content);
        }
        self.pending_events.push_back(StreamEvent::TextDelta {
            content_index,
            delta: content,
        });
    }

    fn process_text(&mut self, content: String) {
        let visible = match &mut self.deepseek_recovery {
            Some(recovery) => match recovery.feed(&content) {
                Ok(visible) if visible.is_empty() => return,
                Ok(visible) => visible,
                // Defer rejection until terminal: genuine native calls may
                // still arrive and remain authoritative over the text lane.
                Err(_) => return,
            },
            None => content,
        };
        self.append_text(visible);
    }

    fn finalize_deepseek_content(&mut self) {
        let Some(mut recovery) = self.deepseek_recovery.take() else {
            return;
        };
        let native_calls = !self.tool_calls.is_empty();
        if native_calls && self.partial.stop_reason == StopReason::Stop {
            self.partial.stop_reason = StopReason::ToolUse;
        }
        let parts = match recovery.finish() {
            Ok(parts) => parts,
            Err(_) if native_calls => {
                tracing::debug!("Ignored malformed DeepSeek text markup beside native tool calls");
                return;
            }
            Err(message) => {
                self.record_error(message.to_string());
                return;
            }
        };
        // Some hosts send the same call through both text and the native lane.
        // Native deltas are authoritative, even if they arrived after the text.
        // Interrupted/refused/failed responses never gain executable calls.
        // Text that arrived after finish_reason=stop is kept as text only: a
        // reply that had ended cannot gain an executable call (#305).
        let recover_calls = !native_calls
            && !self.text_after_stop
            && matches!(
                self.partial.stop_reason,
                StopReason::Stop | StopReason::ToolUse
            );
        for part in parts {
            match part {
                deepseek::Part::Text(text) => self.append_text(text),
                deepseek::Part::Call { name, arguments } if recover_calls => {
                    let content_index = self.partial.content.len();
                    let id = format!("call_{}", uuid::Uuid::new_v4().simple());
                    let raw_arguments = arguments.to_string();
                    self.partial.content.push(ContentBlock::ToolCall(ToolCall {
                        id: id.clone(),
                        name: name.clone(),
                        arguments,
                        thought_signature: None,
                    }));
                    self.pending_events.push_back(StreamEvent::ToolCallStart {
                        content_index,
                        id: id.clone(),
                        name: name.clone(),
                    });
                    self.pending_events.push_back(StreamEvent::ToolCallDelta {
                        content_index,
                        delta: raw_arguments.clone(),
                    });
                    self.tool_calls.push(ToolCallState {
                        index: self.tool_calls.len(),
                        content_index,
                        id,
                        name,
                        arguments: raw_arguments,
                    });
                    if self.partial.stop_reason == StopReason::Stop {
                        self.partial.stop_reason = StopReason::ToolUse;
                    }
                }
                deepseek::Part::Call { .. } => {}
            }
        }
    }

    fn finalize_content(&mut self) {
        if self.finalized {
            return;
        }
        self.finalized = true;
        self.finalize_deepseek_content();

        // Syntactically complete arguments do not make a token-limited tool
        // batch complete. The shared agent can execute calls on Length, so
        // withhold every call even when all received fragments parse.
        if self.partial.stop_reason == StopReason::Length && !self.tool_calls.is_empty() {
            self.record_error(
                "OpenAI response was truncated before tool-call completion; local tool calls withheld"
                    .to_string(),
            );
        }

        if let Err(error) = self.finalize_tool_call_arguments() {
            self.record_error(error.to_string());
            // Do not persist a synthetically completed argument snapshot as
            // the final arguments of an invalid response.
            for tc in &self.tool_calls {
                if let Some(ContentBlock::ToolCall(block)) =
                    self.partial.content.get_mut(tc.content_index)
                {
                    block.arguments = serde_json::Value::Null;
                }
            }
        }

        if self.partial.stop_reason != StopReason::Error
            && let Some(index) = self.openrouter_reasoning_index
            && let Some(signature) = self
                .openrouter_reasoning
                .as_ref()
                .and_then(openrouter::ReasoningDetails::signature)
            && let Some(ContentBlock::Thinking(thinking)) = self.partial.content.get_mut(index)
        {
            thinking.thinking_signature = Some(signature);
        }

        for (content_index, block) in self.partial.content.iter().enumerate() {
            match block {
                ContentBlock::Text(text) => {
                    self.pending_events.push_back(StreamEvent::TextEnd {
                        content_index,
                        content: text.text.clone(),
                    });
                }
                ContentBlock::Thinking(thinking) => {
                    self.pending_events.push_back(StreamEvent::ThinkingEnd {
                        content_index,
                        content: thinking.thinking.clone(),
                    });
                }
                _ => {}
            }
        }

        if self.partial.stop_reason != StopReason::Error {
            for tc in &self.tool_calls {
                if let Some(ContentBlock::ToolCall(tool_call)) =
                    self.partial.content.get(tc.content_index)
                {
                    self.pending_events.push_back(StreamEvent::ToolCallEnd {
                        content_index: tc.content_index,
                        tool_call: tool_call.clone(),
                    });
                }
            }
        }
    }

    fn finish_response(&mut self) {
        if self.done {
            return;
        }
        // A closed transport is not sufficient: both a complete JSON body and
        // an SSE [DONE] need a choice's finish_reason before tools can execute.
        if !self.finalized
            && !self.stop_deferred
            && matches!(
                self.partial.stop_reason,
                StopReason::Stop | StopReason::ToolUse | StopReason::Length
            )
        {
            self.record_error(
                "OpenAI response ended before a finish reason; local tool calls withheld"
                    .to_string(),
            );
        }
        if self.audio_input_in_request && !self.usage_received {
            self.partial.usage.billing = Some(BillingUsage::Unavailable {
                reason: "The completed audio request did not report token usage or a billed total"
                    .to_string(),
            });
            if let Some(observer) = &self.usage_observer
                && let Err(error) = observer.observe(&self.partial.usage)
            {
                self.record_error(error.to_string());
            }
        }
        if self.partial.usage.has_explicit_billing() {
            if let Some(observer) = &self.usage_observer {
                match observer.observe_authoritative(&mut self.partial.usage) {
                    Ok(()) => self.complete_billing_received = true,
                    Err(error) => self.record_error(error.to_string()),
                }
            } else {
                self.complete_billing_received = true;
            }
        }
        self.ensure_started();
        self.finalize_content();
        self.done = true;
        let reason = self.partial.stop_reason;
        let message = std::mem::take(&mut self.partial);
        self.pending_events
            .push_back(StreamEvent::Done { reason, message });
    }

    fn thinking_block(&mut self) -> usize {
        if matches!(self.partial.content.last(), Some(ContentBlock::Thinking(_))) {
            return self.partial.content.len() - 1;
        }
        let content_index = self.partial.content.len();
        self.partial
            .content
            .push(ContentBlock::Thinking(ThinkingContent {
                thinking: String::new(),
                thinking_signature: None,
            }));
        self.pending_events
            .push_back(StreamEvent::ThinkingStart { content_index });
        content_index
    }

    #[allow(clippy::too_many_lines)]
    fn process_choice(&mut self, choice: OpenAIChoice) {
        let mut delta = choice.delta;
        if self.stop_deferred && !self.finalized {
            // A deferred text-only stop still accepts text, which some
            // gateways send after it (#305). It never accepts a tool call or a
            // different finish reason: those would change an ended reply.
            let late_tool_call = delta
                .tool_calls
                .as_ref()
                .is_some_and(|calls| !calls.is_empty());
            let other_reason = choice
                .finish_reason
                .as_deref()
                .is_some_and(|reason| reason != "stop");
            if late_tool_call || other_reason {
                self.record_error(
                    "OpenAI sent a tool call or another finish reason after finish_reason=stop"
                        .to_string(),
                );
                self.finalize_content();
                return;
            }
            self.text_after_stop |= delta
                .content
                .as_deref()
                .is_some_and(|text| !text.is_empty())
                || delta
                    .reasoning_content
                    .as_deref()
                    .is_some_and(|text| !text.is_empty());
        }
        if self.finalized {
            if matches!(
                choice.finish_reason.as_deref(),
                Some("content_filter" | "error")
            ) {
                self.record_error("OpenAI reported a terminal stream failure".to_string());
            } else if choice.finish_reason.as_deref() == Some("length")
                && !self.tool_calls.is_empty()
            {
                // A late truncation signal invalidates an earlier tool_calls
                // marker too. Block-end events are previews, not authority.
                self.record_error(
                    "OpenAI response was truncated before tool-call completion; local tool calls withheld"
                        .to_string(),
                );
            } else if choice
                .finish_reason
                .as_deref()
                .is_some_and(|reason| !matches!(reason, "stop" | "length" | "tool_calls"))
            {
                self.record_error("OpenAI returned an unsupported finish reason".to_string());
            }
            let has_content = delta
                .content
                .as_deref()
                .is_some_and(|text| !text.is_empty())
                || delta
                    .reasoning_content
                    .as_deref()
                    .is_some_and(|text| !text.is_empty())
                || delta
                    .tool_calls
                    .as_ref()
                    .is_some_and(|calls| !calls.is_empty())
                || delta.reasoning_details.as_ref().is_some_and(|details| {
                    details.as_array().is_none_or(|items| !items.is_empty())
                });
            if has_content {
                self.record_error("OpenAI sent content after a terminal finish reason".to_string());
            }
            // Empty duplicate terminal frames are harmless, but must not
            // overwrite a failure or emit duplicate block-end events.
            return;
        }
        if delta.content.is_some()
            || delta.tool_calls.is_some()
            || delta.reasoning_content.is_some()
            || delta.reasoning_details.is_some()
        {
            self.ensure_started();
        }

        // Handle finish reason - may arrive in empty delta without content/tool_calls
        // Ensure we emit Start before processing finish_reason
        if choice.finish_reason.is_some() {
            self.ensure_started();
        }

        if let Some(details) = delta.reasoning_details.take()
            && let Some(capture) = self.openrouter_reasoning.as_mut()
        {
            match capture.extend(details) {
                Ok(visible) => {
                    // Metadata-only frames and even [] carry continuation
                    // state. Store it in one internal thinking signature,
                    // never as visible text or on every parallel tool call.
                    if self.openrouter_reasoning_index.is_none() {
                        // Details may first arrive after plain reasoning and
                        // answer text. Reuse that reasoning block instead of
                        // emitting a second, empty visible block.
                        let existing = self
                            .partial
                            .content
                            .iter()
                            .position(|block| matches!(block, ContentBlock::Thinking(_)));
                        let index = existing.unwrap_or_else(|| self.thinking_block());
                        self.openrouter_reasoning_index = Some(index);
                    }
                    // Some gateways send both representations in one frame.
                    if !visible.is_empty() {
                        delta.reasoning_content = Some(visible);
                    }
                }
                Err(error) => self.record_error(error.to_string()),
            }
        }

        // OpenRouter can send final signatures after answer text, sometimes
        // accompanied by the flat reasoning alias again. Capture those records
        // above without reopening or duplicating a visible thinking block.
        if self.openrouter_reasoning.is_some() && self.openrouter_text_started {
            delta.reasoning_content = None;
        }

        // Handle visible reasoning content (including native DeepSeek R1).
        if let Some(reasoning) = delta.reasoning_content {
            let content_index = self.thinking_block();

            if let Some(ContentBlock::Thinking(t)) = self.partial.content.get_mut(content_index) {
                t.thinking.push_str(&reasoning);
            }

            self.pending_events.push_back(StreamEvent::ThinkingDelta {
                content_index,
                delta: reasoning,
            });
        }

        // Handle text content. DeepSeek markup stays out of client snapshots
        // until the entire terminal tool batch has been validated.
        if let Some(content) = delta.content {
            self.openrouter_text_started |= !content.is_empty();
            self.process_text(content);
        }

        // Handle tool calls

        if let Some(tool_calls) = delta.tool_calls {
            for tc_delta in tool_calls {
                let index = tc_delta.index as usize;

                // OpenAI may emit sparse tool-call indices. Match by logical index

                // instead of assuming contiguous 0..N ordering in arrival order.

                let tool_state_idx = if let Some(existing_idx) =
                    self.tool_calls.iter().position(|tc| tc.index == index)
                {
                    existing_idx
                } else {
                    let content_index = self.partial.content.len();

                    self.tool_calls.push(ToolCallState {
                        index,

                        content_index,

                        id: String::new(),

                        name: String::new(),

                        arguments: String::new(),
                    });

                    // Initialize the tool call block in partial content

                    self.partial.content.push(ContentBlock::ToolCall(ToolCall {
                        id: String::new(),

                        name: String::new(),

                        arguments: serde_json::Value::Null,

                        thought_signature: None,
                    }));

                    // #129: the opening chunk carries the tool-call id and
                    // (usually) the function name — surface them on the start
                    // event so agent-side partials are correlatable from the
                    // first delta. The accumulation below remains the source
                    // of truth for the provider-side partial.
                    self.pending_events.push_back(StreamEvent::ToolCallStart {
                        content_index,
                        id: tc_delta.id.clone().unwrap_or_default(),
                        name: tc_delta
                            .function
                            .as_ref()
                            .and_then(|f| f.name.clone())
                            .unwrap_or_default(),
                    });

                    self.tool_calls.len() - 1
                };

                let tc = &mut self.tool_calls[tool_state_idx];

                let content_index = tc.content_index;

                // Update ID if present

                if let Some(id) = tc_delta.id {
                    tc.id.push_str(&id);

                    if let Some(ContentBlock::ToolCall(block)) =
                        self.partial.content.get_mut(content_index)
                    {
                        block.id.clone_from(&tc.id);
                    }
                }

                // Update function name if present

                if let Some(function) = tc_delta.function {
                    if let Some(name) = function.name {
                        tc.name.push_str(&name);

                        if let Some(ContentBlock::ToolCall(block)) =
                            self.partial.content.get_mut(content_index)
                        {
                            block.name.clone_from(&tc.name);
                        }
                    }

                    if let Some(args) = function.arguments {
                        tc.arguments.push_str(&args);

                        // #124: keep the partial block's `arguments` growing as
                        // deltas arrive, so snapshot-based clients (RPC/ACP IDE
                        // frontends) render a large tool call as it streams
                        // instead of a pause then a pop-in. `complete_partial_json`
                        // best-effort closes the accumulated prefix into valid
                        // JSON; on an un-completable fragment it returns None and
                        // we keep the last good value (never wrong data). The
                        // terminal event still sets the fully-parsed arguments.
                        if let Some(partial_args) = complete_partial_json(&tc.arguments)
                            && let Some(ContentBlock::ToolCall(block)) =
                                self.partial.content.get_mut(content_index)
                        {
                            block.arguments = partial_args;
                        }

                        // The delta is still emitted for streaming consumers.
                        self.pending_events.push_back(StreamEvent::ToolCallDelta {
                            content_index,

                            delta: args,
                        });
                    }
                }
            }
        }

        // Handle finish reason (MUST happen after delta processing to capture final chunks)

        if let Some(reason) = choice.finish_reason {
            if matches!(reason.as_str(), "content_filter" | "error") {
                self.record_error(format!("OpenAI stream stopped with finish_reason={reason}"));
            } else if self.partial.stop_reason != StopReason::Error {
                match reason.as_str() {
                    "stop" => self.partial.stop_reason = StopReason::Stop,
                    "length" => self.partial.stop_reason = StopReason::Length,
                    "tool_calls" => self.partial.stop_reason = StopReason::ToolUse,
                    // Never turn an unrecognized failure into an executable
                    // Stop. Keep diagnostics free of untrusted wire values.
                    _ => self
                        .record_error("OpenAI returned an unsupported finish reason".to_string()),
                }
            }
            // Some OpenAI-compatible gateways send finish_reason=stop before
            // the reply's text (#305). A text-only stop waits for [DONE], which
            // seals every successful response anyway. A tool batch, a
            // truncation or a failure is sealed here, as the terminal tool
            // proof requires.
            if self.partial.stop_reason == StopReason::Stop && self.tool_calls.is_empty() {
                self.stop_deferred = true;
            } else {
                self.finalize_content();
            }
        }
    }
}

/// Select the single reply consumed by Chat Completions transports. Wire
/// array order can change between chunks, so only index zero owns its content
/// and finish reason. A lone unindexed choice supports compatible gateways;
/// multi-choice frames need explicit, unique indices before any content from
/// the frame is delivered. The usual single-choice path allocates no ledger.
pub(super) fn select_primary_choice<T>(
    mut choices: Vec<T>,
    index: impl Fn(&T) -> Option<u32>,
) -> std::result::Result<Option<T>, &'static str> {
    if choices.len() <= 1 {
        return Ok(choices
            .pop()
            .filter(|choice| index(choice).unwrap_or(0) == 0));
    }
    let mut indices = HashSet::with_capacity(choices.len());
    let mut selected = None;
    for choice in choices {
        let Some(choice_index) = index(&choice) else {
            return Err("multiple choices require explicit indices");
        };
        if !indices.insert(choice_index) {
            return Err("duplicate choice index");
        }
        if choice_index == 0 {
            selected = Some(choice);
        }
    }
    Ok(selected)
}

/// Each completed call needs an unambiguous result identity and a function
/// name. Validate the accumulated wire values without repairing them: changing
/// an ID here would no longer answer the call the provider actually emitted.
/// Diagnostics exclude the values, which can contain sensitive provider data.
pub(super) fn validate_final_tool_identity<'a>(
    ids: &mut HashSet<&'a str>,
    id: &'a str,
    name: &str,
) -> std::result::Result<(), &'static str> {
    if id.trim().is_empty() {
        return Err("tool call ID is empty");
    }
    if name.trim().is_empty() {
        return Err("tool function name is empty");
    }
    if !ids.insert(id) {
        return Err("tool call ID is duplicated");
    }
    Ok(())
}

/// Parse final tool arguments without the repairs used for streaming previews.
/// Empty arguments remain compatible with providers that omit an empty object.
/// Every nonempty payload must be a complete JSON object with unique decoded
/// keys in every nested object. Error text deliberately excludes the payload,
/// which may contain secrets.
pub(super) fn parse_final_tool_arguments(
    raw: &str,
) -> std::result::Result<serde_json::Value, &'static str> {
    if raw.trim().is_empty() {
        return Ok(serde_json::json!({}));
    }
    let arguments: serde_json::Value =
        serde_json::from_str(raw).map_err(|_| "arguments are not complete JSON")?;
    if !arguments.is_object() {
        return Err("arguments must be a JSON object");
    }
    serde_json::from_str::<UniqueToolArgumentKeys>(raw)
        .map_err(|_| "arguments contain duplicate JSON object keys")?;
    Ok(arguments)
}

/// Decode a value only when every object has unambiguous field names. Use the
/// same decoded-key check as terminal tool arguments, including escaped keys.
pub(crate) fn parse_unique_json_value(raw: &str) -> serde_json::Result<serde_json::Value> {
    let value = serde_json::from_str(raw)?;
    serde_json::from_str::<UniqueToolArgumentKeys>(raw)?;
    Ok(value)
}

/// Validation-only JSON traversal that rejects duplicate decoded object keys
/// before serde_json::Value can silently keep the last occurrence.
pub(super) struct UniqueToolArgumentKeys;

impl<'de> Deserialize<'de> for UniqueToolArgumentKeys {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(Self)
    }
}

impl<'de> serde::de::Visitor<'de> for UniqueToolArgumentKeys {
    type Value = Self;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("JSON with unique object keys")
    }

    fn visit_map<A>(self, mut map: A) -> std::result::Result<Self, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        let mut keys = HashSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !keys.insert(key) {
                return Err(serde::de::Error::custom("duplicate JSON object key"));
            }
            map.next_value::<Self>()?;
        }
        Ok(self)
    }

    fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<Self, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        while sequence.next_element::<Self>()?.is_some() {}
        Ok(self)
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> std::result::Result<Self, E> {
        Ok(self)
    }
    fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self, E> {
        Ok(self)
    }
    fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self, E> {
        Ok(self)
    }
    fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self, E> {
        Ok(self)
    }
    fn visit_str<E: serde::de::Error>(self, _: &str) -> std::result::Result<Self, E> {
        Ok(self)
    }
    fn visit_string<E: serde::de::Error>(self, _: String) -> std::result::Result<Self, E> {
        Ok(self)
    }
    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self, E> {
        Ok(self)
    }
}

#[cfg(test)]
#[path = "openai_terminal_safety_tests.rs"]
mod terminal_safety_tests;

#[cfg(test)]
#[path = "openai_deepseek_tests.rs"]
mod deepseek_tests;

// ============================================================================
// OpenAI API Types
// ============================================================================

#[derive(Debug, Serialize)]
pub struct OpenAIRequest<'a> {
    model: &'a str,
    messages: Vec<OpenAIMessage<'a>>,
    /// This transport consumes audio input and produces ordinary text/tool
    /// output; audio generation is a separate feature.
    #[serde(skip_serializing_if = "Option::is_none")]
    modalities: Option<[&'static str; 1]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    /// Some providers (e.g., o1-series) use `max_completion_tokens` instead of `max_tokens`.
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<OpenAITool<'a>>>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<OpenAIStreamOptions>,
    /// OpenRouter usage accounting (`{"include": true}`), gh #221. Omitted for
    /// every other provider so their wire format is unchanged.
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<OpenAIUsageAccounting>,
    /// DeepSeek-only thinking toggle (`{"type": "enabled" | "disabled"}`). Other
    /// OpenAI-compatible providers never set this, so it serializes away.
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<OpenAIThinking>,
    /// Plain reasoning effort, enabled explicitly or by the DeepSeek dialect.
    /// DeepSeek maps
    /// `low`/`medium` to `high` and `xhigh` to `max` itself, so we only emit the
    /// two values it documents — unless a catalog `thinkingLevelMap` remaps the
    /// level, in which case the mapped value (borrowed from the provider's
    /// compat config) is sent verbatim.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a str>,
    /// OpenRouter's normalized reasoning control (`{"effort": …}` or
    /// `{"max_tokens": …}`), gh #220. Only the OpenRouter dialect sets it; a
    /// `compat.openRouterRouting` object carrying its own `reasoning` key
    /// still wins because routing overrides are merged after serialization.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<OpenRouterReasoning<'a>>,
    /// Cache-affinity key (OpenAI `prompt_cache_key`, gh #188). Omitted when
    /// unset so backends that reject unknown params never see it. See
    /// `StreamOptions::prompt_cache_key`.
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_cache_key: Option<String>,
    /// Processing tier (`/fast` → `priority`). Set only for backends that
    /// honor it; see `provider::openai_service_tier`.
    #[serde(skip_serializing_if = "Option::is_none")]
    service_tier: Option<String>,
}

#[derive(Debug, Serialize)]
struct OpenAIStreamOptions {
    include_usage: bool,
}

/// OpenRouter request-level usage accounting toggle (gh #221).
#[derive(Debug, Serialize)]
struct OpenAIUsageAccounting {
    include: bool,
}

/// OpenRouter's `reasoning` request object (gh #220). `effort` and
/// `max_tokens` are mutually exclusive per the OpenRouter docs, so exactly one
/// is populated.
#[derive(Debug, Serialize)]
struct OpenRouterReasoning<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    effort: Option<Cow<'a, str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
}

/// DeepSeek's `thinking` request object on the chat-completions transport.
/// `{"type": "enabled"}` turns on thinking mode; `{"type": "disabled"}` forces
/// the non-thinking path. Serialized only for DeepSeek (see `ReasoningStyle`).
#[derive(Debug, Serialize)]
struct OpenAIThinking {
    #[serde(rename = "type")]
    kind: &'static str,
}

/// Request-side reasoning dialect for OpenAI-compatible providers that take
/// non-standard reasoning controls. The plain Chat Completions transport has no
/// reasoning toggle, so this is `None` for OpenAI/Groq/etc. and the emitted
/// body is byte-for-byte unchanged for them. Kept as an enum so other dialects
/// (zai/qwen) can be added without touching the `build_request` call site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReasoningStyle {
    /// Plain `reasoning_effort`, only for an explicit capability declaration.
    OpenAI,
    /// DeepSeek: `thinking: {type: enabled|disabled}` + `reasoning_effort`
    /// (`high`|`max`). Mirrors the legacy `@earendil-works/pi-ai` `thinkingFormat`.
    DeepSeek,
    /// OpenRouter: the gateway's normalized `reasoning: {effort | max_tokens}`
    /// object (`compat.thinkingFormat: "openrouter"`, the default on the
    /// OpenRouter transport; gh #220).
    OpenRouter,
}

#[derive(Debug, Serialize)]
struct OpenAIMessage<'a> {
    role: Cow<'a, str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<OpenAIContent<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OpenAIToolCallRef<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<&'a str>,
    /// Native DeepSeek/Morse reasoning replay; omitted for other providers and roles.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<Cow<'a, str>>,
    /// Opaque OpenRouter continuation, fenced by transport, provider, and model.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_details: Option<Vec<serde_json::Value>>,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum OpenAIContent<'a> {
    Text(Cow<'a, str>),
    Parts(Vec<OpenAIContentPart<'a>>),
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum OpenAIContentPart<'a> {
    Text { text: Cow<'a, str> },
    ImageUrl { image_url: OpenAIImageUrl<'a> },
    InputAudio { input_audio: OpenAIInputAudio<'a> },
}

#[derive(Debug, Serialize)]
struct OpenAIInputAudio<'a> {
    data: Cow<'a, str>,
    format: &'static str,
}

#[derive(Debug, Serialize)]
struct OpenAIImageUrl<'a> {
    url: String,
    #[serde(skip)]
    // Phantom data for lifetime if needed, but url is String here as constructed from format!
    _phantom: std::marker::PhantomData<&'a ()>,
}

#[derive(Debug, Serialize)]
struct OpenAIToolCallRef<'a> {
    id: &'a str,
    r#type: &'static str,
    function: OpenAIFunctionRef<'a>,
}

#[derive(Debug, Serialize)]
struct OpenAIFunctionRef<'a> {
    name: &'a str,
    arguments: String,
}

#[derive(Debug, Serialize)]
struct OpenAITool<'a> {
    r#type: &'static str,
    function: OpenAIFunction<'a>,
}

#[derive(Debug, Serialize)]
struct OpenAIFunction<'a> {
    name: &'a str,
    description: &'a str,
    parameters: &'a serde_json::Value,
}

// ============================================================================
// Streaming Response Types
// ============================================================================

#[derive(Debug, Deserialize)]
struct OpenAIStreamChunk {
    #[serde(default)]
    choices: Vec<OpenAIChoice>,
    #[serde(default)]
    usage: Option<OpenAIUsage>,
    #[serde(default)]
    error: Option<OpenAIChunkError>,
}

#[derive(Debug, Deserialize)]
struct OpenAIChoice {
    #[serde(default)]
    index: Option<u32>,
    delta: OpenAIDelta,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAIDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    /// Gateways disagree on the name of the streamed reasoning field:
    /// `reasoning_content` (DeepSeek), `reasoning` (OpenRouter) and
    /// `reasoning_text`. The two alternatives are read as raw JSON so that a
    /// gateway sending a non-string there cannot fail the whole chunk.
    #[serde(default)]
    reasoning: Option<serde_json::Value>,
    #[serde(default)]
    reasoning_text: Option<serde_json::Value>,
    /// Keep the gateway payload opaque until bounded, dialect-specific validation.
    #[serde(default)]
    reasoning_details: Option<serde_json::Value>,
    #[serde(default)]
    tool_calls: Option<Vec<OpenAIToolCallDelta>>,
}

impl OpenAIDelta {
    /// Fold a non-empty `reasoning` or `reasoning_text` string into
    /// `reasoning_content` when that field carries no text itself.
    fn normalize_reasoning(&mut self) {
        if self
            .reasoning_content
            .as_deref()
            .is_some_and(|text| !text.is_empty())
        {
            return;
        }
        let alternative = [self.reasoning.take(), self.reasoning_text.take()]
            .into_iter()
            .flatten()
            .find_map(|value| match value {
                serde_json::Value::String(text) if !text.is_empty() => Some(text),
                _ => None,
            });
        if alternative.is_some() {
            self.reasoning_content = alternative;
        }
    }
}

#[derive(Debug, Deserialize)]
struct OpenAIToolCallDelta {
    index: u32,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<OpenAIFunctionDelta>,
}

#[derive(Debug, Deserialize)]
struct OpenAIFunctionDelta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
#[allow(clippy::struct_field_names)]
struct OpenAIUsage {
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: Option<u64>,
    total_tokens: u64,
    #[serde(default)]
    prompt_tokens_details: Option<OpenAIPromptTokensDetails>,
    #[serde(default)]
    completion_tokens_details: Option<OpenAICompletionTokensDetails>,
    /// DeepSeek reports the cache-miss (uncached) prompt token count directly.
    /// When present it is the authoritative source for `usage.input`.
    #[serde(default)]
    prompt_cache_miss_tokens: Option<u64>,
    /// OpenRouter usage accounting: the billed cost in USD for this request
    /// (present when the request asked for `usage: {include: true}`, gh #221).
    #[serde(
        default,
        deserialize_with = "crate::provider::deserialize_reported_cost"
    )]
    cost: Option<serde_json::Value>,
    /// xAI's exact billed total, in integer units of 10^-10 USD.
    #[serde(
        default,
        deserialize_with = "crate::provider::deserialize_reported_cost"
    )]
    cost_in_usd_ticks: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct OpenAIPromptTokensDetails {
    #[serde(default)]
    cached_tokens: Option<u64>,
    #[serde(default)]
    audio_tokens: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct OpenAICompletionTokensDetails {
    #[serde(default)]
    audio_tokens: Option<u64>,
}

impl OpenAIUsage {
    fn billing(&self, audio_input_in_request: bool) -> Option<BillingUsage> {
        let unavailable = |reason: &str| BillingUsage::Unavailable {
            reason: reason.to_string(),
        };
        let reported_total = match crate::provider::reported_cost_total(
            self.cost.as_ref(),
            self.cost_in_usd_ticks.as_ref(),
        ) {
            Ok(total) => total,
            Err(reason) => return Some(unavailable(reason)),
        };
        let input_audio = self
            .prompt_tokens_details
            .as_ref()
            .and_then(|details| details.audio_tokens);
        let output_audio = self
            .completion_tokens_details
            .as_ref()
            .and_then(|details| details.audio_tokens)
            .unwrap_or(0);
        let cached = self
            .prompt_tokens_details
            .as_ref()
            .and_then(|details| details.cached_tokens)
            .unwrap_or(0);
        let cannot_partition = |reason: &str| {
            Some(reported_total.map_or_else(
                || unavailable(reason),
                |total| BillingUsage::ReportedTotal { total },
            ))
        };
        if audio_input_in_request && input_audio.is_none() {
            return cannot_partition(
                "Audio input usage is missing prompt_tokens_details.audio_tokens",
            );
        }
        let input_audio = input_audio.unwrap_or(0);
        if (audio_input_in_request || input_audio > 0 || output_audio > 0)
            && self.completion_tokens.is_none()
        {
            return cannot_partition("Audio request usage is missing completion_tokens");
        }
        let output = self.completion_tokens.unwrap_or(0);
        if input_audio > self.prompt_tokens || output_audio > output {
            return cannot_partition("Audio token counts exceed the provider's total token counts");
        }
        if input_audio > 0 && cached > 0 {
            // Chat Completions exposes aggregate cached tokens, without the
            // Realtime API's modality cache split. Guessing all cache reads
            // were text can discount the more expensive audio incorrectly.
            return cannot_partition("Cached audio/text tokens have no exact modality partition");
        }
        if audio_input_in_request || input_audio > 0 || output_audio > 0 {
            let Some(input) = self
                .prompt_tokens
                .checked_sub(input_audio)
                .and_then(|tokens| tokens.checked_sub(cached))
            else {
                return cannot_partition(
                    "Cached token counts exceed the provider's prompt token counts",
                );
            };
            return Some(BillingUsage::Tokens {
                text: BillingTokenCounts {
                    input,
                    output: output - output_audio,
                    cache_read: cached,
                    cache_write: 0,
                },
                audio: BillingTokenCounts {
                    input: input_audio,
                    output: output_audio,
                    ..Default::default()
                },
                reported_total,
            });
        }
        reported_total.map(|total| BillingUsage::Tokens {
            text: BillingTokenCounts {
                input: self
                    .prompt_cache_miss_tokens
                    .unwrap_or_else(|| self.prompt_tokens.saturating_sub(cached)),
                output,
                cache_read: cached,
                cache_write: 0,
            },
            audio: BillingTokenCounts::default(),
            reported_total: Some(total),
        })
    }
}

#[derive(Debug, Deserialize)]
struct OpenAIChunkError {
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    code: Option<serde_json::Value>,
}

impl OpenAIChunkError {
    fn diagnostic(&self) -> String {
        let message = self
            .message
            .as_deref()
            .map(str::trim)
            .filter(|message| !message.is_empty())
            .unwrap_or("OpenAI returned an error while streaming");
        match self.code.as_ref() {
            Some(serde_json::Value::String(code)) if !code.trim().is_empty() => {
                format!("{message} (code: {})", code.trim())
            }
            Some(serde_json::Value::Number(code)) => format!("{message} (code: {code})"),
            _ => message.to_string(),
        }
    }
}

// ============================================================================
// Conversion Functions
// ============================================================================

/// Reconstruct the exact native reasoning text from already-screened
/// same-provider history. Signed or foreign reasoning is never downgraded into
/// an unsigned replay field.
fn replay_reasoning_content<'a>(
    assistant: &'a AssistantMessage,
    provider: &str,
    model: &str,
) -> Cow<'a, str> {
    if assistant.api != "openai-completions"
        || !crate::provider_metadata::provider_ids_match(&assistant.provider, provider)
        || assistant.model != model
    {
        return Cow::Borrowed("");
    }
    let mut parts = assistant.content.iter().filter_map(|block| match block {
        ContentBlock::Thinking(thinking) if thinking.thinking_signature.is_none() => {
            Some(thinking.thinking.as_str())
        }
        _ => None,
    });
    let Some(first) = parts.next() else {
        return Cow::Borrowed("");
    };
    let Some(second) = parts.next() else {
        return Cow::Borrowed(first);
    };
    let mut reasoning = String::from(first);
    reasoning.push_str(second);
    for part in parts {
        reasoning.push_str(part);
    }
    Cow::Owned(reasoning)
}

#[allow(clippy::too_many_lines)]
fn convert_message_to_openai<'a>(
    message: &'a Message,
    tool_images: &mut Vec<OpenAIContentPart<'a>>,
    audio_input: bool,
) -> OpenAIMessage<'a> {
    match message {
        Message::User(user) => OpenAIMessage {
            role: Cow::Borrowed("user"),
            content: Some(convert_user_content(&user.content, audio_input)),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
            reasoning_details: None,
        },
        Message::Custom(custom) => OpenAIMessage {
            role: Cow::Borrowed("user"),
            content: Some(OpenAIContent::Text(Cow::Borrowed(&custom.content))),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
            reasoning_details: None,
        },
        Message::Assistant(assistant) => {
            // Collect text content
            let text: String = assistant
                .content
                .iter()
                .filter_map(|b| match b {
                    ContentBlock::Text(t) => Some(t.text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n\n");

            // Collect tool calls
            let tool_calls: Vec<OpenAIToolCallRef<'_>> = assistant
                .content
                .iter()
                .filter_map(|b| match b {
                    ContentBlock::ToolCall(tc) => Some(OpenAIToolCallRef {
                        id: &tc.id,
                        r#type: "function",
                        function: OpenAIFunctionRef {
                            name: &tc.name,
                            arguments: tc.arguments.to_string(),
                        },
                    }),
                    _ => None,
                })
                .collect();

            let content = if text.is_empty() {
                // Send empty string instead of omitting the field. Some
                // OpenAI-compatible providers (e.g. GLM via Ollama Cloud) reject
                // requests where assistant messages have no content field.
                // An empty string is valid per the OpenAI spec and accepted
                // by all known providers.
                Some(OpenAIContent::Text(Cow::Borrowed("")))
            } else {
                Some(OpenAIContent::Text(Cow::Owned(text)))
            };

            let tool_calls = if tool_calls.is_empty() {
                None
            } else {
                Some(tool_calls)
            };

            OpenAIMessage {
                role: Cow::Borrowed("assistant"),
                content,
                tool_calls,
                tool_call_id: None,
                reasoning_content: None,
                reasoning_details: None,
            }
        }
        Message::ToolResult(result) => {
            let mut text_parts: Vec<Cow<'_, str>> = Vec::new();
            let mut image_parts = Vec::new();

            for block in &result.content {
                match block {
                    ContentBlock::Text(t) => text_parts.push(Cow::Borrowed(t.text.as_str())),
                    ContentBlock::Image(img) => {
                        let url = format!("data:{};base64,{}", img.mime_type, img.data);
                        image_parts.push(OpenAIContentPart::ImageUrl {
                            image_url: OpenAIImageUrl {
                                url,
                                _phantom: std::marker::PhantomData,
                            },
                        });
                    }
                    ContentBlock::Media(media) => {
                        if let Some(part) = native_audio_part(media, audio_input) {
                            image_parts.push(part);
                        } else {
                            text_parts.push(Cow::Owned(media.placeholder()));
                        }
                    }
                    _ => {}
                }
            }

            let has_audio = image_parts
                .iter()
                .any(|part| matches!(part, OpenAIContentPart::InputAudio { .. }));
            let text_content = if text_parts.is_empty() {
                if image_parts.is_empty() {
                    Some(OpenAIContent::Text(Cow::Borrowed("")))
                } else {
                    Some(OpenAIContent::Text(Cow::Borrowed(if has_audio {
                        "(see attached media)"
                    } else {
                        "(see attached image)"
                    })))
                }
            } else {
                Some(OpenAIContent::Text(Cow::Owned(text_parts.join("\n"))))
            };

            if !image_parts.is_empty() {
                tool_images.push(OpenAIContentPart::Text {
                    text: Cow::Owned(format!(
                        "{} from {} (tool call {}):",
                        if has_audio { "Attachments" } else { "Images" },
                        result.tool_name,
                        result.tool_call_id
                    )),
                });
                tool_images.extend(image_parts);
            }
            OpenAIMessage {
                role: Cow::Borrowed("tool"),
                content: text_content,
                tool_calls: None,
                tool_call_id: Some(&result.tool_call_id),
                reasoning_content: None,
                reasoning_details: None,
            }
        }
    }
}

fn append_tool_result_attachments<'a>(
    messages: &mut Vec<OpenAIMessage<'a>>,
    images: &mut Vec<OpenAIContentPart<'a>>,
) {
    if images.is_empty() {
        return;
    }
    let mut parts = Vec::with_capacity(images.len() + 1);
    parts.push(OpenAIContentPart::Text {
        text: Cow::Borrowed(
            if images
                .iter()
                .any(|part| matches!(part, OpenAIContentPart::InputAudio { .. }))
            {
                "Attached media from tool results:"
            } else {
                "Attached image(s) from tool results:"
            },
        ),
    });
    parts.append(images);
    messages.push(OpenAIMessage {
        role: Cow::Borrowed("user"),
        content: Some(OpenAIContent::Parts(parts)),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
        reasoning_details: None,
    });
}

fn convert_user_content(content: &UserContent, audio_input: bool) -> OpenAIContent<'_> {
    match content {
        UserContent::Text(text) => OpenAIContent::Text(Cow::Borrowed(text)),
        UserContent::Blocks(blocks) => {
            let parts: Vec<OpenAIContentPart<'_>> = blocks
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::Text(t) => Some(OpenAIContentPart::Text {
                        text: Cow::Borrowed(&t.text),
                    }),
                    ContentBlock::Image(img) => {
                        // Convert to data URL for OpenAI
                        let url = format!("data:{};base64,{}", img.mime_type, img.data);
                        Some(OpenAIContentPart::ImageUrl {
                            image_url: OpenAIImageUrl {
                                url,
                                _phantom: std::marker::PhantomData,
                            },
                        })
                    }
                    ContentBlock::Media(media) => {
                        Some(native_audio_part(media, audio_input).unwrap_or_else(|| {
                            OpenAIContentPart::Text {
                                text: Cow::Owned(media.placeholder()),
                            }
                        }))
                    }
                    _ => None,
                })
                .collect();
            OpenAIContent::Parts(parts)
        }
    }
}

fn convert_tool_to_openai(tool: &ToolDef) -> OpenAITool<'_> {
    OpenAITool {
        r#type: "function",
        function: OpenAIFunction {
            name: &tool.name,
            description: &tool.description,
            parameters: &tool.parameters,
        },
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::AuthCredential;
    use asupersync::runtime::RuntimeBuilder;
    use futures::{StreamExt, stream};
    use serde::{Deserialize, Serialize};
    use serde_json::{Value, json};
    use std::collections::HashMap;
    use std::io::{Read, Write};

    /// #124: the partial-JSON completer gives snapshot clients live tool-call
    /// arguments. Each accumulated prefix must complete to a valid `Value` that
    /// faithfully reflects the content so far (closing open structure only),
    /// and an un-completable fragment yields `None` (caller keeps last value).
    #[test]
    fn complete_partial_json_streams_tool_call_arguments() {
        // Growing prefixes of `{"path": "src/lib.rs", "content": "hello"}`.
        assert_eq!(complete_partial_json(""), None);
        assert_eq!(complete_partial_json("{"), Some(json!({})));
        assert_eq!(
            complete_partial_json(r#"{"path": "src/li"#),
            Some(json!({"path": "src/li"}))
        );
        assert_eq!(
            complete_partial_json(r#"{"path": "src/lib.rs""#),
            Some(json!({"path": "src/lib.rs"}))
        );
        // Complete member — must be kept, not stripped.
        assert_eq!(
            complete_partial_json(r#"{"path": "src/lib.rs""#),
            Some(json!({"path": "src/lib.rs"}))
        );
        // Trailing comma dropped.
        assert_eq!(
            complete_partial_json(r#"{"path": "src/lib.rs", "#),
            Some(json!({"path": "src/lib.rs"}))
        );
        // Dangling `"key":` (no value yet) dropped; complete member kept.
        assert_eq!(
            complete_partial_json(r#"{"path": "src/lib.rs", "content":"#),
            Some(json!({"path": "src/lib.rs"}))
        );
        // Dangling bare key (no colon yet) dropped.
        assert_eq!(
            complete_partial_json(r#"{"path": "src/lib.rs", "content"#),
            Some(json!({"path": "src/lib.rs"}))
        );
        // Complete document round-trips.
        assert_eq!(
            complete_partial_json(r#"{"path": "src/lib.rs", "content": "hello"}"#),
            Some(json!({"path": "src/lib.rs", "content": "hello"}))
        );
    }

    #[test]
    fn ambiguous_arguments_cannot_replace_the_last_good_preview() {
        for raw in [
            r#"{"text":1,"text":2}"#,
            r#"{"items":[{"text":1,"te\u0078t":2"#,
        ] {
            assert_eq!(complete_partial_json(raw), None);
        }
        assert_eq!(
            complete_partial_json(r#"{"items":[{"text":1},{"text":2"#),
            Some(serde_json::json!({"items": [{"text":1}, {"text":2}]}))
        );
    }

    #[test]
    fn complete_partial_json_handles_arrays_escapes_and_unparseable() {
        // Open array + trailing comma.
        assert_eq!(
            complete_partial_json(r#"{"items": [1, 2, "#),
            Some(json!({"items": [1, 2]}))
        );
        assert_eq!(
            complete_partial_json(r#"{"items": [1, 2"#),
            Some(json!({"items": [1, 2]}))
        );
        // Escaped quote inside an open string is preserved.
        assert_eq!(
            complete_partial_json(r#"{"a": "b\"c"#),
            Some(json!({"a": "b\"c"}))
        );
        // Dangling escape backslash is dropped before closing.
        assert_eq!(
            complete_partial_json(r#"{"a": "bc\"#),
            Some(json!({"a": "bc"}))
        );
        // A partially-typed bare literal can't be closed safely → None.
        assert_eq!(complete_partial_json(r#"{"a": tr"#), None);
    }
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::sync::mpsc;
    use std::time::Duration;

    fn audio_test_rates() -> crate::provider::ModelCost {
        crate::provider::ModelCost {
            input: 2.5,
            output: 10.0,
            cache_read: 0.0,
            cache_write: 0.0,
            audio: Some(crate::provider::AudioModelCost {
                input: Some(32.0),
                output: Some(64.0),
                cache_read: None,
                cache_write: None,
            }),
        }
    }

    fn audio_test_provider() -> OpenAIProvider {
        OpenAIProvider::new("gpt-audio-1.5")
            .with_input_types(&[
                crate::provider::InputType::Text,
                crate::provider::InputType::Audio,
            ])
            .with_model_cost(audio_test_rates())
    }

    fn audio_test_media(data: &str, mime_type: &str) -> ContentBlock {
        ContentBlock::Media(crate::model::MediaContent {
            data: data.to_string(),
            mime_type: mime_type.to_string(),
            name: Some("voice".to_string()),
        })
    }

    fn audio_test_context(blocks: Vec<ContentBlock>) -> Context<'static> {
        Context::owned(
            None,
            vec![Message::User(crate::model::UserMessage {
                content: UserContent::Blocks(blocks),
                timestamp: 0,
            })],
            Vec::new(),
        )
    }

    #[test]
    fn openai_audio_declared_capability_controls_native_parts() {
        let context = audio_test_context(vec![
            ContentBlock::Text(TextContent::new("listen")),
            audio_test_media("YQ", "Audio/X-WAV; codecs=pcm"),
            audio_test_media("Yg==", "audio/mpeg"),
            audio_test_media("Yw==", "audio/flac"),
            audio_test_media("ZA==", "video/mp4"),
        ]);
        let native = audio_test_provider();
        native.validate_audio_context(&context).unwrap();
        let wire = native
            .build_request_json(&context, &StreamOptions::default())
            .unwrap();
        assert_eq!(wire["modalities"], json!(["text"]));
        assert_eq!(
            wire["messages"][0]["content"][1],
            json!({"type":"input_audio", "input_audio":{"data":"YQ==","format":"wav"}})
        );
        assert_eq!(
            wire["messages"][0]["content"][2],
            json!({"type":"input_audio", "input_audio":{"data":"Yg==","format":"mp3"}})
        );
        assert!(
            wire["messages"][0]["content"][3]["text"]
                .as_str()
                .unwrap()
                .contains("media omitted")
        );
        assert!(
            wire["messages"][0]["content"][4]["text"]
                .as_str()
                .unwrap()
                .contains("media omitted")
        );

        let text_only = native.with_input_types(&[crate::provider::InputType::Text]);
        let wire = text_only
            .build_request_json(&context, &StreamOptions::default())
            .unwrap();
        assert!(wire.get("modalities").is_none());
        assert!(!wire.to_string().contains("input_audio"));
        assert!(!wire.to_string().contains("Yg=="));
        assert!(
            matches!(&context.messages[0], Message::User(user) if matches!(&user.content, UserContent::Blocks(blocks) if matches!(&blocks[1], ContentBlock::Media(media) if media.data == "YQ")))
        );
    }

    #[test]
    fn openai_audio_tool_results_follow_all_sibling_tool_replies() {
        let result = |id: &str, data: &str| {
            Message::tool_result(crate::model::ToolResultMessage {
                tool_call_id: id.to_string(),
                tool_name: "read_media".to_string(),
                content: vec![audio_test_media(data, "audio/wav")],
                details: None,
                is_error: false,
                timestamp: 0,
            })
        };
        let context = Context::owned(
            None,
            vec![
                tool_call_message(&["a", "b"]),
                result("a", "YQ=="),
                result("b", "Yg=="),
                Message::User(crate::model::UserMessage {
                    content: UserContent::Text("compare".to_string()),
                    timestamp: 0,
                }),
            ],
            Vec::new(),
        );
        let wire = audio_test_provider()
            .build_request_json(&context, &StreamOptions::default())
            .unwrap();
        let messages = wire["messages"].as_array().unwrap();
        assert_eq!(
            messages
                .iter()
                .map(|message| message["role"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["assistant", "tool", "tool", "user", "user"]
        );
        assert_eq!(messages[1]["tool_call_id"], "a");
        assert_eq!(messages[2]["tool_call_id"], "b");
        let data = messages[3]["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|part| part.pointer("/input_audio/data").and_then(Value::as_str))
            .collect::<Vec<_>>();
        assert_eq!(data, ["YQ==", "Yg=="]);
        assert_eq!(messages[4]["content"], "compare");
    }

    #[test]
    fn openai_audio_rejects_invalid_or_oversized_payloads_before_dispatch() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let provider = audio_test_provider().with_base_url(format!(
            "http://{}/v1/chat/completions",
            listener.local_addr().unwrap()
        ));
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            let options = StreamOptions {
                api_key: Some("fixture-key".to_string()),
                ..Default::default()
            };
            for data in [
                String::new(),
                "not base64!".to_string(),
                "A".repeat(usize::try_from(MAX_AUDIO_BLOCK_BYTES.div_ceil(3) * 4 + 4).unwrap()),
            ] {
                let context = audio_test_context(vec![audio_test_media(&data, "audio/wav")]);
                let error = match provider.stream(&context, &options).await {
                    Ok(_) => panic!("invalid audio reached dispatch"),
                    Err(error) => error,
                };
                assert!(error.to_string().contains("OpenAI audio input"));
            }
            let context = audio_test_context(vec![
                audio_test_media("YQ==", "audio/wav");
                MAX_AUDIO_BLOCKS + 1
            ]);
            assert!(provider.stream(&context, &options).await.is_err());
            let mut unpriced = audio_test_rates();
            unpriced.audio = None;
            let missing_price = audio_test_provider()
                .with_model_cost(unpriced)
                .with_base_url(provider.base_url.clone());
            assert!(
                missing_price
                    .stream(
                        &audio_test_context(vec![audio_test_media("YQ==", "audio/wav")]),
                        &options
                    )
                    .await
                    .is_err()
            );
        });
        assert!(
            // ubs:ignore[rust.security.constant-time-compare] Compare a public I/O error enum to prove that validation prevented network dispatch.
            matches!(listener.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock)
        );
    }

    #[test]
    fn openai_audio_usage_prices_modalities_once() {
        let mut state = StreamState::new(
            SseStream::new(stream::empty()),
            "gpt-audio-1.5".to_string(),
            "openai-completions".to_string(),
            "openai".to_string(),
        );
        state.audio_input_in_request = true;
        state.process_event(r#"{"choices":[],"usage":{"prompt_tokens":1010,"completion_tokens":10,"total_tokens":1020,"prompt_tokens_details":{"audio_tokens":1000,"cached_tokens":0}}}"#).unwrap();
        assert_eq!(state.partial.usage.input, 1010);
        assert_eq!(state.partial.usage.output, 10);
        assert_eq!(state.partial.usage.total_tokens, 1020);
        let rates = audio_test_rates();
        rates.price_usage(&mut state.partial.usage).unwrap();
        let expected = 0.032_125;
        assert!((state.partial.usage.cost.total - expected).abs() < 1e-12);
        rates.price_usage(&mut state.partial.usage).unwrap();
        assert!((state.partial.usage.cost.total - expected).abs() < 1e-12);
        assert!(matches!(
            state.partial.usage.billing,
            Some(BillingUsage::Tokens {
                text: BillingTokenCounts {
                    input: 10,
                    output: 10,
                    ..
                },
                audio: BillingTokenCounts { input: 1000, .. },
                ..
            })
        ));
    }

    #[test]
    fn openai_audio_billing_distinguishes_missing_ambiguous_and_authoritative_zero() {
        for (usage, reported) in [
            (
                json!({"prompt_tokens":100,"completion_tokens":2,"total_tokens":102}),
                None,
            ),
            (
                json!({"prompt_tokens":100,"completion_tokens":2,"total_tokens":102,"prompt_tokens_details":{"audio_tokens":80,"cached_tokens":10}}),
                None,
            ),
            (
                json!({"prompt_tokens":100,"completion_tokens":2,"total_tokens":102,"cost":0}),
                Some(0.0),
            ),
            (
                json!({"prompt_tokens":100,"completion_tokens":2,"total_tokens":102,"cost_in_usd_ticks":0}),
                Some(0.0),
            ),
        ] {
            let usage: OpenAIUsage = serde_json::from_value(usage).unwrap();
            match (usage.billing(true).unwrap(), reported) {
                (BillingUsage::Unavailable { .. }, None) => {}
                (BillingUsage::ReportedTotal { total }, Some(expected)) => {
                    assert_eq!(total, expected);
                }
                other => panic!("unexpected accounting evidence: {other:?}"),
            }
        }
    }

    #[test]
    fn openai_audio_hook_rewrites_cannot_bypass_admission() {
        let response = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"heard\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2,\"prompt_tokens_details\":{\"audio_tokens\":1}}}\n\n",
            "data: [DONE]\n\n",
        );
        for mutation in ["model", "format", "output", "data", "usage"] {
            let (url, captured) = spawn_test_server(200, "text/event-stream", response);
            let provider = audio_test_provider().with_base_url(url);
            let options = StreamOptions {
                api_key: Some("fixture-key".to_string()),
                before_provider_request: Some(crate::provider::BeforeProviderRequestHook::new(
                    move |event| {
                        Box::pin(async move {
                            let mut body = event.payload;
                            match mutation {
                                "model" => body["model"] = json!("unpriced-replacement"),
                                "format" => {
                                    body["messages"][0]["content"][0]["input_audio"]["format"] =
                                        json!("flac");
                                }
                                "output" => body["modalities"] = json!(["audio"]),
                                "data" => {
                                    body["messages"][0]["content"][0]["input_audio"]["data"] =
                                        json!("not base64!");
                                }
                                "usage" => body["stream_options"]["include_usage"] = json!(false),
                                _ => unreachable!(),
                            }
                            Some(body)
                        })
                    },
                )),
                ..Default::default()
            };
            let runtime = RuntimeBuilder::current_thread().build().unwrap();
            runtime.block_on(async {
                let context = audio_test_context(vec![audio_test_media("YQ==", "audio/wav")]);
                let mut stream = provider.stream(&context, &options).await.unwrap();
                while let Some(event) = stream.next().await {
                    event.unwrap();
                }
            });
            let request: Value =
                serde_json::from_str(&captured.recv_timeout(Duration::from_secs(2)).unwrap().body)
                    .unwrap();
            assert_eq!(request["model"], "gpt-audio-1.5", "{mutation}");
            assert_eq!(request["modalities"], json!(["text"]), "{mutation}");
            assert_eq!(
                request["stream_options"]["include_usage"], true,
                "{mutation}"
            );
            assert_eq!(
                request["messages"][0]["content"][0]["input_audio"],
                json!({"data":"YQ==","format":"wav"}),
                "{mutation}"
            );
        }
    }

    #[test]
    fn openai_audio_missing_or_ambiguous_billing_fences_capped_followups() {
        use std::sync::Arc;

        for usage in [
            None,
            Some(json!({"prompt_tokens":100,"completion_tokens":2,"total_tokens":102})),
            Some(
                json!({"prompt_tokens":100,"completion_tokens":2,"total_tokens":102,"prompt_tokens_details":{"audio_tokens":80,"cached_tokens":10}}),
            ),
        ] {
            let mut terminal =
                json!({"choices":[{"delta":{"content":"heard"},"finish_reason":"stop"}]});
            if let Some(usage) = usage {
                terminal["usage"] = usage;
            }
            let response = format!("data: {terminal}\n\ndata: [DONE]\n\n");
            let (url, captured) = spawn_test_server(200, "text/event-stream", &response);
            let budget = crate::cost::CostBudget::new(None, Some(1.0), 0.0).unwrap();
            let provider = crate::provider::guard_with_cost_budget(
                Arc::new(audio_test_provider().with_base_url(url)),
                budget.clone(),
            );
            let runtime = RuntimeBuilder::current_thread().build().unwrap();
            runtime.block_on(async {
                let context = audio_test_context(vec![audio_test_media("YQ==", "audio/wav")]);
                let options = StreamOptions {
                    api_key: Some("fixture-key".to_string()),
                    ..Default::default()
                };
                let mut stream = provider.stream(&context, &options).await.unwrap();
                let mut rejected = false;
                while let Some(event) = stream.next().await {
                    if let Err(error) = event {
                        assert!(
                            error.to_string().contains("account")
                                || error.to_string().contains("billing")
                        );
                        rejected = true;
                    }
                }
                assert!(rejected, "capped audio requires usable billing evidence");
                assert!(provider.stream(&context, &options).await.is_err());
            });
            assert!(captured.recv_timeout(Duration::from_secs(2)).is_ok());
            assert!(budget.admit().is_err());
            assert_eq!(
                budget.spent(),
                0.0,
                "missing accounting must not fabricate a dollar charge"
            );
        }
    }

    #[test]
    fn xai_trailing_tick_bills_settle_once_and_enforce_the_shared_cap() {
        use std::sync::Arc;

        for (ticks, expected) in [
            (0_u64, 0.0),
            (2_500_000_000_u64, 0.25),
            (12_500_000_000_u64, 1.25),
        ] {
            let first = json!({"choices":[{"delta":{"content":"Answer"},"finish_reason":null}],
                "usage":{"prompt_tokens":1_000_000,"completion_tokens":0,
                    "total_tokens":1_000_000,"cost":0.5}});
            let stop = json!({"choices":[{"delta":{},"finish_reason":"stop"}]});
            let billed = json!({"choices":[],"usage":{"prompt_tokens":1_000_000,
                "completion_tokens":1,"total_tokens":1_000_001,"cost_in_usd_ticks":ticks}});
            let response =
                format!("data: {first}\n\ndata: {stop}\n\ndata: {billed}\n\ndata: [DONE]\n\n");
            let (url, captured) = spawn_test_server(200, "text/event-stream", &response);
            let budget = crate::cost::CostBudget::new(None, Some(1.0), 0.0).unwrap();
            let provider = crate::provider::guard_with_cost_budget(
                Arc::new(
                    OpenAIProvider::new("grok-fixture")
                        .with_provider_name("xai")
                        .with_base_url(url)
                        .with_model_cost(crate::provider::ModelCost {
                            input: 2.0,
                            ..Default::default()
                        }),
                ),
                budget.clone(),
            );
            let runtime = RuntimeBuilder::current_thread().build().unwrap();
            runtime.block_on(async {
                let context = Context::default();
                let options = StreamOptions {
                    api_key: Some("fixture-key".to_string()),
                    ..Default::default()
                };
                let mut stream = provider.stream(&context, &options).await.unwrap();
                let mut completed = false;
                let mut saw_partial = false;
                while let Some(event) = stream.next().await {
                    match event.unwrap() {
                        StreamEvent::TextDelta { .. } => {
                            assert_eq!(budget.snapshot().pending, 0.5);
                            saw_partial = true;
                        }
                        StreamEvent::Done { message, .. } => {
                            assert_eq!(message.usage.cost.total, expected);
                            assert!(message.usage.has_explicit_billing());
                            assert_eq!(message.provider, "xai");
                            completed = true;
                        }
                        _ => {}
                    }
                }
                assert!(saw_partial && completed);
                drop(stream);
                assert_eq!(budget.spent(), expected);
                assert_eq!(budget.snapshot().pending, 0.0);
                if expected >= 1.0 {
                    assert!(matches!(
                        provider.stream(&context, &options).await,
                        Err(Error::CostCap { .. })
                    ));
                } else {
                    budget.admit().unwrap();
                }
            });
            let request = captured.recv_timeout(Duration::from_secs(2)).unwrap();
            let body: Value =
                serde_json::from_str(&request.body).expect("valid fixture request JSON");
            assert_eq!(body["stream_options"]["include_usage"], true);
        }
    }

    #[test]
    fn xai_terminal_zero_ticks_survive_drop_before_public_done() {
        use std::sync::Arc;

        let response = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Answer\"},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":0,\"total_tokens\":1,\"cost\":0.5}}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2,\"cost_in_usd_ticks\":0}}\n\n",
            "data: [DONE]\n\n",
        );
        let (url, captured) = spawn_test_server(200, "text/event-stream", response);
        let budget = crate::cost::CostBudget::new(None, Some(0.4), 0.0).unwrap();
        let provider = crate::provider::guard_with_cost_budget(
            Arc::new(
                OpenAIProvider::new("grok-fixture")
                    .with_provider_name("xai")
                    .with_base_url(url),
            ),
            budget.clone(),
        );
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            let context = Context::default();
            let options = StreamOptions {
                api_key: Some("fixture-key".to_string()),
                ..Default::default()
            };
            let mut stream = provider.stream(&context, &options).await.unwrap();
            let mut saw_partial = false;
            let mut saw_final_content = false;
            while let Some(event) = stream.next().await {
                match event.unwrap() {
                    StreamEvent::TextDelta { .. } => {
                        assert_eq!(budget.snapshot().pending, 0.5);
                        saw_partial = true;
                    }
                    StreamEvent::TextEnd { .. } => {
                        saw_final_content = true;
                        break;
                    }
                    _ => {}
                }
            }
            assert!(saw_partial && saw_final_content);
            drop(stream);
            assert_eq!(budget.spent(), 0.0);
            assert_eq!(budget.snapshot().pending, 0.0);
            budget.admit().unwrap();
        });
        captured.recv_timeout(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn malformed_or_conflicting_chat_bills_quarantine_without_losing_partial_spend() {
        use std::sync::Arc;

        for fields in [
            json!({"cost_in_usd_ticks": null}),
            json!({"cost_in_usd_ticks": -1}),
            json!({"cost_in_usd_ticks": 0.5}),
            json!({"cost_in_usd_ticks": "0"}),
            json!({"cost_in_usd_ticks": {"total":0}}),
            json!({"cost": 0, "cost_in_usd_ticks": 1}),
            json!({"cost": null, "cost_in_usd_ticks": 0}),
            json!({"cost": "0", "cost_in_usd_ticks": 0}),
            json!({"cost": 0, "cost_in_usd_ticks": null}),
        ] {
            let first = json!({"choices":[{"delta":{"content":"Partial"},"finish_reason":null}],
                "usage":{"prompt_tokens":1,"completion_tokens":0,"total_tokens":1,"cost":0.5}});
            let mut usage = json!({"prompt_tokens":1,"completion_tokens":1,"total_tokens":2});
            usage
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            let invalid = json!({"choices":[],"usage":usage});
            let response = format!("data: {first}\n\ndata: {invalid}\n\ndata: [DONE]\n\n");
            let (url, captured) = spawn_test_server(200, "text/event-stream", &response);
            let budget = crate::cost::CostBudget::new(None, Some(1.0), 0.0).unwrap();
            let provider = crate::provider::guard_with_cost_budget(
                Arc::new(
                    OpenAIProvider::new("grok-fixture")
                        .with_provider_name("xai")
                        .with_base_url(url),
                ),
                budget.clone(),
            );
            let runtime = RuntimeBuilder::current_thread().build().unwrap();
            runtime.block_on(async {
                let context = Context::default();
                let options = StreamOptions {
                    api_key: Some("fixture-key".to_string()),
                    ..Default::default()
                };
                let mut stream = provider.stream(&context, &options).await.unwrap();
                let mut rejected = false;
                while let Some(event) = stream.next().await {
                    if let Err(error) = event {
                        assert!(error.to_string().contains("cost accounting"), "{error}");
                        rejected = true;
                    }
                }
                assert!(rejected, "invalid billing was ignored: {fields}");
                drop(stream);
                assert_eq!(budget.spent(), 0.5);
                assert_eq!(budget.snapshot().pending, 0.0);
                assert!(matches!(
                    provider.stream(&context, &options).await,
                    Err(Error::Session(_))
                ));
            });
            captured.recv_timeout(Duration::from_secs(2)).unwrap();
        }
    }

    #[test]
    fn openai_audio_final_zero_bill_replaces_partial_before_done_is_consumed() {
        use std::sync::Arc;

        let response = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"heard\"},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":0,\"total_tokens\":1000,\"prompt_tokens_details\":{\"audio_tokens\":1000}}}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":1,\"total_tokens\":1001,\"cost\":0}}\n\n",
            "data: [DONE]\n\n",
        );
        let (url, captured) = spawn_test_server(200, "text/event-stream", response);
        let budget = crate::cost::CostBudget::new(None, Some(0.1), 0.0).unwrap();
        let provider = crate::provider::guard_with_cost_budget(
            Arc::new(audio_test_provider().with_base_url(url)),
            budget.clone(),
        );
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            let context = audio_test_context(vec![audio_test_media("YQ==", "audio/wav")]);
            let options = StreamOptions {
                api_key: Some("fixture-key".to_string()),
                ..Default::default()
            };
            let mut stream = provider.stream(&context, &options).await.unwrap();
            let mut saw_partial = false;
            let mut saw_final_content = false;
            while let Some(event) = stream.next().await {
                match event.unwrap() {
                    StreamEvent::TextDelta { .. } => {
                        assert!((budget.snapshot().pending - 0.032).abs() < 1e-12);
                        saw_partial = true;
                    }
                    StreamEvent::TextEnd { .. } => {
                        saw_final_content = true;
                        break;
                    }
                    _ => {}
                }
            }
            assert!(saw_partial && saw_final_content);
            drop(stream);
            assert_eq!(budget.spent(), 0.0);
            assert_eq!(budget.snapshot().pending, 0.0);
            budget.admit().unwrap();
        });
        assert!(captured.recv_timeout(Duration::from_secs(2)).is_ok());
    }

    #[test]
    fn native_audio_replays_from_saved_session_and_enforces_cost_cap() {
        use base64::Engine as _;

        let directory = tempfile::tempdir().unwrap();
        // A PCM WAV large enough to exercise the actual attachment sidecar.
        let pcm = vec![0_u8; 96_000];
        let mut wav = Vec::with_capacity(pcm.len() + 44);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&u32::try_from(pcm.len() + 36).unwrap().to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&16_000_u32.to_le_bytes());
        wav.extend_from_slice(&32_000_u32.to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&u32::try_from(pcm.len()).unwrap().to_le_bytes());
        wav.extend_from_slice(&pcm);
        let data = base64::engine::general_purpose::STANDARD.encode(&wav);
        let response = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"heard fixture\"},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1010,\"completion_tokens\":10,\"total_tokens\":1020,\"prompt_tokens_details\":{\"audio_tokens\":1000,\"cached_tokens\":0}}}\n\n",
            "data: [DONE]\n\n",
        );
        let (url, captured) = spawn_test_server(200, "text/event-stream", response);
        let mut entry = crate::models::ad_hoc_model_entry("openai", "gpt-audio-1.5").unwrap();
        entry.model.api = "openai-completions".to_string();
        entry.model.base_url = url;
        entry.model.input = vec![
            crate::provider::InputType::Text,
            crate::provider::InputType::Audio,
        ];
        entry.model.cost = audio_test_rates();
        let budget = crate::cost::CostBudget::new(None, Some(0.02), 0.0).unwrap();
        let provider = crate::provider::guard_with_cost_budget(
            crate::providers::create_provider(&entry, None).unwrap(),
            budget.clone(),
        );
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            let mut stored =
                crate::session::Session::create_with_dir(Some(directory.path().join("sessions")));
            stored.header.cwd = directory.path().display().to_string();
            stored.append_model_message(Message::User(crate::model::UserMessage {
                content: UserContent::Blocks(vec![audio_test_media(&data, "audio/wav")]),
                timestamp: 0,
            }));
            stored.save().await.unwrap();
            let path = stored.path.clone().unwrap();
            assert!(std::fs::read_to_string(&path).unwrap().contains("$piBlob"));
            let mut replayed = crate::session::Session::open(path.to_str().unwrap())
                .await
                .unwrap();
            let context = Context::owned(None, replayed.to_messages(), Vec::new());
            let options = StreamOptions {
                api_key: Some("fixture-key".to_string()),
                ..Default::default()
            };
            let mut events = provider.stream(&context, &options).await.unwrap();
            let mut completed = None;
            while let Some(event) = events.next().await {
                if let StreamEvent::Done { message, .. } = event.unwrap() {
                    completed = Some(message);
                }
            }
            let message = completed.expect("complete native audio reply");
            assert!((message.usage.cost.total - 0.032_125).abs() < 1e-12);
            assert!((budget.spent() - 0.032_125).abs() < 1e-12);
            assert!(matches!(
                provider.stream(&context, &options).await,
                Err(Error::CostCap { .. })
            ));

            replayed.append_model_message(Message::assistant(message));
            replayed.save().await.unwrap();
            let restored = crate::session::Session::open(path.to_str().unwrap())
                .await
                .unwrap();
            let restored_budget = budget.for_replacement(&restored, false).unwrap();
            assert!(matches!(
                restored_budget.admit(),
                Err(Error::CostCap { .. })
            ));
            let assistant = restored
                .to_messages()
                .into_iter()
                .find_map(|message| match message {
                    Message::Assistant(message) => Some(message),
                    _ => None,
                })
                .unwrap();
            assert!(assistant.usage.has_explicit_billing());
        });
        let request: Value =
            serde_json::from_str(&captured.recv_timeout(Duration::from_secs(2)).unwrap().body)
                .unwrap();
        assert_eq!(
            request["messages"][0]["content"][0]["input_audio"]["format"],
            "wav"
        );
        assert_eq!(
            request["messages"][0]["content"][0]["input_audio"]["data"],
            data
        );
        assert_eq!(request["stream_options"]["include_usage"], true);
        assert_eq!(request["modalities"], json!(["text"]));
    }

    #[test]
    fn openai_audio_final_billing_remains_open_for_trailing_usage() {
        use std::sync::Arc;

        let response = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"heard\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":0,\"total_tokens\":1000,\"cost\":0}}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":2000,\"completion_tokens\":0,\"total_tokens\":2000,\"prompt_tokens_details\":{\"audio_tokens\":2000}}}\n\n",
            "data: [DONE]\n\n",
        );
        let (url, captured) = spawn_test_server(200, "text/event-stream", response);
        let budget = crate::cost::CostBudget::new(None, Some(0.1), 0.0).unwrap();
        let provider = crate::provider::guard_with_cost_budget(
            Arc::new(audio_test_provider().with_base_url(url)),
            budget.clone(),
        );
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            let context = audio_test_context(vec![audio_test_media("YQ==", "audio/wav")]);
            let options = StreamOptions {
                api_key: Some("fixture-key".to_string()),
                ..Default::default()
            };
            let mut stream = provider.stream(&context, &options).await.unwrap();
            let mut completed = false;
            while let Some(event) = stream.next().await {
                if let StreamEvent::Done { message, .. } = event.unwrap() {
                    assert!((message.usage.cost.total - 0.064).abs() < 1e-12);
                    completed = true;
                }
            }
            assert!(completed);
        });
        assert!((budget.spent() - 0.064).abs() < 1e-12);
        assert!(captured.recv_timeout(Duration::from_secs(2)).is_ok());
    }

    /// Unsupported media remains an explicit notice on both user content and
    /// tool results, without disclosing its payload to an incompatible model.
    #[test]
    fn test_convert_media_block_degrades_to_placeholder() {
        let media = crate::model::MediaContent {
            data: "AAAA".to_string(),
            mime_type: "video/mp4".to_string(),
            name: Some("clip.mp4".to_string()),
        };
        let content = UserContent::Blocks(vec![
            ContentBlock::Text(TextContent::new("look")),
            ContentBlock::Media(media.clone()),
        ]);
        let wire = serde_json::to_value(convert_user_content(&content, false)).expect("serialize");
        assert_eq!(
            wire,
            json!([
                { "type": "text", "text": "look" },
                { "type": "text", "text": "[media omitted: clip.mp4, video/mp4, 3 B]" },
            ])
        );
        assert!(!wire.to_string().contains("AAAA"));

        let result = Message::tool_result(crate::model::ToolResultMessage {
            tool_call_id: "call_media".to_string(),
            tool_name: "read_media".to_string(),
            content: vec![
                ContentBlock::Text(TextContent::new("Read media file clip.mp4")),
                ContentBlock::Media(media),
            ],
            details: None,
            is_error: false,
            timestamp: 0,
        });
        let mut tool_images = Vec::new();
        let message = convert_message_to_openai(&result, &mut tool_images, false);
        assert!(tool_images.is_empty(), "no trailing image turn for media");
        let wire = serde_json::to_value(&message).expect("serialize");
        assert_eq!(wire["role"], "tool");
        assert_eq!(
            wire["content"],
            "Read media file clip.mp4\n[media omitted: clip.mp4, video/mp4, 3 B]"
        );
    }

    #[test]
    fn test_convert_user_text_message() {
        let message = Message::User(crate::model::UserMessage {
            content: UserContent::Text("Hello".to_string()),
            timestamp: 0,
        });

        let mut tool_images = Vec::new();
        let converted = convert_message_to_openai(&message, &mut tool_images, false);
        assert_eq!(converted.role, "user");
        assert!(tool_images.is_empty());
    }

    fn tool_call_message(ids: &[&str]) -> Message {
        Message::assistant(AssistantMessage {
            content: ids
                .iter()
                .map(|id| {
                    ContentBlock::ToolCall(ToolCall {
                        id: (*id).to_string(),
                        name: "read".to_string(),
                        arguments: json!({"path": id}),
                        thought_signature: None,
                    })
                })
                .collect(),
            stop_reason: StopReason::ToolUse,
            ..AssistantMessage::default()
        })
    }

    fn image_block(data: &str, mime_type: &str) -> ContentBlock {
        ContentBlock::Image(crate::model::ImageContent {
            data: data.to_string(),
            mime_type: mime_type.to_string(),
        })
    }

    fn tool_result_message(id: &str, content: Vec<ContentBlock>) -> Message {
        Message::tool_result(crate::model::ToolResultMessage {
            tool_call_id: id.to_string(),
            tool_name: "read".to_string(),
            content,
            details: None,
            is_error: false,
            timestamp: 0,
        })
    }

    fn request_messages(messages: Vec<Message>) -> Value {
        let provider = OpenAIProvider::new("gpt-4o");
        let context = Context {
            system_prompt: None,
            messages: messages.into(),
            tools: Vec::new().into(),
        };
        let options = StreamOptions::default();
        let request = provider.build_request(&context, &options);
        serde_json::to_value(request).expect("serialize request")["messages"].clone()
    }

    #[test]
    fn parallel_tool_results_precede_one_ordered_image_bundle() {
        let wire = request_messages(vec![
            tool_call_message(&["call_a", "call_b", "call_c", "call_empty"]),
            tool_result_message(
                "call_a",
                vec![
                    ContentBlock::Text(TextContent::new("first result")),
                    image_block("AQ==", "image/png"),
                    image_block("Ag==", "image/jpeg"),
                ],
            ),
            tool_result_message(
                "call_b",
                vec![ContentBlock::Text(TextContent::new("text-only result"))],
            ),
            tool_result_message("call_c", vec![image_block("Aw==", "image/webp")]),
            tool_result_message("call_empty", Vec::new()),
        ]);
        let messages = wire.as_array().expect("messages");
        assert_eq!(
            messages
                .iter()
                .map(|m| m["role"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["assistant", "tool", "tool", "tool", "tool", "user"]
        );
        for (index, id) in ["call_a", "call_b", "call_c", "call_empty"]
            .iter()
            .enumerate()
        {
            assert_eq!(messages[0]["tool_calls"][index]["id"], *id);
            assert_eq!(messages[index + 1]["tool_call_id"], *id);
        }
        assert_eq!(messages[1]["content"], "first result");
        assert_eq!(messages[2]["content"], "text-only result");
        assert_eq!(messages[3]["content"], "(see attached image)");
        assert_eq!(messages[4]["content"], "");
        assert_eq!(
            messages[5]["content"],
            json!([
                {"type": "text", "text": "Attached image(s) from tool results:"},
                {"type": "text", "text": "Images from read (tool call call_a):"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQ=="}},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,Ag=="}},
                {"type": "text", "text": "Images from read (tool call call_c):"},
                {"type": "image_url", "image_url": {"url": "data:image/webp;base64,Aw=="}}
            ])
        );
    }

    #[test]
    fn tool_image_bundles_stay_with_their_run_and_preserve_user_images() {
        let wire = request_messages(vec![
            Message::User(crate::model::UserMessage {
                content: UserContent::Blocks(vec![image_block("AQ==", "image/png")]),
                timestamp: 0,
            }),
            tool_call_message(&["call_a"]),
            tool_result_message("call_a", vec![image_block("Ag==", "image/jpeg")]),
            tool_call_message(&["call_b"]),
            tool_result_message("call_b", vec![image_block("Aw==", "image/webp")]),
            Message::User(crate::model::UserMessage {
                content: UserContent::Blocks(vec![image_block("BA==", "image/png")]),
                timestamp: 0,
            }),
        ]);
        let messages = wire.as_array().expect("messages");
        assert_eq!(
            messages
                .iter()
                .map(|m| m["role"].as_str().unwrap())
                .collect::<Vec<_>>(),
            [
                "user",
                "assistant",
                "tool",
                "user",
                "assistant",
                "tool",
                "user",
                "user"
            ]
        );
        for (message_index, part_index, expected) in [
            (0, 0, "data:image/png;base64,AQ=="),
            (3, 2, "data:image/jpeg;base64,Ag=="),
            (6, 2, "data:image/webp;base64,Aw=="),
            (7, 0, "data:image/png;base64,BA=="),
        ] {
            assert_eq!(
                messages[message_index]["content"][part_index]["image_url"]["url"],
                expected
            );
        }
        assert_eq!(messages[3]["content"].as_array().unwrap().len(), 3);
        assert_eq!(messages[6]["content"].as_array().unwrap().len(), 3);
        assert_eq!(
            messages[3]["content"][1]["text"],
            "Images from read (tool call call_a):"
        );
        assert_eq!(
            messages[6]["content"][1]["text"],
            "Images from read (tool call call_b):"
        );
    }

    #[test]
    fn text_and_media_tool_results_do_not_add_an_image_turn() {
        let wire = request_messages(vec![
            tool_call_message(&["call_text", "call_media", "call_empty"]),
            tool_result_message(
                "call_text",
                vec![ContentBlock::Text(TextContent::new("plain result"))],
            ),
            tool_result_message(
                "call_media",
                vec![ContentBlock::Media(crate::model::MediaContent {
                    data: "AAAA".to_string(),
                    mime_type: "video/mp4".to_string(),
                    name: Some("clip.mp4".to_string()),
                })],
            ),
            tool_result_message("call_empty", Vec::new()),
        ]);
        let messages = wire.as_array().expect("messages");
        assert_eq!(
            messages
                .iter()
                .map(|m| m["role"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["assistant", "tool", "tool", "tool"]
        );
        assert_eq!(messages[1]["content"], "plain result");
        assert_eq!(
            messages[2]["content"],
            "[media omitted: clip.mp4, video/mp4, 3 B]"
        );
        assert_eq!(messages[3]["content"], "");
        assert!(!wire.to_string().contains("AAAA"));
    }

    #[test]
    fn test_tool_conversion() {
        let tool = ToolDef {
            name: "test_tool".to_string(),
            description: "A test tool".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "arg": {"type": "string"}
                }
            }),
        };

        let converted = convert_tool_to_openai(&tool);
        assert_eq!(converted.r#type, "function");
        assert_eq!(converted.function.name, "test_tool");
        assert_eq!(converted.function.description, "A test tool");
        assert_eq!(
            converted.function.parameters,
            &serde_json::json!({
                "type": "object",
                "properties": {
                    "arg": {"type": "string"}
                }
            })
        );
    }

    #[test]
    fn test_provider_info() {
        let provider = OpenAIProvider::new("gpt-4o");
        assert_eq!(provider.name(), "openai");
        assert_eq!(provider.api(), "openai-completions");
    }

    #[test]
    fn test_build_request_prompt_cache_key_serialize_and_omit() {
        let provider = OpenAIProvider::new("gpt-4o");
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("Ping".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::new().into(),
        };

        // Set → serialized verbatim (gh #188).
        let options = StreamOptions {
            prompt_cache_key: Some("sess-123".to_string()),
            ..Default::default()
        };
        let value = serde_json::to_value(provider.build_request(&context, &options))
            .expect("serialize request");
        assert_eq!(value["prompt_cache_key"], "sess-123");

        // Unset → field absent, wire format byte-identical to before.
        let value =
            serde_json::to_value(provider.build_request(&context, &StreamOptions::default()))
                .expect("serialize request");
        assert!(value.get("prompt_cache_key").is_none());
    }

    #[test]
    fn test_build_request_service_tier_only_for_backends_that_honor_it() {
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("Ping".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::new().into(),
        };
        let fast = StreamOptions {
            service_tier: Some("priority".to_string()),
            ..Default::default()
        };
        let tier_for = |provider: OpenAIProvider, options: &StreamOptions| {
            serde_json::to_value(provider.build_request(&context, options))
                .expect("serialize request")
                .get("service_tier")
                .cloned()
        };

        assert_eq!(
            tier_for(OpenAIProvider::new("gpt-5"), &fast),
            Some(json!("priority"))
        );
        assert_eq!(
            tier_for(
                OpenAIProvider::new("x").with_provider_name("openrouter"),
                &fast
            ),
            Some(json!("priority"))
        );
        // OpenAI-compatible backends that never documented the field don't
        // get it: many reject unknown parameters with a 400.
        assert_eq!(
            tier_for(OpenAIProvider::new("x").with_provider_name("groq"), &fast),
            None
        );
        // `auto` is OpenAI's default, and OpenRouter forwards no `default`.
        let auto = StreamOptions {
            service_tier: Some("auto".to_string()),
            ..Default::default()
        };
        assert_eq!(tier_for(OpenAIProvider::new("gpt-5"), &auto), None);
        let default = StreamOptions {
            service_tier: Some("default".to_string()),
            ..Default::default()
        };
        assert_eq!(
            tier_for(
                OpenAIProvider::new("x").with_provider_name("openrouter"),
                &default
            ),
            None
        );
        assert_eq!(
            tier_for(OpenAIProvider::new("gpt-5"), &StreamOptions::default()),
            None
        );
    }

    #[test]
    fn test_build_request_includes_system_tools_and_stream_options() {
        let provider = OpenAIProvider::new("gpt-4o");
        let context = Context {
            system_prompt: Some("You are concise.".to_string().into()),
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("Ping".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: vec![ToolDef {
                name: "search".to_string(),
                description: "Search docs".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "q": { "type": "string" }
                    },
                    "required": ["q"]
                }),
            }]
            .into(),
        };
        let options = StreamOptions {
            temperature: Some(0.2),
            max_tokens: Some(123),
            ..Default::default()
        };

        let request = provider.build_request(&context, &options);
        let value = serde_json::to_value(&request).expect("serialize request");
        assert_eq!(value["model"], "gpt-4o");
        assert_eq!(value["messages"][0]["role"], "system");
        assert_eq!(value["messages"][0]["content"], "You are concise.");
        assert_eq!(value["messages"][1]["role"], "user");
        assert_eq!(value["messages"][1]["content"], "Ping");
        let temperature = value["temperature"]
            .as_f64()
            .expect("temperature should serialize as number");
        assert!((temperature - 0.2).abs() < 1e-6);
        assert_eq!(value["max_tokens"], 123);
        assert_eq!(value["stream"], true);
        assert_eq!(value["stream_options"]["include_usage"], true);
        assert_eq!(value["tools"][0]["type"], "function");
        assert_eq!(value["tools"][0]["function"]["name"], "search");
        assert_eq!(value["tools"][0]["function"]["description"], "Search docs");
        assert_eq!(
            value["tools"][0]["function"]["parameters"],
            json!({
                "type": "object",
                "properties": {
                    "q": { "type": "string" }
                },
                "required": ["q"]
            })
        );
    }

    #[test]
    fn deepseek_tool_requests_replay_same_origin_reasoning_exactly() {
        let provider = OpenAIProvider::new("deepseek-reasoner")
            .with_provider_name("deepseek")
            .with_reasoning(true);
        let assistant = AssistantMessage {
            api: "openai-completions".to_string(),
            provider: "deepseek".to_string(),
            model: "deepseek-reasoner".to_string(),
            content: vec![
                ContentBlock::Thinking(ThinkingContent {
                    thinking: " first\n".to_string(),
                    thinking_signature: None,
                }),
                ContentBlock::Text(TextContent::new("visible")),
                ContentBlock::Thinking(ThinkingContent {
                    thinking: "日本語🙂 last ".to_string(),
                    thinking_signature: None,
                }),
            ],
            ..AssistantMessage::default()
        };
        let context = Context {
            system_prompt: None,
            messages: vec![Message::assistant(assistant)].into(),
            tools: vec![ToolDef {
                name: "read".to_string(),
                description: "Read".to_string(),
                parameters: json!({"type":"object"}),
            }]
            .into(),
        };
        let body = serde_json::to_value(provider.build_request(
            &context,
            &StreamOptions {
                thinking_level: Some(ThinkingLevel::High),
                ..Default::default()
            },
        ))
        .unwrap();
        assert_eq!(
            body["messages"][0]["reasoning_content"],
            " first\n日本語🙂 last "
        );
        assert_eq!(body["messages"][0]["content"], "visible");
    }

    #[test]
    fn deepseek_replay_survives_current_thinking_off_but_requires_tools() {
        let provider = OpenAIProvider::new("deepseek-reasoner")
            .with_provider_name("deepseek")
            .with_reasoning(true);
        let message = Message::assistant(AssistantMessage {
            api: "openai-completions".to_string(),
            provider: "deepseek".to_string(),
            model: "deepseek-reasoner".to_string(),
            content: vec![ContentBlock::Thinking(ThinkingContent {
                thinking: "prior".to_string(),
                thinking_signature: None,
            })],
            ..AssistantMessage::default()
        });
        let options = StreamOptions {
            thinking_level: Some(ThinkingLevel::Off),
            ..Default::default()
        };
        let with_tools = Context {
            system_prompt: None,
            messages: vec![message.clone()].into(),
            tools: vec![ToolDef {
                name: "read".to_string(),
                description: "Read".to_string(),
                parameters: json!({"type":"object"}),
            }]
            .into(),
        };
        let body = serde_json::to_value(provider.build_request(&with_tools, &options)).unwrap();
        assert_eq!(body["thinking"]["type"], "disabled");
        assert_eq!(body["messages"][0]["reasoning_content"], "prior");

        let without_tools = Context {
            system_prompt: None,
            messages: vec![message].into(),
            tools: Vec::<ToolDef>::new().into(),
        };
        let body = serde_json::to_value(provider.build_request(&without_tools, &options)).unwrap();
        assert!(body["messages"][0].get("reasoning_content").is_none());
    }

    #[test]
    fn deepseek_replay_never_exports_foreign_or_signed_reasoning() {
        let provider = OpenAIProvider::new("deepseek-reasoner")
            .with_provider_name("deepseek")
            .with_reasoning(true);
        for (source_provider, signature) in [("other-provider", None), ("deepseek", Some("opaque"))]
        {
            let context = Context {
                system_prompt: None,
                messages: vec![Message::assistant(AssistantMessage {
                    api: "openai-completions".to_string(),
                    provider: source_provider.to_string(),
                    model: "deepseek-reasoner".to_string(),
                    content: vec![ContentBlock::Thinking(ThinkingContent {
                        thinking: "private-reasoning".to_string(),
                        thinking_signature: signature.map(str::to_string),
                    })],
                    ..AssistantMessage::default()
                })]
                .into(),
                tools: vec![ToolDef {
                    name: "read".to_string(),
                    description: "Read".to_string(),
                    parameters: json!({"type":"object"}),
                }]
                .into(),
            };
            let body =
                serde_json::to_value(provider.build_request(&context, &StreamOptions::default()))
                    .unwrap();
            assert_eq!(body["messages"][0]["reasoning_content"], "");
            assert!(!body.to_string().contains("private-reasoning"));
            assert!(!body.to_string().contains("opaque"));
        }
    }

    #[test]
    fn morse_tool_result_continuations_replay_reasoning_with_or_without_tools() {
        let model = "moonshotai/kimi-k3.1-pro";
        let provider = OpenAIProvider::new(model)
            .with_provider_name("morse")
            .with_reasoning(true);
        let mut content = ["", " first\n", "", "日本語🙂 last ", ""]
            .into_iter()
            .map(|thinking| {
                ContentBlock::Thinking(ThinkingContent {
                    thinking: thinking.to_string(),
                    thinking_signature: None,
                })
            })
            .collect::<Vec<_>>();
        content.extend([
            ContentBlock::Text(TextContent::new("checking")),
            ContentBlock::ToolCall(ToolCall {
                id: "call-read".to_string(),
                name: "read".to_string(),
                arguments: json!({"path":"README.md"}),
                thought_signature: None,
            }),
        ]);
        let messages = vec![
            Message::User(crate::model::UserMessage {
                content: UserContent::Text("Read the project instructions".to_string()),
                timestamp: 0,
            }),
            Message::assistant(AssistantMessage {
                api: "openai-completions".to_string(),
                provider: "morse".to_string(),
                model: model.to_string(),
                content,
                stop_reason: StopReason::ToolUse,
                ..AssistantMessage::default()
            }),
            tool_result_message(
                "call-read",
                vec![ContentBlock::Text(TextContent::new("read result"))],
            ),
        ];
        for tools in [
            Vec::new(),
            vec![ToolDef {
                name: "read".to_string(),
                description: "Read".to_string(),
                parameters: json!({"type":"object"}),
            }],
        ] {
            let context = Context {
                system_prompt: None,
                messages: messages.clone().into(),
                tools: tools.into(),
            };
            for level in [ThinkingLevel::Off, ThinkingLevel::High] {
                let body = provider
                    .build_request_json(
                        &context,
                        &StreamOptions {
                            thinking_level: Some(level),
                            ..Default::default()
                        },
                    )
                    .expect("Morse continuation");
                assert_eq!(
                    body["messages"][1]["reasoning_content"],
                    " first\n日本語🙂 last "
                );
                assert_eq!(body["messages"][1]["content"], "checking");
                assert_eq!(body["messages"][1]["tool_calls"][0]["id"], "call-read");
                assert_eq!(body["messages"][2]["tool_call_id"], "call-read");
                assert_eq!(body["messages"][2]["content"], "read result");
                assert!(body["messages"][0].get("reasoning_content").is_none());
                assert!(body["messages"][2].get("reasoning_content").is_none());
                assert!(body.get("thinking").is_none());
                assert_eq!(
                    body["reasoning_effort"],
                    if level == ThinkingLevel::Off {
                        "none"
                    } else {
                        "high"
                    }
                );
            }
        }
    }

    #[test]
    fn morse_replay_never_exports_foreign_or_signed_reasoning() {
        let model = "moonshotai/kimi-k3.1-pro";
        // History replay is independent of whether this request can set effort.
        let provider = OpenAIProvider::new(model)
            .with_provider_name("morse")
            .with_reasoning(true)
            .with_compat(Some(CompatConfig {
                supports_reasoning_effort: Some(false),
                ..Default::default()
            }));
        for (api, source_provider, source_model, signature, expected) in [
            ("openai-completions", "morse", model, None, "native-reasoning"),
            ("openai-responses", "morse", model, None, ""),
            ("openai-completions", "other-provider", model, None, ""),
            ("openai-completions", "morse", "other-model", None, ""),
            ("openai-completions", "morse", model, Some("opaque"), ""),
        ] {
            let context = Context {
                system_prompt: None,
                messages: vec![Message::assistant(AssistantMessage {
                    api: api.to_string(),
                    provider: source_provider.to_string(),
                    model: source_model.to_string(),
                    content: vec![ContentBlock::Thinking(ThinkingContent {
                        thinking: "native-reasoning".to_string(),
                        thinking_signature: signature.map(str::to_string),
                    })],
                    ..AssistantMessage::default()
                })]
                .into(),
                tools: Vec::new().into(),
            };
            let body = provider
                .build_request_json(&context, &StreamOptions::default())
                .expect("Morse history request");
            assert_eq!(body["messages"][0]["reasoning_content"], expected);
            assert!(body.get("reasoning_effort").is_none());
            if expected.is_empty() {
                assert!(!body.to_string().contains("native-reasoning"));
            }
            assert!(!body.to_string().contains("opaque"));
        }
    }

    #[test]
    fn unrelated_transports_never_add_unsigned_reasoning_content() {
        // The Morse hostname alone does not opt a custom transport into replay.
        for name in ["openai", "custom", "openrouter"] {
            let provider = OpenAIProvider::new("gpt-test")
                .with_provider_name(name)
                .with_base_url("https://inference.trymorse.ai/v1")
                .with_reasoning(true);
            let context = Context {
                system_prompt: None,
                messages: vec![Message::assistant(AssistantMessage {
                    api: "openai-completions".to_string(),
                    provider: name.to_string(),
                    model: "gpt-test".to_string(),
                    content: vec![ContentBlock::Thinking(ThinkingContent {
                        thinking: "local display thought".to_string(),
                        thinking_signature: None,
                    })],
                    ..AssistantMessage::default()
                })]
                .into(),
                tools: vec![ToolDef {
                    name: "read".to_string(),
                    description: "Read".to_string(),
                    parameters: json!({"type":"object"}),
                }]
                .into(),
            };
            let body = provider
                .build_request_json(&context, &StreamOptions::default())
                .expect("unrelated provider request");
            assert!(body["messages"][0].get("reasoning_content").is_none());
        }
    }

    #[test]
    fn test_build_request_deepseek_forwards_thinking_and_reasoning_effort() {
        // Builds the serialized request body for a given thinking level.
        let body = |provider: &OpenAIProvider, level: crate::model::ThinkingLevel| {
            let context = Context {
                system_prompt: None,
                messages: vec![Message::User(crate::model::UserMessage {
                    content: UserContent::Text("Solve it".to_string()),
                    timestamp: 0,
                })]
                .into(),
                tools: Vec::<ToolDef>::new().into(),
            };
            let options = StreamOptions {
                thinking_level: Some(level),
                ..Default::default()
            };
            serde_json::to_value(provider.build_request(&context, &options))
                .expect("serialize request")
        };

        // Detected via the provider id. `with_reasoning(true)` mirrors the
        // registry wiring for a DeepSeek reasoning model (deepseek-v4-pro).
        let ds = OpenAIProvider::new("deepseek-v4-pro")
            .with_provider_name("deepseek")
            .with_reasoning(true);

        let off = body(&ds, crate::model::ThinkingLevel::Off);
        assert_eq!(off["thinking"]["type"], "disabled");
        assert!(
            off.get("reasoning_effort").is_none(),
            "off must not send reasoning_effort"
        );

        let high = body(&ds, crate::model::ThinkingLevel::High);
        assert_eq!(high["thinking"]["type"], "enabled");
        assert_eq!(high["reasoning_effort"], "high");

        let xhigh = body(&ds, crate::model::ThinkingLevel::XHigh);
        assert_eq!(xhigh["thinking"]["type"], "enabled");
        assert_eq!(xhigh["reasoning_effort"], "max");

        // medium/low/minimal enable thinking but let DeepSeek pick the effort.
        let medium = body(&ds, crate::model::ThinkingLevel::Medium);
        assert_eq!(medium["thinking"]["type"], "enabled");
        assert!(medium.get("reasoning_effort").is_none());

        // Detected via the base URL even when the provider id is generic.
        let ds_by_url = OpenAIProvider::new("deepseek-v4-pro")
            .with_base_url("https://api.deepseek.com/v1/chat/completions".to_string())
            .with_reasoning(true);
        let high_url = body(&ds_by_url, crate::model::ThinkingLevel::High);
        assert_eq!(high_url["thinking"]["type"], "enabled");
        assert_eq!(high_url["reasoning_effort"], "high");
    }

    #[test]
    fn morse_preset_forwards_reasoning_effort_only_for_reasoning_models() {
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("Solve it".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::<ToolDef>::new().into(),
        };
        let request = |provider: &OpenAIProvider, level| {
            serde_json::to_value(provider.build_request(
                &context,
                &StreamOptions {
                    thinking_level: Some(level),
                    ..Default::default()
                },
            ))
            .expect("serialize Morse request")
        };

        let morse = OpenAIProvider::new("moonshotai/kimi-k3.1-pro")
            .with_provider_name("morse")
            .with_base_url("https://inference.trymorse.ai/v1")
            .with_reasoning(true);
        for (level, expected_effort) in [
            (ThinkingLevel::Off, Some("none")),
            (ThinkingLevel::Minimal, Some("minimal")),
            (ThinkingLevel::Low, Some("low")),
            (ThinkingLevel::Medium, Some("medium")),
            (ThinkingLevel::High, Some("high")),
            (ThinkingLevel::XHigh, Some("xhigh")),
            (ThinkingLevel::Max, Some("max")),
        ] {
            let body = request(&morse, level);
            assert_eq!(
                body.get("reasoning_effort")
                    .and_then(serde_json::Value::as_str),
                expected_effort,
                "Morse must use the plain effort field at {level:?}"
            );
            assert!(body.get("thinking").is_none());
            assert!(body.get("reasoning").is_none());
        }

        // Neither the hostname alone nor a provider preset can grant reasoning
        // to an explicitly non-reasoning model.
        let unrelated = OpenAIProvider::new("some-model")
            .with_provider_name("custom")
            .with_base_url("https://inference.trymorse.ai/v1")
            .with_reasoning(true);
        assert!(
            request(&unrelated, ThinkingLevel::High)
                .get("reasoning_effort")
                .is_none()
        );
        let not_reasoning = OpenAIProvider::new("some-model")
            .with_provider_name("morse")
            .with_reasoning(false);
        assert!(
            request(&not_reasoning, ThinkingLevel::High)
                .get("reasoning_effort")
                .is_none()
        );

        // A configured provider/model capability opt-out wins over the preset.
        let disabled = morse.with_compat(Some(CompatConfig {
            supports_reasoning_effort: Some(false),
            ..Default::default()
        }));
        assert!(
            request(&disabled, ThinkingLevel::High)
                .get("reasoning_effort")
                .is_none()
        );
    }

    #[test]
    fn morse_off_effort_respects_explicit_compat_overrides() {
        for (mapped, enabled, expected) in [
            (None, None, None),
            (Some("low"), None, Some("low")),
            (Some("none"), None, Some("none")),
            (Some("none"), Some(false), None),
        ] {
            let provider = OpenAIProvider::new("moonshotai/kimi-k3.1-pro")
                .with_provider_name("morse")
                .with_reasoning(true)
                .with_compat(Some(CompatConfig {
                    supports_reasoning_effort: enabled,
                    thinking_level_map: Some(HashMap::from([(
                        "off".to_string(),
                        mapped.map(str::to_string),
                    )])),
                    ..Default::default()
                }));
            let body = openrouter_body(&provider, ThinkingLevel::Off);
            assert_eq!(
                body.get("reasoning_effort")
                    .and_then(serde_json::Value::as_str),
                expected
            );
            assert!(body.get("thinking").is_none());
            assert!(body.get("reasoning").is_none());
        }
    }

    #[test]
    fn test_build_request_compat_thinking_format_deepseek_custom_provider() {
        // gh #166: a custom openai-completions provider (non-deepseek id, non
        // deepseek.com URL) that declares `compat.thinkingFormat: "deepseek"`
        // must get the full DeepSeek mapping — identical to native detection.
        let body = |provider: &OpenAIProvider, level: crate::model::ThinkingLevel| {
            let context = Context {
                system_prompt: None,
                messages: vec![Message::User(crate::model::UserMessage {
                    content: UserContent::Text("Solve it".to_string()),
                    timestamp: 0,
                })]
                .into(),
                tools: Vec::<ToolDef>::new().into(),
            };
            let options = StreamOptions {
                thinking_level: Some(level),
                ..Default::default()
            };
            serde_json::to_value(provider.build_request(&context, &options))
                .expect("serialize request")
        };

        let custom = OpenAIProvider::new("deepseek-v4-flash")
            .with_provider_name("opencode-go")
            .with_base_url("https://opencode.ai/zen/go/v1".to_string())
            .with_reasoning(true)
            .with_compat(Some(CompatConfig {
                thinking_format: Some("deepseek".to_string()),
                ..Default::default()
            }));

        let off = body(&custom, crate::model::ThinkingLevel::Off);
        assert_eq!(off["thinking"]["type"], "disabled");
        assert!(
            off.get("reasoning_effort").is_none(),
            "off must not send reasoning_effort"
        );

        let high = body(&custom, crate::model::ThinkingLevel::High);
        assert_eq!(high["thinking"]["type"], "enabled");
        assert_eq!(high["reasoning_effort"], "high");

        let xhigh = body(&custom, crate::model::ThinkingLevel::XHigh);
        assert_eq!(xhigh["thinking"]["type"], "enabled");
        assert_eq!(xhigh["reasoning_effort"], "max");

        let max = body(&custom, crate::model::ThinkingLevel::Max);
        assert_eq!(max["thinking"]["type"], "enabled");
        assert_eq!(max["reasoning_effort"], "max");

        // The reasoning gate still applies: a non-reasoning model with the
        // same declaration emits neither field.
        let non_reasoning = OpenAIProvider::new("deepseek-v4-flash")
            .with_provider_name("opencode-go")
            .with_base_url("https://opencode.ai/zen/go/v1".to_string())
            .with_reasoning(false)
            .with_compat(Some(CompatConfig {
                thinking_format: Some("deepseek".to_string()),
                ..Default::default()
            }));
        let quiet = body(&non_reasoning, crate::model::ThinkingLevel::High);
        assert!(quiet.get("thinking").is_none());
        assert!(quiet.get("reasoning_effort").is_none());
    }

    #[test]
    fn test_build_request_thinking_level_map_overrides_deepseek_effort() {
        // gh #165/#166 interaction: a catalog `thinkingLevelMap` is
        // authoritative over the DeepSeek dialect's built-in effort
        // vocabulary, matching the anthropic-messages and openai-responses
        // transports. Unmapped levels keep the documented defaults, and `off`
        // never emits an effort even if mapped.
        let provider = OpenAIProvider::new("deepseek-v4-pro")
            .with_provider_name("deepseek")
            .with_base_url("https://api.deepseek.com/v1/chat/completions".to_string())
            .with_reasoning(true)
            .with_compat(Some(CompatConfig {
                thinking_level_map: Some(HashMap::from([
                    ("xhigh".to_string(), Some("high".to_string())),
                    ("medium".to_string(), Some("medium".to_string())),
                    ("off".to_string(), Some("none".to_string())),
                ])),
                ..Default::default()
            }));
        let body = |level: crate::model::ThinkingLevel| {
            let context = Context {
                system_prompt: None,
                messages: vec![Message::User(crate::model::UserMessage {
                    content: UserContent::Text("Solve it".to_string()),
                    timestamp: 0,
                })]
                .into(),
                tools: Vec::<ToolDef>::new().into(),
            };
            let options = StreamOptions {
                thinking_level: Some(level),
                ..Default::default()
            };
            serde_json::to_value(provider.build_request(&context, &options))
                .expect("serialize request")
        };

        let xhigh = body(crate::model::ThinkingLevel::XHigh);
        assert_eq!(xhigh["thinking"]["type"], "enabled");
        assert_eq!(xhigh["reasoning_effort"], "high", "map overrides max");

        let medium = body(crate::model::ThinkingLevel::Medium);
        assert_eq!(
            medium["reasoning_effort"], "medium",
            "map can emit an effort for a level with no default"
        );

        let max = body(crate::model::ThinkingLevel::Max);
        assert_eq!(
            max["reasoning_effort"], "max",
            "unmapped level keeps default"
        );

        let high = body(crate::model::ThinkingLevel::High);
        assert_eq!(high["reasoning_effort"], "high");

        let off = body(crate::model::ThinkingLevel::Off);
        assert_eq!(off["thinking"]["type"], "disabled");
        assert!(
            off.get("reasoning_effort").is_none(),
            "off never emits an effort, mapped or not"
        );
    }

    #[test]
    fn test_build_request_compat_thinking_format_explicit_declaration_wins() {
        // gh #166: an explicit non-deepseek `thinkingFormat` opts a provider
        // out of the DeepSeek dialect even when the id/URL heuristic would
        // have enabled it — the explicit catalog declaration is authoritative.
        let provider = OpenAIProvider::new("deepseek-v4-pro")
            .with_provider_name("deepseek")
            .with_base_url("https://api.deepseek.com/v1/chat/completions".to_string())
            .with_reasoning(true)
            .with_compat(Some(CompatConfig {
                thinking_format: Some("openai".to_string()),
                ..Default::default()
            }));
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("hi".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::<ToolDef>::new().into(),
        };
        let options = StreamOptions {
            thinking_level: Some(crate::model::ThinkingLevel::High),
            ..Default::default()
        };
        let value = serde_json::to_value(provider.build_request(&context, &options))
            .expect("serialize request");
        assert!(value.get("thinking").is_none());
        assert!(value.get("reasoning_effort").is_none());
    }

    #[test]
    fn test_build_request_compat_without_thinking_format_keeps_custom_provider_unchanged() {
        // gh #166: a custom provider whose compat config carries no
        // `thinkingFormat` serializes exactly as before — the heuristic still
        // finds no DeepSeek identity, so no reasoning controls are emitted.
        let provider = OpenAIProvider::new("some-model")
            .with_provider_name("opencode-go")
            .with_base_url("https://opencode.ai/zen/go/v1".to_string())
            .with_reasoning(true)
            .with_compat(Some(CompatConfig::default()));
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("hi".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::<ToolDef>::new().into(),
        };
        let options = StreamOptions {
            thinking_level: Some(crate::model::ThinkingLevel::High),
            ..Default::default()
        };
        let value = serde_json::to_value(provider.build_request(&context, &options))
            .expect("serialize request");
        assert!(value.get("thinking").is_none());
        assert!(value.get("reasoning_effort").is_none());
    }

    #[test]
    fn test_build_request_non_reasoning_deepseek_omits_thinking() {
        // A non-reasoning DeepSeek model (e.g. deepseek-chat) must NOT emit the
        // `thinking` toggle or `reasoning_effort`, even though the provider is
        // deepseek — pre-#113 wire behavior is preserved (gh #114, finding 2).
        let provider = OpenAIProvider::new("deepseek-chat")
            .with_provider_name("deepseek")
            .with_reasoning(false);
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("hi".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::<ToolDef>::new().into(),
        };
        // Even at Off (the default/clamped level) there must be no thinking field.
        let options = StreamOptions {
            thinking_level: Some(crate::model::ThinkingLevel::Off),
            ..Default::default()
        };
        let value = serde_json::to_value(provider.build_request(&context, &options))
            .expect("serialize request");
        assert!(value.get("thinking").is_none());
        assert!(value.get("reasoning_effort").is_none());
    }

    #[test]
    fn test_build_request_deepseek_provider_alias_detected() {
        // The `deep-seek` provider alias canonicalizes to `deepseek`, so the
        // thinking dialect must fire for it too (gh #114, finding 3) — matching
        // `ModelEntry::is_deepseek_reasoning_model`'s `canonical_provider_id` use.
        let provider = OpenAIProvider::new("deepseek-v4-pro")
            .with_provider_name("deep-seek")
            .with_reasoning(true);
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("solve it".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::<ToolDef>::new().into(),
        };
        let options = StreamOptions {
            thinking_level: Some(crate::model::ThinkingLevel::XHigh),
            ..Default::default()
        };
        let value = serde_json::to_value(provider.build_request(&context, &options))
            .expect("serialize request");
        assert_eq!(value["thinking"]["type"], "enabled");
        assert_eq!(value["reasoning_effort"], "max");
    }

    #[test]
    fn test_build_request_non_deepseek_omits_reasoning_controls() {
        let provider = OpenAIProvider::new("gpt-4o");
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("hi".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::<ToolDef>::new().into(),
        };
        let options = StreamOptions {
            thinking_level: Some(crate::model::ThinkingLevel::High),
            ..Default::default()
        };
        let value = serde_json::to_value(provider.build_request(&context, &options))
            .expect("serialize request");
        // A non-DeepSeek openai-completions provider serializes exactly as before:
        // no thinking toggle and no reasoning_effort regardless of thinking level.
        assert!(value.get("thinking").is_none());
        assert!(value.get("reasoning_effort").is_none());
    }

    #[test]
    fn test_stream_accumulates_tool_call_argument_deltas() {
        let events = vec![
            json!({ "choices": [{ "delta": {} }] }),
            json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "id": "call_1",
                            "function": {
                                "name": "search",
                                "arguments": "{\"q\":\"ru"
                            }
                        }]
                    }
                }]
            }),
            json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "function": {
                                "arguments": "st\"}"
                            }
                        }]
                    }
                }]
            }),
            json!({ "choices": [{ "delta": {}, "finish_reason": "tool_calls" }] }),
            Value::String("[DONE]".to_string()),
        ];

        let out = collect_events(&events);
        assert!(
            out.iter()
                .any(|e| matches!(e, StreamEvent::ToolCallStart { .. }))
        );
        assert!(out.iter().any(
            |e| matches!(e, StreamEvent::ToolCallDelta { delta, .. } if delta == "{\"q\":\"ru")
        ));
        assert!(
            out.iter()
                .any(|e| matches!(e, StreamEvent::ToolCallDelta { delta, .. } if delta == "st\"}"))
        );
        let done = out
            .iter()
            .find_map(|event| match event {
                StreamEvent::Done { message, .. } => Some(message),
                _ => None,
            })
            .expect("done event");
        let tool_call = done
            .content
            .iter()
            .find_map(|block| match block {
                ContentBlock::ToolCall(tc) => Some(tc),
                _ => None,
            })
            .expect("assembled tool call content");
        assert_eq!(tool_call.id, "call_1");
        assert_eq!(tool_call.name, "search");
        assert_eq!(tool_call.arguments, json!({ "q": "rust" }));
        assert!(out.iter().any(|e| matches!(
            e,
            StreamEvent::Done {
                reason: StopReason::ToolUse,
                ..
            }
        )));
    }

    #[test]
    fn test_stream_handles_sparse_tool_call_index_without_panic() {
        let events = vec![
            json!({ "choices": [{ "delta": {} }] }),
            json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 2,
                            "id": "call_sparse",
                            "function": {
                                "name": "lookup",
                                "arguments": "{\"q\":\"sparse\"}"
                            }
                        }]
                    }
                }]
            }),
            json!({ "choices": [{ "delta": {}, "finish_reason": "tool_calls" }] }),
            Value::String("[DONE]".to_string()),
        ];

        let out = collect_events(&events);
        let done = out
            .iter()
            .find_map(|event| match event {
                StreamEvent::Done { message, .. } => Some(message),
                _ => None,
            })
            .expect("done event");
        let tool_calls: Vec<&ToolCall> = done
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::ToolCall(tc) => Some(tc),
                _ => None,
            })
            .collect();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].id, "call_sparse");
        assert_eq!(tool_calls[0].name, "lookup");
        assert_eq!(tool_calls[0].arguments, json!({ "q": "sparse" }));
        assert!(
            out.iter()
                .any(|event| matches!(event, StreamEvent::ToolCallStart { .. })),
            "expected tool call start event"
        );
    }

    #[test]
    fn test_stream_maps_finish_reason_error_to_stop_reason_error() {
        let events = vec![
            json!({
                "choices": [{ "delta": {}, "finish_reason": "error" }],
                "error": { "message": "upstream provider timeout" }
            }),
            Value::String("[DONE]".to_string()),
        ];

        let out = collect_events(&events);
        let done = out
            .iter()
            .find_map(|event| match event {
                StreamEvent::Done { reason, message } => Some((reason, message)),
                _ => None,
            })
            .expect("done event");
        assert_eq!(*done.0, StopReason::Error);
        assert_eq!(
            done.1.error_message.as_deref(),
            Some("upstream provider timeout")
        );
    }

    #[test]
    fn test_finish_reason_without_prior_content_emits_start() {
        let events = vec![
            json!({ "choices": [{ "delta": {}, "finish_reason": "stop" }] }),
            Value::String("[DONE]".to_string()),
        ];

        let out = collect_events(&events);

        // Should have: Start, Done
        // First event must be Start (bug would skip this)
        assert!(!out.is_empty(), "expected at least one event");
        assert!(
            matches!(out[0], StreamEvent::Start { .. }),
            "First event should be Start, got {:?}",
            out[0]
        );
    }

    #[test]
    fn test_stream_emits_all_events_in_correct_order() {
        let events = vec![
            json!({ "choices": [{ "delta": { "content": "Hello" } }] }),
            json!({ "choices": [{ "delta": { "content": " world" } }] }),
            json!({ "choices": [{ "delta": {}, "finish_reason": "stop" }] }),
            Value::String("[DONE]".to_string()),
        ];

        let out = collect_events(&events);

        // Verify sequence: Start, TextStart, TextDelta, TextDelta, TextEnd, Done
        assert_eq!(out.len(), 6, "Expected 6 events, got {}", out.len());

        assert!(
            matches!(out[0], StreamEvent::Start { .. }),
            "Event 0 should be Start, got {:?}",
            out[0]
        );

        assert!(
            matches!(
                out[1],
                StreamEvent::TextStart {
                    content_index: 0,
                    ..
                }
            ),
            "Event 1 should be TextStart at index 0, got {:?}",
            out[1]
        );

        assert!(
            matches!(&out[2], StreamEvent::TextDelta { content_index: 0, delta, .. } if delta == "Hello"),
            "Event 2 should be TextDelta 'Hello' at index 0, got {:?}",
            out[2]
        );

        assert!(
            matches!(&out[3], StreamEvent::TextDelta { content_index: 0, delta, .. } if delta == " world"),
            "Event 3 should be TextDelta ' world' at index 0, got {:?}",
            out[3]
        );

        assert!(
            matches!(&out[4], StreamEvent::TextEnd { content_index: 0, content, .. } if content == "Hello world"),
            "Event 4 should be TextEnd 'Hello world' at index 0, got {:?}",
            out[4]
        );

        assert!(
            matches!(
                out[5],
                StreamEvent::Done {
                    reason: StopReason::Stop,
                    ..
                }
            ),
            "Event 5 should be Done with Stop reason, got {:?}",
            out[5]
        );
    }

    /// Serialized request body for one thinking level, as the wire sees it
    /// (routing overrides applied).
    fn openrouter_body(provider: &OpenAIProvider, level: crate::model::ThinkingLevel) -> Value {
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("Solve it".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::<ToolDef>::new().into(),
        };
        let options = StreamOptions {
            thinking_level: Some(level),
            ..Default::default()
        };
        provider
            .build_request_json(&context, &options)
            .expect("serialize request")
    }

    #[test]
    fn explicit_plain_effort_capability_preserves_maps_and_null_tiers() {
        let make = |enabled, reasoning| {
            OpenAIProvider::new("ovh-free/gpt-oss-120b")
                .with_provider_name("freeflow")
                .with_base_url("http://127.0.0.1:28180/v1/chat/completions".to_string())
                .with_reasoning(reasoning)
                .with_compat(Some(CompatConfig {
                    supports_reasoning_effort: enabled,
                    thinking_level_map: Some(HashMap::from([
                        ("xhigh".to_string(), Some("high".to_string())),
                        ("medium".to_string(), None),
                    ])),
                    ..CompatConfig::default()
                }))
        };
        let enabled = make(Some(true), true);
        let mapped = openrouter_body(&enabled, ThinkingLevel::XHigh);
        assert_eq!(mapped["reasoning_effort"], "high");
        assert!(mapped.get("reasoning").is_none());
        assert!(mapped.get("thinking").is_none());
        assert_eq!(
            openrouter_body(&enabled, ThinkingLevel::Low)["reasoning_effort"],
            "low"
        );
        for level in [ThinkingLevel::Off, ThinkingLevel::Medium] {
            let body = openrouter_body(&enabled, level);
            assert!(body.get("reasoning_effort").is_none());
        }
        for provider in [
            make(None, true),
            make(Some(false), true),
            make(Some(true), false),
        ] {
            let body = openrouter_body(&provider, ThinkingLevel::XHigh);
            assert!(body.get("reasoning_effort").is_none());
        }
    }

    #[test]
    fn explicit_null_effort_does_not_fall_back_to_a_vendor_dialect() {
        for format in ["deepseek", "openrouter", "openai"] {
            let provider = OpenAIProvider::new("freeflow-reasoner")
                .with_reasoning(true)
                .with_compat(Some(CompatConfig {
                    supports_reasoning_effort: Some(true),
                    thinking_format: Some(format.to_string()),
                    thinking_level_map: Some(HashMap::from([("max".to_string(), None)])),
                    ..CompatConfig::default()
                }));
            let body = openrouter_body(&provider, ThinkingLevel::Max);
            assert!(body.get("reasoning_effort").is_none(), "{format}: {body}");
            assert!(body.get("reasoning").is_none(), "{format}: {body}");
            assert!(body.get("thinking").is_none(), "{format}: {body}");
        }
    }

    /// gh #220: on the OpenRouter transport a reasoning model's thinking
    /// level goes out as the gateway's normalized `reasoning: {effort}`
    /// object — one fixture per level — and never as a vendor field.
    #[test]
    fn test_build_request_openrouter_reasoning_effort_per_level() {
        use crate::model::ThinkingLevel;
        let provider = OpenAIProvider::new("deepseek/deepseek-v4-pro")
            .with_provider_name("openrouter")
            .with_base_url("https://openrouter.ai/api/v1/chat/completions".to_string())
            .with_reasoning(true);

        let off = openrouter_body(&provider, ThinkingLevel::Off);
        assert!(
            off.get("reasoning").is_none(),
            "unmapped off leaves the model default: {off}"
        );

        for (level, effort) in [
            (ThinkingLevel::Minimal, "minimal"),
            (ThinkingLevel::Low, "low"),
            (ThinkingLevel::Medium, "medium"),
            (ThinkingLevel::High, "high"),
            (ThinkingLevel::XHigh, "xhigh"),
            (ThinkingLevel::Max, "max"),
        ] {
            let body = openrouter_body(&provider, level);
            assert_eq!(
                body["reasoning"],
                json!({ "effort": effort }),
                "level {level}: {body}"
            );
            assert!(
                body.get("reasoning_effort").is_none() && body.get("thinking").is_none(),
                "vendor fields must never be sent through the gateway: {body}"
            );
        }
        // The rest of the OpenRouter shape is unchanged.
        let high = openrouter_body(&provider, ThinkingLevel::High);
        assert_eq!(high["usage"], json!({ "include": true }));
        assert_eq!(high["model"], "deepseek/deepseek-v4-pro");
    }

    /// gh #220: a non-reasoning OpenRouter model never carries a `reasoning`
    /// key, whatever level was requested.
    #[test]
    fn test_build_request_openrouter_non_reasoning_model_has_no_reasoning_key() {
        use crate::model::ThinkingLevel;
        let provider = OpenAIProvider::new("openai/gpt-4o")
            .with_provider_name("openrouter")
            .with_base_url("https://openrouter.ai/api/v1/chat/completions".to_string())
            .with_reasoning(false);
        for level in [ThinkingLevel::Off, ThinkingLevel::High, ThinkingLevel::Max] {
            let body = openrouter_body(&provider, level);
            assert!(body.get("reasoning").is_none(), "{body}");
            assert!(body.get("reasoning_effort").is_none(), "{body}");
            assert!(body.get("thinking").is_none(), "{body}");
        }
    }

    /// gh #220: `thinkingLevelMap` steers the OpenRouter object per level —
    /// an integer becomes `max_tokens` (mutually exclusive with `effort`),
    /// any other string is sent as `effort`, and mapping `off` lets a
    /// model that reasons by default be switched off explicitly.
    #[test]
    fn test_build_request_openrouter_thinking_level_map_budget_and_overrides() {
        use crate::model::ThinkingLevel;
        let provider = OpenAIProvider::new("anthropic/claude-sonnet-4.6")
            .with_provider_name("openrouter")
            .with_base_url("https://openrouter.ai/api/v1/chat/completions".to_string())
            .with_reasoning(true)
            .with_compat(Some(CompatConfig {
                thinking_level_map: Some(HashMap::from([
                    ("high".to_string(), Some("8000".to_string())),
                    ("max".to_string(), Some(" 32000 ".to_string())),
                    ("low".to_string(), Some("minimal".to_string())),
                    ("off".to_string(), Some("none".to_string())),
                    ("medium".to_string(), Some("0".to_string())),
                ])),
                ..Default::default()
            }));

        let high = openrouter_body(&provider, ThinkingLevel::High);
        assert_eq!(high["reasoning"], json!({ "max_tokens": 8000 }), "{high}");
        let max = openrouter_body(&provider, ThinkingLevel::Max);
        assert_eq!(max["reasoning"], json!({ "max_tokens": 32000 }), "{max}");
        let low = openrouter_body(&provider, ThinkingLevel::Low);
        assert_eq!(low["reasoning"], json!({ "effort": "minimal" }), "{low}");
        let off = openrouter_body(&provider, ThinkingLevel::Off);
        assert_eq!(off["reasoning"], json!({ "effort": "none" }), "{off}");
        // A zero budget is not a budget; it is passed through as an effort
        // string so the gateway rejects it loudly instead of us guessing.
        let medium = openrouter_body(&provider, ThinkingLevel::Medium);
        assert_eq!(medium["reasoning"], json!({ "effort": "0" }), "{medium}");
        // Unmapped levels keep the pass-through name.
        let xhigh = openrouter_body(&provider, ThinkingLevel::XHigh);
        assert_eq!(xhigh["reasoning"], json!({ "effort": "xhigh" }), "{xhigh}");
    }

    /// gh #220: `compat.thinkingFormat` selects the dialect explicitly —
    /// `"openrouter"` opts a custom proxy into the normalized object, any
    /// other declared format on the OpenRouter transport opts out, and a
    /// bare `openrouter.ai` base URL is enough to enable it by default.
    #[test]
    fn test_build_request_openrouter_thinking_format_declarations() {
        use crate::model::ThinkingLevel;

        // Custom provider that speaks the OpenRouter dialect by declaration.
        let proxy = OpenAIProvider::new("some/model")
            .with_provider_name("my-gateway")
            .with_base_url("https://gateway.example.com/v1/chat/completions".to_string())
            .with_reasoning(true)
            .with_compat(Some(CompatConfig {
                thinking_format: Some("OpenRouter".to_string()),
                ..Default::default()
            }));
        let body = openrouter_body(&proxy, ThinkingLevel::High);
        assert_eq!(body["reasoning"], json!({ "effort": "high" }), "{body}");
        assert!(
            body.get("usage").is_none(),
            "usage accounting stays gateway-only"
        );

        // Explicit opt-out on the OpenRouter transport: no reasoning controls
        // at all, and in particular no DeepSeek vendor dialect even when
        // declared.
        for format in ["openai", "deepseek", "zai"] {
            let opted_out = OpenAIProvider::new("deepseek/deepseek-v4-pro")
                .with_provider_name("openrouter")
                .with_base_url("https://openrouter.ai/api/v1/chat/completions".to_string())
                .with_reasoning(true)
                .with_compat(Some(CompatConfig {
                    thinking_format: Some(format.to_string()),
                    ..Default::default()
                }));
            let body = openrouter_body(&opted_out, ThinkingLevel::High);
            assert!(body.get("reasoning").is_none(), "{format}: {body}");
            assert!(body.get("reasoning_effort").is_none(), "{format}: {body}");
            assert!(body.get("thinking").is_none(), "{format}: {body}");
        }

        // Detected by base URL alone (custom provider pointed at OpenRouter).
        let by_url = OpenAIProvider::new("x/y")
            .with_provider_name("custom-or")
            .with_base_url("https://openrouter.ai/api/v1/chat/completions".to_string())
            .with_reasoning(true);
        let body = openrouter_body(&by_url, ThinkingLevel::Low);
        assert_eq!(body["reasoning"], json!({ "effort": "low" }), "{body}");

        // The direct DeepSeek transport is untouched by all of this.
        let deepseek = OpenAIProvider::new("deepseek-v4-pro")
            .with_provider_name("deepseek")
            .with_reasoning(true);
        let body = openrouter_body(&deepseek, ThinkingLevel::High);
        assert!(body.get("reasoning").is_none(), "{body}");
        assert_eq!(body["reasoning_effort"], "high");
        assert_eq!(body["thinking"]["type"], "enabled");
    }

    /// gh #220: `compat.openRouterRouting` keeps merging onto the top level
    /// next to `reasoning`, and a routing object that carries its own
    /// `reasoning` key wins over the level-derived one.
    #[test]
    fn test_build_request_openrouter_reasoning_coexists_with_routing_passthrough() {
        use crate::model::ThinkingLevel;
        let provider = OpenAIProvider::new("deepseek/deepseek-v4-pro")
            .with_provider_name("openrouter")
            .with_base_url("https://openrouter.ai/api/v1/chat/completions".to_string())
            .with_reasoning(true)
            .with_compat(Some(CompatConfig {
                open_router_routing: Some(json!({
                    "provider": { "only": ["deepseek"], "allow_fallbacks": false },
                    "store": false,
                })),
                ..Default::default()
            }));
        let body = openrouter_body(&provider, ThinkingLevel::High);
        assert_eq!(body["reasoning"], json!({ "effort": "high" }));
        assert_eq!(
            body["provider"],
            json!({ "only": ["deepseek"], "allow_fallbacks": false })
        );
        assert_eq!(body["store"], false);

        let pinned = OpenAIProvider::new("deepseek/deepseek-v4-pro")
            .with_provider_name("openrouter")
            .with_base_url("https://openrouter.ai/api/v1/chat/completions".to_string())
            .with_reasoning(true)
            .with_compat(Some(CompatConfig {
                open_router_routing: Some(json!({ "reasoning": { "exclude": true } })),
                ..Default::default()
            }));
        let body = openrouter_body(&pinned, ThinkingLevel::High);
        assert_eq!(body["reasoning"], json!({ "exclude": true }));
    }

    /// gh #221: OpenRouter requests opt into usage accounting so the final
    /// usage chunk carries the billed cost; other providers never see the
    /// field.
    #[test]
    fn test_build_request_requests_openrouter_usage_accounting() {
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("Ping".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::new().into(),
        };
        let options = StreamOptions::default();

        let openrouter = OpenAIProvider::new("deepseek/deepseek-v4-pro")
            .with_provider_name("openrouter")
            .with_base_url("https://openrouter.ai/api/v1");
        let request = openrouter
            .build_request_json(&context, &options)
            .expect("request json");
        assert_eq!(request["usage"]["include"], true);
        assert_eq!(request["stream_options"]["include_usage"], true);

        // A custom provider pointed at the OpenRouter gateway counts too.
        let custom_gateway = OpenAIProvider::new("openai/gpt-4o-mini")
            .with_provider_name("my-router")
            .with_base_url("https://openrouter.ai/api/v1");
        let request = custom_gateway
            .build_request_json(&context, &options)
            .expect("request json");
        assert_eq!(request["usage"]["include"], true);

        let openai = OpenAIProvider::new("gpt-4o-mini");
        let request = openai
            .build_request_json(&context, &options)
            .expect("request json");
        assert!(request.get("usage").is_none(), "request: {request}");
    }

    #[test]
    fn test_build_request_applies_openrouter_routing_overrides() {
        let provider = OpenAIProvider::new("openai/gpt-4o-mini")
            .with_provider_name("openrouter")
            .with_compat(Some(CompatConfig {
                open_router_routing: Some(json!({
                    "models": ["openai/gpt-4o-mini", "anthropic/claude-3.5-sonnet"],
                    "provider": {
                        "order": ["openai", "anthropic"],
                        "allow_fallbacks": false
                    },
                    "route": "fallback"
                })),
                ..CompatConfig::default()
            }));
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("Ping".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::new().into(),
        };
        let options = StreamOptions::default();

        let request = provider
            .build_request_json(&context, &options)
            .expect("request json");
        assert_eq!(request["model"], "openai/gpt-4o-mini");
        assert_eq!(request["route"], "fallback");
        assert_eq!(request["provider"]["allow_fallbacks"], false);
        assert_eq!(request["models"][0], "openai/gpt-4o-mini");
        assert_eq!(request["models"][1], "anthropic/claude-3.5-sonnet");
    }

    #[test]
    fn test_stream_sets_bearer_auth_header() {
        let captured = run_stream_and_capture_headers().expect("captured request");
        assert_eq!(
            captured.headers.get("authorization").map(String::as_str),
            Some("Bearer test-openai-key")
        );
        assert_eq!(
            captured.headers.get("accept").map(String::as_str),
            Some("text/event-stream")
        );

        let body: Value = serde_json::from_str(&captured.body).expect("request body json");
        assert_eq!(body["stream"], true);
        assert_eq!(body["stream_options"]["include_usage"], true);
    }

    #[test]
    fn auth_header_false_sends_custom_openai_request_without_authorization() {
        let options = StreamOptions::default();
        let captured = run_stream_and_capture_headers_with(
            OpenAIProvider::new("custom-model")
                .with_provider_name("custom-openai")
                .with_auth_header(false),
            &options,
        )
        .expect("captured keyless custom request");

        assert!(
            !captured.headers.contains_key("authorization"),
            "authHeader:false must not synthesize Authorization"
        );
    }

    #[test]
    fn stream_error_redacts_transmitted_bearer_credential() {
        let secret = "provider-\"secret\\with&reserved=characters";
        let header_secret = "custom-\"header\\credential";
        let query_secret = "query-secret-value";
        let response_json = serde_json::json!({
            "authorizationEcho": secret,
            "customHeaderEcho": header_secret,
            "queryEcho": query_secret,
        })
        .to_string();
        let response_body = format!("upstream error: {response_json}");
        let (base_url, request_rx) = spawn_test_server(401, "application/json", &response_body);
        let provider = OpenAIProvider::new("gpt-4o")
            .with_base_url(format!("{base_url}?api_key={query_secret}"));
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("ping".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::new().into(),
        };
        let mut options = StreamOptions {
            api_key: Some(secret.to_string()),
            ..Default::default()
        };
        options
            .headers
            .insert("x-api-key".to_string(), header_secret.to_string());
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        let error = runtime.block_on(async {
            match provider.stream(&context, &options).await {
                Ok(_) => panic!("HTTP error must not produce a stream"),
                Err(error) => error,
            }
        });
        let message = error.to_string();
        assert!(message.contains("HTTP 401"), "{message}");
        assert!(message.contains("[REDACTED]"), "{message}");
        assert!(!message.contains(secret), "credential leaked: {message}");
        assert!(
            !message.contains("provider-"),
            "escaped credential leaked: {message}"
        );
        assert!(
            !message.contains("custom-"),
            "header credential leaked: {message}"
        );
        assert!(
            !message.contains(query_secret),
            "query credential leaked: {message}"
        );
        request_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("captured error request");

        let expanding = redacted_api_error_body(&"x".repeat(MAX_API_ERROR_BODY_BYTES), &["x"]);
        assert!(
            expanding.len() <= MAX_API_ERROR_BODY_BYTES,
            "redaction expansion exceeded the final API error bound"
        );
    }

    #[test]
    fn sap_stream_exchanges_service_key_before_sending_bearer_header() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let auth_path = temp_dir.path().join("auth.json");
        let (token_url, token_request_rx) = spawn_test_server(
            200,
            "application/json",
            r#"{"access_token":"sap-access-token"}"#,
        );
        let mut auth = AuthStorage::load(auth_path.clone()).expect("load auth");
        let service_key_json = json!({
            "clientid": "sap-client",
            // ubs:ignore test fixture credential, not live secret.
            "clientsecret": "sap-secret",
            "url": token_url,
            "serviceurls": {
                "AI_API_URL": "https://api.ai.sap.example.com"
            }
        })
        .to_string();
        auth.set(
            "sap-ai-core",
            // Legacy auth files stored the complete service-key JSON in the generic ApiKey lane.
            // It must be exchanged, never forwarded as the bearer value.
            AuthCredential::ApiKey {
                key: service_key_json.clone(),
            },
        );
        auth.save().expect("save auth");

        let (inference_url, inference_request_rx) =
            spawn_test_server(200, "text/event-stream", &success_sse_body());
        let provider = OpenAIProvider::new("deployment-a")
            .with_provider_name("sap-ai-core")
            .with_base_url(inference_url)
            .with_auth_path(auth_path);
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("ping".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::new().into(),
        };
        let options = StreamOptions::default();
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        runtime.block_on(async {
            let mut stream = provider.stream(&context, &options).await.expect("stream");
            while let Some(event) = stream.next().await {
                if matches!(event.expect("stream event"), StreamEvent::Done { .. }) {
                    break;
                }
            }
        });

        let token_request = token_request_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("captured token request");
        assert!(token_request.body.contains("grant_type=client_credentials"));
        assert!(token_request.body.contains("client_id=sap-client"));

        let inference_request = inference_request_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("captured inference request");
        let authorization = inference_request
            .headers
            .get("authorization")
            .expect("SAP inference authorization header");
        assert_eq!(
            authorization, "Bearer sap-access-token",
            "legacy service-key JSON must be exchanged before inference"
        );
        assert!(!authorization.contains(&service_key_json));
        assert!(!authorization.contains("sap-secret"));
        assert!(!inference_request.body.contains(&service_key_json));
        assert!(!inference_request.body.contains("sap-secret"));
    }

    #[test]
    fn sap_stream_uses_stored_direct_bearer_without_requiring_service_key() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let auth_path = temp_dir.path().join("auth.json");
        let mut auth = AuthStorage::load(auth_path.clone()).expect("load auth");
        auth.set(
            "sap-ai-core",
            AuthCredential::BearerToken {
                token: "stored-sap-bearer".to_string(),
            },
        );
        auth.save().expect("save auth");

        let (inference_url, inference_request_rx) =
            spawn_test_server(200, "text/event-stream", &success_sse_body());
        let provider = OpenAIProvider::new("deployment-a")
            .with_provider_name("sap-ai-core")
            .with_base_url(inference_url)
            .with_auth_path(auth_path);
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("ping".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::new().into(),
        };
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        runtime.block_on(async {
            let mut stream = provider
                .stream(&context, &StreamOptions::default())
                .await
                .expect("stream");
            while let Some(event) = stream.next().await {
                if matches!(event.expect("stream event"), StreamEvent::Done { .. }) {
                    break;
                }
            }
        });

        let inference_request = inference_request_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("captured inference request");
        assert_eq!(
            inference_request
                .headers
                .get("authorization")
                .map(String::as_str),
            Some("Bearer stored-sap-bearer")
        );
    }

    /// Drive `provider.stream()` once against `base_url` with no API key and
    /// return the `Result`. Keeps the request path deterministic and fast by
    /// pointing at an unroutable address so we observe the *auth decision*
    /// (key required vs. not) without depending on a full network round-trip.
    fn stream_result_without_key(
        provider_name: &str,
        base_url: &str,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamEvent>> + Send>>> {
        let provider = OpenAIProvider::new("local-model")
            .with_provider_name(provider_name)
            .with_base_url(base_url.to_string());
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("ping".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::new().into(),
        };
        let options = StreamOptions {
            api_key: None,
            ..Default::default()
        };
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        runtime.block_on(async { provider.stream(&context, &options).await })
    }

    #[test]
    fn test_stream_keyless_local_provider_does_not_require_key() {
        // #104: local OpenAI-compatible providers (ollama, llamacpp, mistralrs)
        // need NO API key. With no api_key configured the request path must NOT
        // raise the "Missing API key for provider" error. We point at an
        // unroutable address so the call resolves quickly: it either starts the
        // stream or fails with a *connection* error — never the missing-key
        // error. (Skipped when OPENAI_API_KEY is ambient, which would satisfy
        // the key check for every provider and make the assertion vacuous.)
        if std::env::var("OPENAI_API_KEY").is_ok() {
            return;
        }
        for provider in ["llamacpp", "mistralrs", "ollama"] {
            // 127.0.0.1:1 is reserved/unroutable, so connect fails fast.
            let result = stream_result_without_key(provider, "http://127.0.0.1:1/v1");
            if let Err(err) = result {
                assert!(
                    !err.to_string().contains("Missing API key"),
                    "{provider}: keyless local provider must not raise missing-key error, got: {err}"
                );
            }
        }
    }

    #[test]
    fn test_stream_unknown_provider_without_key_still_errors() {
        // Guard: the keyless bypass is scoped to known local providers. An
        // unknown provider with no key (and no ambient OPENAI_API_KEY) must
        // still fail with the missing-key error — and does so synchronously,
        // before any network I/O.
        if std::env::var("OPENAI_API_KEY").is_ok() {
            return; // ambient key would satisfy the gate; skip in that env
        }
        let result =
            stream_result_without_key("totally-unknown-cloud-provider", "http://127.0.0.1:1/v1");
        let err = result.err().expect("missing key should error");
        assert!(
            err.to_string().contains("Missing API key"),
            "expected missing-key error, got: {err}"
        );
    }

    #[test]
    fn test_stream_openrouter_injects_default_attribution_headers() {
        let options = StreamOptions {
            api_key: Some("test-openrouter-key".to_string()),
            ..Default::default()
        };
        let captured = run_stream_and_capture_headers_with(
            OpenAIProvider::new("openai/gpt-4o-mini").with_provider_name("openrouter"),
            &options,
        )
        .expect("captured request");

        assert_eq!(
            captured.headers.get("http-referer").map(String::as_str),
            Some(OPENROUTER_DEFAULT_HTTP_REFERER)
        );
        assert_eq!(
            captured.headers.get("x-title").map(String::as_str),
            Some(OPENROUTER_DEFAULT_X_TITLE)
        );
    }

    #[test]
    fn test_stream_openrouter_respects_explicit_attribution_headers() {
        let options = StreamOptions {
            api_key: Some("test-openrouter-key".to_string()),
            headers: HashMap::from([
                (
                    "HTTP-Referer".to_string(),
                    "https://example.test/app".to_string(),
                ),
                (
                    "X-Title".to_string(),
                    "Custom OpenRouter Client".to_string(),
                ),
            ]),
            ..Default::default()
        };
        let captured = run_stream_and_capture_headers_with(
            OpenAIProvider::new("openai/gpt-4o-mini").with_provider_name("openrouter"),
            &options,
        )
        .expect("captured request");

        assert_eq!(
            captured.headers.get("http-referer").map(String::as_str),
            Some("https://example.test/app")
        );
        assert_eq!(
            captured.headers.get("x-title").map(String::as_str),
            Some("Custom OpenRouter Client")
        );
    }

    #[derive(Debug, Deserialize)]
    struct ProviderFixture {
        cases: Vec<ProviderCase>,
    }

    #[derive(Debug, Deserialize)]
    struct ProviderCase {
        name: String,
        events: Vec<Value>,
        expected: Vec<EventSummary>,
    }

    #[derive(Debug, Deserialize, Serialize, PartialEq)]
    struct EventSummary {
        kind: String,
        #[serde(default)]
        content_index: Option<usize>,
        #[serde(default)]
        delta: Option<String>,
        #[serde(default)]
        content: Option<String>,
        #[serde(default)]
        reason: Option<String>,
    }

    #[test]
    fn test_stream_fixtures() {
        let fixture = load_fixture("openai_stream.json");
        for case in fixture.cases {
            let events = collect_events(&case.events);
            let summaries: Vec<EventSummary> = events.iter().map(summarize_event).collect();
            assert_eq!(summaries, case.expected, "case {}", case.name);
        }
    }

    fn load_fixture(file_name: &str) -> ProviderFixture {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/provider_responses")
            .join(file_name);
        let raw = std::fs::read_to_string(path).expect("fixture read");
        serde_json::from_str(&raw).expect("fixture parse")
    }

    #[derive(Debug)]
    struct CapturedRequest {
        headers: HashMap<String, String>,
        body: String,
    }

    fn run_stream_and_capture_headers() -> Option<CapturedRequest> {
        let options = StreamOptions {
            api_key: Some("test-openai-key".to_string()),
            ..Default::default()
        };
        run_stream_and_capture_headers_with(OpenAIProvider::new("gpt-4o"), &options)
    }

    fn run_stream_and_capture_headers_with(
        provider: OpenAIProvider,
        options: &StreamOptions,
    ) -> Option<CapturedRequest> {
        let (base_url, rx) = spawn_test_server(200, "text/event-stream", &success_sse_body());
        let provider = provider.with_base_url(base_url);
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("ping".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::new().into(),
        };

        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        runtime.block_on(async {
            let mut stream = provider.stream(&context, options).await.expect("stream");
            while let Some(event) = stream.next().await {
                if matches!(event.expect("stream event"), StreamEvent::Done { .. }) {
                    break;
                }
            }
        });

        rx.recv_timeout(Duration::from_secs(2)).ok()
    }

    fn success_sse_body() -> String {
        [
            r#"data: {"choices":[{"delta":{}}]}"#,
            "",
            r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#,
            "",
            "data: [DONE]",
            "",
        ]
        .join("\n")
    }

    #[test]
    fn morse_wire_error_finishes_without_done_and_withholds_staged_tools() {
        use futures::FutureExt as _;

        for (arguments, usage_on_error) in [(r#"{"path":"kept"}"#, false), ("{", true)] {
            let usage = json!({
                "prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15,
                "prompt_tokens_details": {"cached_tokens": 5}, "cost": 0.125
            });
            let mut partial = json!({"choices": [{"delta": {
                "content": "Partial answer",
                "tool_calls": [{"index": 0, "id": "staged", "function": {
                    "name": "write", "arguments": arguments
                }}]
            }}]});
            let mut failure = json!({"error": {
                "message": "The upstream model server failed.",
                "type": "upstream_error", "param": null, "code": "upstream_error"
            }});
            if usage_on_error {
                failure["usage"] = usage;
            } else {
                partial["usage"] = usage;
            }
            let body = format!(
                "data: {partial}\n\ndata: {failure}\n\ndata: {{unread invalid tail}}\n\n"
            );
            // Never provide EOF: the documented error event itself must end
            // the response, release the source, and ignore any buffered tail.
            let source = stream::iter([Ok(body.into_bytes())]).chain(stream::pending());
            let mut output = wire_stream(
                source,
                "morse-model".to_string(),
                "openai-completions".to_string(),
                "morse".to_string(),
                false,
                None,
                None,
            );
            let events = output
                .by_ref()
                .collect::<Vec<_>>()
                .now_or_never()
                .expect("Morse failure must not wait for EOF or [DONE]")
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .expect("the upstream failure belongs in the terminal message");
            let Some(StreamEvent::Done { reason, message }) = events.last() else {
                panic!("Morse error lost its terminal message: {events:?}");
            };
            assert_eq!(*reason, StopReason::Error);
            assert_eq!(message.stop_reason, StopReason::Error);
            assert_eq!(
                message.error_message.as_deref(),
                Some("The upstream model server failed. (code: upstream_error)")
            );
            let diagnostic = message.error_message.as_deref().unwrap();
            assert!(crate::error::is_retryable_error(diagnostic, None, None));
            let summary = crate::error::ProviderErrorSummary::from_error_text(
                Some(&message.provider),
                diagnostic,
            );
            assert_eq!(summary.http_status, None);
            assert_eq!(summary.kind, crate::error::ProviderErrorKind::ServerError);
            assert!(summary.retryable);
            assert!(message.content.iter().any(|block| {
                matches!(block, ContentBlock::Text(text) if text.text == "Partial answer")
            }));
            assert!(!events.iter().any(|event| matches!(
                event,
                StreamEvent::ToolCallEnd { .. }
            )));
            assert_eq!(message.usage.input, 7);
            assert_eq!(message.usage.cache_read, 5);
            assert_eq!(message.usage.output, 3);
            assert_eq!(message.usage.total_tokens, 15);
            assert_eq!(message.usage.cost.total, 0.125);
            assert!(output.next().now_or_never().unwrap().is_none());
        }
    }

    #[test]
    fn morse_stream_error_settles_terminal_usage_without_done() {
        for billed in [0.0, 0.25] {
            let partial = json!({"choices": [{"delta": {"content": "Partial"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 0,
                    "total_tokens": 12, "cost": 0.5}});
            let failure = json!({"error": {"message": "upstream failed", "code": "upstream_error"},
                "usage": {"prompt_tokens": 12, "completion_tokens": 3,
                    "total_tokens": 15, "cost": billed}});
            let body = format!("data: {partial}\n\ndata: {failure}\n\n");
            let (url, captured) = spawn_test_server(200, "text/event-stream", &body);
            let budget = crate::cost::CostBudget::new(None, Some(1.0), 0.0).unwrap();
            let provider = crate::provider::guard_with_cost_budget(
                std::sync::Arc::new(
                    OpenAIProvider::new("morse-model")
                        .with_provider_name("morse")
                        .with_base_url(url),
                ),
                budget.clone(),
            );
            let runtime = RuntimeBuilder::current_thread().build().unwrap();
            runtime.block_on(async {
                let context = Context::default();
                let options = StreamOptions {
                    api_key: Some("fixture-key".to_string()),
                    ..Default::default()
                };
                let events = provider
                    .stream(&context, &options)
                    .await
                    .unwrap()
                    .collect::<Vec<_>>()
                    .await;
                let Some(Ok(StreamEvent::Done { reason, message })) = events.last() else {
                    panic!("failed request lost its usage: {events:?}");
                };
                assert_eq!(*reason, StopReason::Error);
                assert_eq!(message.usage.total_tokens, 15);
                assert_eq!(message.usage.cost.total, billed);
                assert!(message.usage.has_explicit_billing());
                assert_eq!(budget.spent(), billed);
                assert_eq!(budget.snapshot().pending, 0.0);
                budget.admit().unwrap();
            });
            captured.recv_timeout(Duration::from_secs(2)).unwrap();
        }
    }

    #[test]
    fn morse_wire_success_still_requires_done_and_keeps_trailing_usage() {
        use futures::FutureExt as _;

        for has_done in [false, true] {
            let reply = json!({"choices": [{"delta": {"content": "Whole answer"},
                "finish_reason": "stop"}]});
            let usage = json!({"choices": [], "usage": {
                "prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15,
                "cost": 0.125
            }});
            let mut body = format!("data: {reply}\n\ndata: {usage}\n\n");
            if has_done {
                body.push_str("data: [DONE]\n\n");
            }
            let events = wire_stream(
                stream::iter([Ok(body.into_bytes())]),
                "morse-model".to_string(),
                "openai-completions".to_string(),
                "morse".to_string(),
                false,
                None,
                None,
            )
            .collect::<Vec<_>>()
            .now_or_never()
            .expect("fixture is ready");
            if has_done {
                let Some(Ok(StreamEvent::Done { reason, message })) = events.last() else {
                    panic!("successful Morse reply lost its completion: {events:?}");
                };
                assert_eq!(*reason, StopReason::Stop);
                assert_eq!(message.usage.total_tokens, 15);
                assert_eq!(message.usage.cost.total, 0.125);
            } else {
                assert!(
                    events
                        .last()
                        .unwrap()
                        .as_ref()
                        .unwrap_err()
                        .to_string()
                        .contains("unexpected EOF")
                );
                assert!(!events.iter().any(|event| matches!(
                    event,
                    Ok(StreamEvent::Done { .. } | StreamEvent::Error { .. })
                )));
            }
        }
    }

    #[test]
    fn compatible_wire_error_keeps_trailing_usage_after_numeric_code() {
        use futures::FutureExt as _;

        let failure = json!({"error": {"message": " ", "code": 429}});
        let usage = json!({"choices": [], "usage": {
            "prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15, "cost": 0.125
        }});
        let body = format!("data: {failure}\n\ndata: {usage}\n\ndata: [DONE]\n\n");
        let events = wire_stream(
            stream::iter([Ok(body.into_bytes())]).chain(stream::pending()),
            "compatible-model".to_string(),
            "openai-completions".to_string(),
            "openrouter".to_string(),
            false,
            None,
            None,
        )
        .collect::<Vec<_>>()
        .now_or_never()
        .expect("the sentinel must complete the response");
        let Some(Ok(StreamEvent::Done { reason, message })) = events.last() else {
            panic!("compatible error lost its terminal message: {events:?}");
        };
        assert_eq!(*reason, StopReason::Error);
        assert_eq!(
            message.error_message.as_deref(),
            Some("OpenAI returned an error while streaming (code: 429)")
        );
        assert_eq!(message.usage.total_tokens, 15);
        assert_eq!(message.usage.cost.total, 0.125);
    }

    #[test]
    fn stream_rejects_transport_eof_before_done_sentinel() {
        let body = [
            r#"data: {"choices":[{"delta":{"content":"partial"}}]}"#,
            "",
            r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#,
            "",
        ]
        .join("\n");

        let out = collect_stream_items_from_body(&body);
        assert!(
            out.iter()
                .any(|item| matches!(item, Ok(StreamEvent::TextDelta { delta, .. }) if delta == "partial")),
            "partial content should be emitted before the terminal error"
        );
        assert!(
            !out.iter()
                .any(|item| matches!(item, Ok(StreamEvent::Done { .. }))),
            "premature EOF must never be reported as Done"
        );
        let error = out
            .last()
            .expect("terminal stream item")
            .as_ref()
            .expect_err("premature EOF must be a stream error")
            .to_string();
        assert!(error.contains("[DONE]"), "{error}");
        assert!(error.contains("unexpected EOF"), "{error}");
        assert!(crate::error::is_retryable_error(&error, None, None));
    }

    #[test]
    fn stream_emits_exactly_one_done_when_transport_ends_after_done_sentinel() {
        let body = [
            r#"data: {"choices":[{"delta":{"content":"whole"}}]}"#,
            "",
            r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#,
            "",
            "data: [DONE]",
            "",
        ]
        .join("\n");

        let out = collect_stream_items_from_body(&body);
        assert!(out.iter().all(Result::is_ok), "complete stream: {out:?}");
        let done = out
            .iter()
            .filter(|item| matches!(item, Ok(StreamEvent::Done { .. })))
            .count();
        assert_eq!(done, 1, "a complete stream finishes exactly once: {out:?}");
        assert!(
            matches!(out.last(), Some(Ok(StreamEvent::Done { .. }))),
            "Done must be the terminal item: {out:?}"
        );
    }

    #[test]
    fn stream_withholds_tool_batches_without_complete_generation() {
        for (finishes, expected_error, preview_ended) in [
            (vec![], "before a finish reason", false),
            (vec!["length"], "truncated", false),
            (vec!["length", "tool_calls"], "truncated", false),
            (vec!["tool_calls", "length"], "truncated", true),
            (
                vec!["private-unknown-finish"],
                "unsupported finish reason",
                false,
            ),
            (
                vec!["tool_calls", "private-unknown-finish"],
                "unsupported finish reason",
                true,
            ),
        ] {
            use std::fmt::Write as _;

            let call = json!({"choices":[{"delta":{"tool_calls":[
                {"index":0,"id":"call_first","function":{"name":"write","arguments":"{}"}},
                {"index":1,"id":"call_second","function":{"name":"write","arguments":"{}"}}
            ]}}]});
            let mut body = format!("data: {call}\n\n");
            for finish in &finishes {
                let terminal = json!({"choices":[{"delta":{},"finish_reason":finish}]});
                let _ = write!(body, "data: {terminal}\n\n");
            }
            // Gateways can report the bill after the choice has ended. Failed
            // generation still consumes tokens and must retain that bill.
            let usage = json!({"choices":[],"usage":{
                "prompt_tokens":20,"completion_tokens":10,"total_tokens":30,"cost":0.25
            }});
            let _ = write!(body, "data: {usage}\n\ndata: [DONE]\n\n");
            let events = collect_stream_items_from_body(&body);
            assert!(events.iter().all(Result::is_ok), "{finishes:?}: {events:?}");
            let Some(Ok(StreamEvent::Done { reason, message })) = events.last() else {
                panic!("missing terminal outcome: {finishes:?}: {events:?}");
            };
            assert_eq!(*reason, StopReason::Error, "{finishes:?}");
            assert_eq!(message.stop_reason, StopReason::Error);
            let diagnostic = message
                .error_message
                .as_deref()
                .expect("failure diagnostic");
            assert!(diagnostic.contains(expected_error), "{diagnostic}");
            assert!(!diagnostic.contains("private-unknown-finish"));
            assert_eq!(message.usage.total_tokens, 30);
            assert_eq!(message.usage.cost.total.to_bits(), 0.25_f64.to_bits());
            assert!(message.usage.has_explicit_billing());
            assert_eq!(
                events
                    .iter()
                    .filter(|event| matches!(event, Ok(StreamEvent::Done { .. })))
                    .count(),
                1,
            );
            assert_eq!(
                events
                    .iter()
                    .any(|event| matches!(event, Ok(StreamEvent::ToolCallEnd { .. }))),
                preview_ended,
                "only a previously completed preview may precede a late failure",
            );
        }
    }

    #[test]
    fn stream_preserves_text_truncation_but_rejects_missing_finish_reason() {
        for (finish, expected) in [
            (Some("length"), StopReason::Length),
            (None, StopReason::Error),
        ] {
            use std::fmt::Write as _;

            let text = json!({"choices":[{"delta":{"content":"Partial answer"}}]});
            let mut body = format!("data: {text}\n\n");
            if let Some(finish) = finish {
                let terminal = json!({"choices":[{"delta":{},"finish_reason":finish}]});
                let _ = write!(body, "data: {terminal}\n\n");
            }
            body.push_str("data: [DONE]\n\n");
            let events = collect_stream_items_from_body(&body);
            let Some(Ok(StreamEvent::Done { reason, message })) = events.last() else {
                panic!("missing terminal outcome: {events:?}");
            };
            assert_eq!(*reason, expected);
            assert!(message.content.iter().any(|block| {
                matches!(block, ContentBlock::Text(text) if text.text == "Partial answer")
            }));
            assert_eq!(
                message.error_message.is_some(),
                expected == StopReason::Error
            );
        }
    }

    fn collect_stream_items_from_body(body: &str) -> Vec<Result<StreamEvent>> {
        let (base_url, _rx) = spawn_test_server(200, "text/event-stream", body);
        let provider = OpenAIProvider::new("gpt-test").with_base_url(base_url);
        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("ping".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::new().into(),
        };
        let options = StreamOptions {
            api_key: Some("sk-test-key".to_string()),
            ..Default::default()
        };

        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        runtime.block_on(async {
            let mut stream = provider.stream(&context, &options).await.expect("stream");
            let mut items = Vec::new();
            while let Some(item) = stream.next().await {
                items.push(item);
            }
            items
        })
    }

    fn spawn_test_server(
        status_code: u16,
        content_type: &str,
        body: &str,
    ) -> (String, mpsc::Receiver<CapturedRequest>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test server");
        let addr = listener.local_addr().expect("local addr");
        let (tx, rx) = mpsc::channel();
        let body = body.to_string();
        let content_type = content_type.to_string();

        std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().expect("accept");
            // 250ms is the POLLING interval; the deadline below is the budget.
            // Treating a timed-out read as end-of-request truncated the buffer
            // and the header scan then failed as a malformed request rather
            // than a slow one (bd-eg6ng).
            socket
                .set_read_timeout(Some(Duration::from_millis(250)))
                .expect("set read timeout");
            let deadline = std::time::Instant::now() + Duration::from_secs(30);

            let mut bytes = Vec::new();
            let mut chunk = [0_u8; 4096];
            loop {
                match socket.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        bytes.extend_from_slice(&chunk[..n]);
                        if bytes.windows(4).any(|window| window == b"\r\n\r\n") {
                            break;
                        }
                    }
                    Err(err)
                        if err.kind() == std::io::ErrorKind::WouldBlock
                            || err.kind() == std::io::ErrorKind::TimedOut =>
                    {
                        assert!(
                            std::time::Instant::now() < deadline,
                            "fixture timed out waiting for the request"
                        );
                    }
                    Err(err) => panic!("read error: {err}"),
                }
            }

            let header_end = bytes
                .windows(4)
                .position(|window| window == b"\r\n\r\n")
                .expect("request header boundary");
            let header_text = String::from_utf8_lossy(&bytes[..header_end]).to_string();
            let headers = parse_headers(&header_text);
            let mut request_body = bytes[header_end + 4..].to_vec();

            let content_length = headers
                .get("content-length")
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(0);
            while request_body.len() < content_length {
                match socket.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => request_body.extend_from_slice(&chunk[..n]),
                    Err(err)
                        if err.kind() == std::io::ErrorKind::WouldBlock
                            || err.kind() == std::io::ErrorKind::TimedOut =>
                    {
                        assert!(
                            std::time::Instant::now() < deadline,
                            "fixture timed out waiting for the request"
                        );
                    }
                    Err(err) => panic!("read error: {err}"),
                }
            }

            let captured = CapturedRequest {
                headers,
                body: String::from_utf8_lossy(&request_body).to_string(),
            };
            tx.send(captured).expect("send captured request");

            let reason = match status_code {
                401 => "Unauthorized",
                500 => "Internal Server Error",
                _ => "OK",
            };
            let response = format!(
                "HTTP/1.1 {status_code} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket
                .write_all(response.as_bytes())
                .expect("write response");
            socket.flush().expect("flush response");
        });

        (format!("http://{addr}/chat/completions"), rx)
    }

    fn parse_headers(header_text: &str) -> HashMap<String, String> {
        let mut headers = HashMap::new();
        for line in header_text.lines().skip(1) {
            if let Some((name, value)) = line.split_once(':') {
                headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
            }
        }
        headers
    }

    fn collect_events(events: &[Value]) -> Vec<StreamEvent> {
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        runtime.block_on(async move {
            let byte_stream = stream::iter(
                events
                    .iter()
                    .map(|event| {
                        let data = match event {
                            Value::String(text) => text.clone(),
                            _ => serde_json::to_string(event).expect("serialize event"),
                        };
                        format!("data: {data}\n\n").into_bytes()
                    })
                    .map(Ok),
            );
            let event_source = crate::sse::SseStream::new(Box::pin(byte_stream));
            let mut state = StreamState::new(
                event_source,
                "gpt-test".to_string(),
                "openai".to_string(),
                "openai".to_string(),
            );
            let mut out = Vec::new();

            while let Some(item) = state.event_source.next().await {
                let msg = item.expect("SSE event");
                if msg.data == "[DONE]" {
                    // Production seals at [DONE] through finish_response; a
                    // deferred text-only stop (#305) is sealed there, not at
                    // its finish frame.
                    if state.stop_deferred {
                        state.finalize_content();
                    }
                    out.extend(state.pending_events.drain(..));
                    let reason = state.partial.stop_reason;
                    out.push(StreamEvent::Done {
                        reason,
                        message: std::mem::take(&mut state.partial),
                    });
                    break;
                }
                state.process_event(&msg.data).expect("process_event");
                out.extend(state.pending_events.drain(..));
            }

            out
        })
    }

    fn collect_thinking_text(events: &[StreamEvent]) -> String {
        let mut out = String::new();
        for event in events {
            if let StreamEvent::ThinkingDelta { delta, .. } = event {
                out.push_str(delta);
            }
        }
        out
    }

    fn summarize_event(event: &StreamEvent) -> EventSummary {
        match event {
            StreamEvent::Start { .. } => EventSummary {
                kind: "start".to_string(),
                content_index: None,
                delta: None,
                content: None,
                reason: None,
            },
            StreamEvent::TextDelta {
                content_index,
                delta,
                ..
            } => EventSummary {
                kind: "text_delta".to_string(),
                content_index: Some(*content_index),
                delta: Some(delta.clone()),
                content: None,
                reason: None,
            },
            StreamEvent::Done { reason, .. } => EventSummary {
                kind: "done".to_string(),
                content_index: None,
                delta: None,
                content: None,
                reason: Some(reason_to_string(*reason)),
            },
            StreamEvent::Error { reason, .. } => EventSummary {
                kind: "error".to_string(),
                content_index: None,
                delta: None,
                content: None,
                reason: Some(reason_to_string(*reason)),
            },
            StreamEvent::TextStart { content_index, .. } => EventSummary {
                kind: "text_start".to_string(),
                content_index: Some(*content_index),
                delta: None,
                content: None,
                reason: None,
            },
            StreamEvent::TextEnd {
                content_index,
                content,
                ..
            } => EventSummary {
                kind: "text_end".to_string(),
                content_index: Some(*content_index),
                delta: None,
                content: Some(content.clone()),
                reason: None,
            },
            _ => EventSummary {
                kind: "other".to_string(),
                content_index: None,
                delta: None,
                content: None,
                reason: None,
            },
        }
    }

    fn reason_to_string(reason: StopReason) -> String {
        match reason {
            StopReason::Stop => "stop",
            StopReason::Length => "length",
            StopReason::ToolUse => "tool_use",
            StopReason::PauseTurn => "pause_turn",
            StopReason::Refusal => "refusal",
            StopReason::Error => "error",
            StopReason::Aborted => "aborted",
        }
        .to_string()
    }

    // ── bd-3uqg.2.4: compat override behavior ──────────────────────

    fn context_with_tools() -> Context<'static> {
        Context {
            system_prompt: Some("You are helpful.".to_string().into()),
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("Hi".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: vec![ToolDef {
                name: "search".to_string(),
                description: "Search".to_string(),
                parameters: json!({"type": "object", "properties": {}}),
            }]
            .into(),
        }
    }

    fn default_stream_options() -> StreamOptions {
        StreamOptions {
            max_tokens: Some(1024),
            ..Default::default()
        }
    }

    #[test]
    fn compat_system_role_name_overrides_default() {
        let provider = OpenAIProvider::new("gpt-4o").with_compat(Some(CompatConfig {
            system_role_name: Some("developer".to_string()),
            ..Default::default()
        }));
        let context = context_with_tools();
        let options = default_stream_options();
        let req = provider.build_request(&context, &options);
        let value = serde_json::to_value(&req).expect("serialize");
        assert_eq!(
            value["messages"][0]["role"], "developer",
            "system message should use overridden role name"
        );
    }

    #[test]
    fn compat_none_uses_default_system_role() {
        let provider = OpenAIProvider::new("gpt-4o");
        let context = context_with_tools();
        let options = default_stream_options();
        let req = provider.build_request(&context, &options);
        let value = serde_json::to_value(&req).expect("serialize");
        assert_eq!(
            value["messages"][0]["role"], "system",
            "default system role should be 'system'"
        );
    }

    #[test]
    fn compat_supports_tools_false_omits_tools() {
        let provider = OpenAIProvider::new("gpt-4o").with_compat(Some(CompatConfig {
            supports_tools: Some(false),
            ..Default::default()
        }));
        let context = context_with_tools();
        let options = default_stream_options();
        let req = provider.build_request(&context, &options);
        let value = serde_json::to_value(&req).expect("serialize");
        assert!(
            value["tools"].is_null(),
            "tools should be omitted when supports_tools=false"
        );
    }

    #[test]
    fn compat_supports_tools_true_includes_tools() {
        let provider = OpenAIProvider::new("gpt-4o").with_compat(Some(CompatConfig {
            supports_tools: Some(true),
            ..Default::default()
        }));
        let context = context_with_tools();
        let options = default_stream_options();
        let req = provider.build_request(&context, &options);
        let value = serde_json::to_value(&req).expect("serialize");
        assert!(
            value["tools"].is_array(),
            "tools should be included when supports_tools=true"
        );
    }

    #[test]
    fn compat_max_tokens_field_routes_to_max_completion_tokens() {
        let provider = OpenAIProvider::new("o1").with_compat(Some(CompatConfig {
            max_tokens_field: Some("max_completion_tokens".to_string()),
            ..Default::default()
        }));
        let context = context_with_tools();
        let options = default_stream_options();
        let req = provider.build_request(&context, &options);
        let value = serde_json::to_value(&req).expect("serialize");
        assert!(
            value["max_tokens"].is_null(),
            "max_tokens should be absent when routed to max_completion_tokens"
        );
        assert_eq!(
            value["max_completion_tokens"], 1024,
            "max_completion_tokens should carry the token limit"
        );
    }

    #[test]
    fn compat_default_routes_to_max_tokens() {
        let provider = OpenAIProvider::new("gpt-4o");
        let context = context_with_tools();
        let options = default_stream_options();
        let req = provider.build_request(&context, &options);
        let value = serde_json::to_value(&req).expect("serialize");
        assert_eq!(
            value["max_tokens"], 1024,
            "default should use max_tokens field"
        );
        assert!(
            value["max_completion_tokens"].is_null(),
            "max_completion_tokens should be absent by default"
        );
    }

    fn spawn_completion_test_response(
        body: String,
        declared_length: usize,
        peer_may_close: bool,
    ) -> (String, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("fixture listener");
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().expect("fixture connection");
            socket
                .set_read_timeout(Some(Duration::from_millis(250)))
                .expect("fixture read timeout");
            socket
                .set_write_timeout(Some(Duration::from_secs(30)))
                .expect("fixture write timeout");
            let deadline = std::time::Instant::now() + Duration::from_secs(30);
            let mut request = Vec::new();
            let mut buffer = [0_u8; 4096];
            loop {
                match socket.read(&mut buffer) {
                    Ok(0) => panic!("client closed before the request completed"),
                    Ok(count) => {
                        request.extend_from_slice(&buffer[..count]);
                        if let Some(boundary) =
                            request.windows(4).position(|bytes| bytes == b"\r\n\r\n")
                        {
                            let headers =
                                parse_headers(&String::from_utf8_lossy(&request[..boundary]));
                            let length = headers
                                .get("content-length")
                                .and_then(|length| length.parse::<usize>().ok())
                                .unwrap_or(0);
                            if request.len() >= boundary + 4 + length {
                                break;
                            }
                        }
                    }
                    Err(err)
                        if matches!(
                            err.kind(),
                            std::io::ErrorKind::WouldBlock
                                | std::io::ErrorKind::TimedOut
                                | std::io::ErrorKind::Interrupted
                        ) =>
                    {
                        assert!(
                            std::time::Instant::now() < deadline,
                            "fixture timed out waiting for completion request"
                        );
                    }
                    Err(err) => panic!("fixture request read failed: {err}"),
                }
            }
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {declared_length}\r\nConnection: close\r\n\r\n{body}"
            );
            if let Err(error) = socket.write_all(response.as_bytes()) {
                assert!(
                    peer_may_close
                        && matches!(
                            error.kind(),
                            std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset
                        ),
                    "unexpected fixture write failure: {error}"
                );
            }
        });
        (format!("http://{address}/v1/chat/completions"), server)
    }

    #[test]
    fn compat_non_streaming_uses_json_transport_and_preserves_tool_usage() {
        for content_type in [
            "application/json; charset=utf-8",
            "application/vnd.api+json",
        ] {
            let body = json!({
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Searching now.",
                        "tool_calls": [{
                            "id": "search-1", "type": "function",
                            "function": {"name": "search", "arguments": "{\"query\":\"Rust\"}"}
                        }]
                    },
                    "finish_reason": "tool_calls"
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            });
            let (base_url, rx) = spawn_test_server(200, content_type, &body.to_string());
            let provider = OpenAIProvider::new("json-only-model")
                .with_base_url(base_url)
                .with_compat(Some(CompatConfig {
                    supports_streaming: Some(false),
                    supports_usage_in_streaming: Some(false),
                    ..Default::default()
                }));
            let context = context_with_tools();
            let options = StreamOptions {
                api_key: Some("fixture-api-key".to_string()),
                ..default_stream_options()
            };
            let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
            let events = runtime.block_on(async {
                provider
                    .stream(&context, &options)
                    .await
                    .expect("JSON response accepted")
                    .collect::<Vec<_>>()
                    .await
            });
            let events = events
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .expect("complete JSON response");
            assert!(matches!(events.first(), Some(StreamEvent::Start { .. })));
            let Some(StreamEvent::Done { reason, message }) = events.last() else {
                panic!("JSON response never completed");
            };
            assert_eq!(*reason, StopReason::ToolUse);
            assert_eq!(message.usage.input, 10);
            assert_eq!(message.usage.output, 5);
            assert!(matches!(message.content.as_slice(),
                [ContentBlock::Text(text), ContentBlock::ToolCall(call)]
                    if text.text == "Searching now."
                        && call.id == "search-1"
                        && call.arguments == json!({"query": "Rust"})));
            let request = rx.recv_timeout(Duration::from_secs(5)).expect("request");
            assert_eq!(
                request.headers.get("accept").map(String::as_str),
                Some("application/json")
            );
            let request: serde_json::Value = serde_json::from_str(&request.body).unwrap();
            assert_eq!(request["stream"], false);
            assert!(request.get("stream_options").is_none());
            assert!(request["tools"].is_array());
        }
    }

    #[test]
    fn compat_non_streaming_does_not_publish_tools_from_incomplete_or_oversized_json() {
        let complete = json!({
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "tool_calls": [{
                    "id": "unsafe-prefix", "type": "function",
                    "function": {"name": "search", "arguments": "{}"}
                }]},
                "finish_reason": "tool_calls"
            }]
        });
        let mut truncated = complete.to_string();
        truncated.pop();
        let mut oversized = complete;
        oversized["padding"] = json!("x".repeat(8 * 1024 * 1024));
        for body in [truncated, oversized.to_string()] {
            let length = body.len();
            let (base_url, server) =
                spawn_completion_test_response(body, length, length > 8 * 1024 * 1024);
            let provider = OpenAIProvider::new("json-only-model")
                .with_base_url(base_url)
                .with_compat(Some(CompatConfig {
                    supports_streaming: Some(false),
                    ..Default::default()
                }));
            let context = context_with_tools();
            let options = StreamOptions {
                api_key: Some("fixture-api-key".to_string()),
                ..default_stream_options()
            };
            let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
            let events = runtime.block_on(async {
                provider
                    .stream(&context, &options)
                    .await
                    .expect("HTTP response accepted")
                    .collect::<Vec<_>>()
                    .await
            });
            server.join().expect("fixture server");
            assert!(events.iter().any(std::result::Result::is_err));
            assert!(!events.iter().any(|event| matches!(
                event,
                Ok(StreamEvent::ToolCallEnd { .. } | StreamEvent::Done { .. })
            )));
        }
    }

    #[test]
    fn compat_non_streaming_audio_uses_normal_completion_billing() {
        let provider = audio_test_provider().with_compat(Some(CompatConfig {
            supports_streaming: Some(false),
            ..Default::default()
        }));
        let context = audio_test_context(vec![audio_test_media("YQ==", "audio/wav")]);
        let body = provider
            .build_request_json(&context, &default_stream_options())
            .expect("non-streaming audio body");
        assert_eq!(body["stream"], false);
        assert!(body.get("stream_options").is_none());
        assert!(
            provider
                .validate_audio_request(&body)
                .expect("priced audio")
        );

        let mut rewritten = body;
        rewritten["stream"] = json!(true);
        assert!(provider.validate_response_mode(&rewritten).is_err());
        rewritten["stream"] = json!(false);
        rewritten["stream_options"] = json!({"include_usage": true});
        assert!(provider.validate_response_mode(&rewritten).is_err());
    }

    #[test]
    fn compat_non_streaming_requires_complete_http_body_before_tool_publication() {
        let body = json!({"choices": [{
            "index": 0,
            "message": {"role": "assistant", "tool_calls": [{
                "id": "truncated-http", "type": "function",
                "function": {"name": "search", "arguments": "{}"}
            }]},
            "finish_reason": "tool_calls"
        }]})
        .to_string();
        // The JSON itself is valid. The declared HTTP body is incomplete,
        // so a parser that ignores transport framing would authorize tools.
        let declared_length = body.len() + 1;
        let (base_url, server) = spawn_completion_test_response(body, declared_length, false);
        let provider = OpenAIProvider::new("json-only-model")
            .with_base_url(base_url)
            .with_compat(Some(CompatConfig {
                supports_streaming: Some(false),
                ..Default::default()
            }));
        let context = context_with_tools();
        let options = StreamOptions {
            api_key: Some("fixture-api-key".to_string()),
            ..default_stream_options()
        };
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        let events = runtime.block_on(async {
            provider
                .stream(&context, &options)
                .await
                .expect("response headers")
                .collect::<Vec<_>>()
                .await
        });
        server.join().expect("fixture server");
        assert!(events.iter().any(std::result::Result::is_err));
        assert!(!events.iter().any(|event| matches!(
            event,
            Ok(StreamEvent::ToolCallEnd { .. } | StreamEvent::Done { .. })
        )));
    }

    #[test]
    fn compat_non_streaming_audio_drop_preserves_the_billing_fence() {
        for read_first_event in [false, true] {
            let body = json!({
                "choices": [{"index": 0, "message": {
                    "role": "assistant", "content": "Heard the audio."
                }, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                    "total_tokens": 2, "cost": 0.125}
            });
            let body = body.to_string();
            let length = body.len();
            let (base_url, server) = spawn_completion_test_response(body, length, true);
            let budget = crate::cost::CostBudget::new(None, Some(1.0), 0.0).unwrap();
            let provider = crate::provider::guard_with_cost_budget(
                std::sync::Arc::new(audio_test_provider().with_base_url(base_url).with_compat(
                    Some(CompatConfig {
                        supports_streaming: Some(false),
                        ..Default::default()
                    }),
                )),
                budget.clone(),
            );
            let context = audio_test_context(vec![audio_test_media("YQ==", "audio/wav")]);
            let options = StreamOptions {
                api_key: Some("fixture-api-key".to_string()),
                ..default_stream_options()
            };
            let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
            runtime.block_on(async {
                let mut events = provider.stream(&context, &options).await.unwrap();
                if read_first_event {
                    assert!(matches!(
                        events.next().await,
                        Some(Ok(StreamEvent::Start { .. }))
                    ));
                }
                drop(events);
            });
            server.join().expect("fixture server");
            if read_first_event {
                assert!(
                    (budget.spent() - 0.125).abs() < f64::EPSILON,
                    "the complete JSON bill must survive dropping before public Done"
                );
                assert!(budget.admit().is_ok());
            } else {
                assert!(
                    budget.admit().is_err(),
                    "dropping an accepted audio response before its first poll leaves billing unknown"
                );
            }
        }
    }

    #[test]
    fn compat_supports_usage_in_streaming_false() {
        let provider = OpenAIProvider::new("gpt-4o").with_compat(Some(CompatConfig {
            supports_usage_in_streaming: Some(false),
            ..Default::default()
        }));
        let context = context_with_tools();
        let options = default_stream_options();
        let req = provider.build_request(&context, &options);
        let value = serde_json::to_value(&req).expect("serialize");
        assert_eq!(
            value["stream_options"]["include_usage"], false,
            "include_usage should be false when supports_usage_in_streaming=false"
        );
    }

    #[test]
    fn compat_combined_overrides() {
        let provider = OpenAIProvider::new("custom-model").with_compat(Some(CompatConfig {
            system_role_name: Some("developer".to_string()),
            max_tokens_field: Some("max_completion_tokens".to_string()),
            supports_tools: Some(false),
            supports_usage_in_streaming: Some(false),
            ..Default::default()
        }));
        let context = context_with_tools();
        let options = default_stream_options();
        let req = provider.build_request(&context, &options);
        let value = serde_json::to_value(&req).expect("serialize");
        assert_eq!(value["messages"][0]["role"], "developer");
        assert!(value["max_tokens"].is_null());
        assert_eq!(value["max_completion_tokens"], 1024);
        assert!(value["tools"].is_null());
        assert_eq!(value["stream_options"]["include_usage"], false);
    }

    #[test]
    fn compat_custom_headers_injected_into_stream_request() {
        let mut custom = HashMap::new();
        custom.insert("X-Custom-Tag".to_string(), "test-123".to_string());
        custom.insert("X-Provider-Region".to_string(), "us-east-1".to_string());
        let (base_url, rx) = spawn_test_server(200, "text/event-stream", &success_sse_body());
        let provider = OpenAIProvider::new("gpt-4o")
            .with_base_url(base_url)
            .with_compat(Some(CompatConfig {
                custom_headers: Some(custom),
                ..Default::default()
            }));

        let context = Context {
            system_prompt: None,
            messages: vec![Message::User(crate::model::UserMessage {
                content: UserContent::Text("ping".to_string()),
                timestamp: 0,
            })]
            .into(),
            tools: Vec::new().into(),
        };
        let options = StreamOptions {
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        runtime.block_on(async {
            let mut stream = provider.stream(&context, &options).await.expect("stream");
            while let Some(event) = stream.next().await {
                if matches!(event.expect("stream event"), StreamEvent::Done { .. }) {
                    break;
                }
            }
        });

        let captured = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("captured request");
        assert_eq!(
            captured.headers.get("x-custom-tag").map(String::as_str),
            Some("test-123"),
            "custom header should be present in request"
        );
        assert_eq!(
            captured
                .headers
                .get("x-provider-region")
                .map(String::as_str),
            Some("us-east-1"),
            "custom header should be present in request"
        );
    }

    #[test]
    fn compat_authorization_header_is_used_without_api_key() {
        let mut custom = HashMap::new();
        custom.insert(
            "Authorization".to_string(),
            "Bearer compat-openai-token".to_string(),
        );
        let provider = OpenAIProvider::new("gpt-4o").with_compat(Some(CompatConfig {
            custom_headers: Some(custom),
            ..Default::default()
        }));
        let options = StreamOptions::default();

        let captured =
            run_stream_and_capture_headers_with(provider, &options).expect("captured request");
        assert_eq!(
            captured.headers.get("authorization").map(String::as_str),
            Some("Bearer compat-openai-token")
        );
    }

    #[test]
    fn blank_compat_authorization_header_does_not_override_builtin_api_key() {
        let mut custom = HashMap::new();
        custom.insert("Authorization".to_string(), "   ".to_string());
        let provider = OpenAIProvider::new("gpt-4o").with_compat(Some(CompatConfig {
            custom_headers: Some(custom),
            ..Default::default()
        }));
        let options = StreamOptions {
            api_key: Some("test-openai-key".to_string()),
            ..Default::default()
        };

        let captured =
            run_stream_and_capture_headers_with(provider, &options).expect("captured request");
        assert_eq!(
            captured.headers.get("authorization").map(String::as_str),
            Some("Bearer test-openai-key")
        );
    }

    #[test]
    fn reasoning_only_delta_emits_thinking_events() {
        let events = vec![
            json!({
                "choices": [{
                    "delta": {"reasoning_content": "plan"},
                    "finish_reason": null
                }]
            }),
            json!({
                "choices": [{
                    "delta": {},
                    "finish_reason": "stop"
                }]
            }),
            Value::String("[DONE]".to_string()),
        ];

        let out = collect_events(&events);
        assert!(
            out.iter()
                .any(|event| matches!(event, StreamEvent::ThinkingStart { .. })),
            "expected ThinkingStart for reasoning-only delta"
        );
        assert!(
            out.iter()
                .any(|event| matches!(event, StreamEvent::ThinkingDelta { .. })),
            "expected ThinkingDelta for reasoning-only delta"
        );
        assert!(
            out.iter()
                .any(|event| matches!(event, StreamEvent::ThinkingEnd { .. })),
            "expected ThinkingEnd after finish_reason"
        );
        assert_eq!(collect_thinking_text(&out), "plan");
    }

    #[test]
    fn reasoning_field_aliases_emit_thinking_and_non_strings_are_ignored() {
        for (delta, expected) in [
            (json!({"reasoning": "plan"}), "plan"),
            (json!({"reasoning_text": "plan"}), "plan"),
            // `reasoning_content` wins when a gateway sends more than one.
            (
                json!({"reasoning_content": "kept", "reasoning": "dropped"}),
                "kept",
            ),
            // An empty `reasoning_content` does not hide the alternative.
            (
                json!({"reasoning_content": "", "reasoning": "plan"}),
                "plan",
            ),
        ] {
            let events = vec![
                json!({"choices": [{"delta": delta, "finish_reason": null}]}),
                json!({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
                Value::String("[DONE]".to_string()),
            ];
            let out = collect_events(&events);
            assert_eq!(collect_thinking_text(&out), expected, "{events:?}");
        }

        // A non-string `reasoning` (some gateways echo an object) is not
        // thinking text and must not fail the chunk that carries the answer.
        let events = vec![
            json!({"choices": [{
                "delta": {"content": "answer", "reasoning": {"effort": "high"}},
                "finish_reason": null
            }]}),
            json!({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
            Value::String("[DONE]".to_string()),
        ];
        let out = collect_events(&events);
        assert_eq!(collect_thinking_text(&out), "");
        assert!(
            out.iter().any(
                |event| matches!(event, StreamEvent::TextDelta { delta, .. } if delta == "answer")
            ),
            "the answer text still streams: {out:?}"
        );
    }

    #[test]
    fn reasoning_delta_segmentation_is_lossless() {
        let single = vec![
            json!({
                "choices": [{
                    "delta": {"reasoning_content": "abc"},
                    "finish_reason": null
                }]
            }),
            json!({
                "choices": [{
                    "delta": {},
                    "finish_reason": "stop"
                }]
            }),
            Value::String("[DONE]".to_string()),
        ];

        let split = vec![
            json!({
                "choices": [{
                    "delta": {"reasoning_content": "a"},
                    "finish_reason": null
                }]
            }),
            json!({
                "choices": [{
                    "delta": {"reasoning_content": "bc"},
                    "finish_reason": null
                }]
            }),
            json!({
                "choices": [{
                    "delta": {},
                    "finish_reason": "stop"
                }]
            }),
            Value::String("[DONE]".to_string()),
        ];

        let single_out = collect_events(&single);
        let split_out = collect_events(&split);

        assert_eq!(
            collect_thinking_text(&single_out),
            collect_thinking_text(&split_out),
            "segmenting reasoning deltas should not change final thinking text"
        );
    }

    // ========================================================================
    // Proptest — process_event() fuzz coverage (FUZZ-P1.3)
    // ========================================================================

    mod proptest_process_event {
        use super::*;
        use proptest::prelude::*;

        fn make_state()
        -> StreamState<impl Stream<Item = std::result::Result<Vec<u8>, std::io::Error>> + Unpin>
        {
            let empty = stream::empty::<std::result::Result<Vec<u8>, std::io::Error>>();
            let sse = crate::sse::SseStream::new(Box::pin(empty));
            StreamState::new(sse, "gpt-test".into(), "openai".into(), "openai".into())
        }

        /// Regression for #121: cached prompt tokens must not be double-counted.
        /// `prompt_tokens` includes cached tokens, so `usage.input` must exclude
        /// them (`prompt_tokens - cached_tokens`) while `cache_read` keeps the
        /// cached count, matching the Anthropic convention where
        /// `input + cache_read` reconstructs the full prompt.
        #[test]
        fn cache_heavy_usage_excludes_cache_reads_from_input() {
            let mut state = make_state();
            let chunk = r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":172405,"completion_tokens":40,"total_tokens":172445,"prompt_tokens_details":{"cached_tokens":172288}}}"#;
            state.process_event(chunk).expect("process usage chunk");

            assert_eq!(state.partial.usage.input, 117);
            assert_eq!(state.partial.usage.cache_read, 172_288);
            assert_eq!(state.partial.usage.output, 40);
            assert_eq!(state.partial.usage.total_tokens, 172_445);
            // input + cache_read reconstructs the full prompt token count.
            assert_eq!(
                state.partial.usage.input + state.partial.usage.cache_read,
                172_405
            );
        }

        /// DeepSeek reports the cache-miss count directly; prefer it over
        /// subtraction as the authoritative source for `usage.input`.
        #[test]
        fn deepseek_prompt_cache_miss_tokens_is_authoritative_for_input() {
            let mut state = make_state();
            let chunk = r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1000,"completion_tokens":20,"total_tokens":1020,"prompt_cache_miss_tokens":128,"prompt_tokens_details":{"cached_tokens":872}}}"#;
            state.process_event(chunk).expect("process usage chunk");

            assert_eq!(state.partial.usage.input, 128);
            assert_eq!(state.partial.usage.cache_read, 872);
        }

        /// Guard against underflow: if a provider ever reports more cached
        /// tokens than prompt tokens, `input` saturates to 0 rather than
        /// wrapping around.
        #[test]
        fn cached_greater_than_prompt_saturates_input_to_zero() {
            let mut state = make_state();
            let chunk = r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":5,"total_tokens":105,"prompt_tokens_details":{"cached_tokens":250}}}"#;
            state.process_event(chunk).expect("process usage chunk");

            assert_eq!(state.partial.usage.input, 0);
            assert_eq!(state.partial.usage.cache_read, 250);
        }

        /// gh #221: OpenRouter usage accounting reports the billed `cost`
        /// on the final usage chunk; it must land in `usage.cost.total`
        /// (captured shape: `usage: {…, "cost": 0.0123, "is_byok": false,
        /// "cost_details": {"upstream_inference_cost": …}}`).
        #[test]
        fn openrouter_usage_cost_populates_cost_total() {
            let mut state = make_state();
            let chunk = r#"{"id":"gen-1","choices":[{"delta":{},"finish_reason":"stop","index":0}],"usage":{"prompt_tokens":3624,"completion_tokens":1,"total_tokens":3625,"cost":0.001087,"is_byok":false,"prompt_tokens_details":{"cached_tokens":0},"cost_details":{"upstream_inference_cost":null},"completion_tokens_details":{"reasoning_tokens":0}}}"#;
            state.process_event(chunk).expect("process usage chunk");

            assert_eq!(state.partial.usage.input, 3624);
            assert_eq!(state.partial.usage.output, 1);
            assert!((state.partial.usage.cost.total - 0.001_087).abs() < 1e-12);
        }

        /// Providers that do not report a cost leave `usage.cost` at zero
        /// for the agent to fill from catalog rates.
        #[test]
        fn usage_without_cost_leaves_cost_total_zero() {
            let mut state = make_state();
            let chunk = r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":500,"completion_tokens":10,"total_tokens":510}}"#;
            state.process_event(chunk).expect("process usage chunk");
            assert!(state.partial.usage.cost.total.abs() < f64::EPSILON);
        }

        /// No cache details: `input` equals `prompt_tokens` and `cache_read`
        /// stays zero (no regression for the common uncached case).
        #[test]
        fn usage_without_cache_details_maps_input_directly() {
            let mut state = make_state();
            let chunk = r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":500,"completion_tokens":10,"total_tokens":510}}"#;
            state.process_event(chunk).expect("process usage chunk");

            assert_eq!(state.partial.usage.input, 500);
            assert_eq!(state.partial.usage.cache_read, 0);
        }

        fn small_string() -> impl Strategy<Value = String> {
            prop_oneof![Just(String::new()), "[a-zA-Z0-9_]{1,16}", "[ -~]{0,32}",]
        }

        fn optional_string() -> impl Strategy<Value = Option<String>> {
            prop_oneof![Just(None), small_string().prop_map(Some),]
        }

        fn token_count() -> impl Strategy<Value = u64> {
            prop_oneof![
                5 => 0u64..10_000u64,
                2 => Just(0u64),
                1 => Just(u64::MAX),
                1 => (u64::MAX - 100)..=u64::MAX,
            ]
        }

        fn finish_reason() -> impl Strategy<Value = Option<String>> {
            prop_oneof![
                3 => Just(None),
                1 => Just(Some("stop".to_string())),
                1 => Just(Some("length".to_string())),
                1 => Just(Some("tool_calls".to_string())),
                1 => Just(Some("content_filter".to_string())),
                1 => small_string().prop_map(Some),
            ]
        }

        fn tool_call_index() -> impl Strategy<Value = u32> {
            prop_oneof![
                5 => 0u32..3u32,
                1 => Just(u32::MAX),
                1 => 100u32..200u32,
            ]
        }

        /// Generate valid `OpenAIStreamChunk` JSON.
        fn openai_chunk_json() -> impl Strategy<Value = String> {
            prop_oneof![
                // Text content delta
                3 => (small_string(), finish_reason()).prop_map(|(text, fr)| {
                    let mut choice = serde_json::json!({
                        "delta": {"content": text}
                    });
                    if let Some(reason) = fr {
                        choice["finish_reason"] = serde_json::Value::String(reason);
                    }
                    serde_json::json!({"choices": [choice]}).to_string()
                }),
                // Empty delta (initial or heartbeat)
                2 => Just(r#"{"choices":[{"delta":{}}]}"#.to_string()),
                // Finish-only delta
                2 => finish_reason()
                    .prop_filter_map("some reason", |fr| fr)
                    .prop_map(|reason| {
                        serde_json::json!({
                            "choices": [{"delta": {}, "finish_reason": reason}]
                        })
                        .to_string()
                    }),
                // Tool call delta
                3 => (tool_call_index(), optional_string(), optional_string(), optional_string())
                    .prop_map(|(idx, id, name, args)| {
                        let mut tc = serde_json::json!({"index": idx});
                        if let Some(id) = id { tc["id"] = serde_json::Value::String(id); }
                        let mut func = serde_json::Map::new();
                        if let Some(n) = name { func.insert("name".into(), serde_json::Value::String(n)); }
                        if let Some(a) = args { func.insert("arguments".into(), serde_json::Value::String(a)); }
                        if !func.is_empty() { tc["function"] = serde_json::Value::Object(func); }
                        serde_json::json!({
                            "choices": [{"delta": {"tool_calls": [tc]}}]
                        })
                        .to_string()
                    }),
                // Usage-only chunk (no choices)
                2 => (token_count(), token_count(), token_count()).prop_map(|(prompt, compl, total)| {
                    serde_json::json!({
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt,
                            "completion_tokens": compl,
                            "total_tokens": total
                        }
                    })
                    .to_string()
                }),
                // Error chunk
                1 => small_string().prop_map(|msg| {
                    serde_json::json!({
                        "choices": [],
                        "error": {"message": msg}
                    })
                    .to_string()
                }),
                // Empty choices
                1 => Just(r#"{"choices":[]}"#.to_string()),
            ]
        }

        /// Chaos — arbitrary JSON strings.
        fn chaos_json() -> impl Strategy<Value = String> {
            prop_oneof![
                Just(String::new()),
                Just("{}".to_string()),
                Just("[]".to_string()),
                Just("null".to_string()),
                Just("{".to_string()),
                Just(r#"{"choices":"not_array"}"#.to_string()),
                Just(r#"{"choices":[{"delta":null}]}"#.to_string()),
                "[a-z_]{1,20}".prop_map(|t| format!(r#"{{"type":"{t}"}}"#)),
                "[ -~]{0,64}",
            ]
        }

        proptest! {
            #![proptest_config(ProptestConfig {
                cases: 256,
                max_shrink_iters: 100,
                .. ProptestConfig::default()
            })]

            #[test]
            fn process_event_valid_never_panics(data in openai_chunk_json()) {
                let mut state = make_state();
                let _ = state.process_event(&data);
            }

            #[test]
            fn process_event_chaos_never_panics(data in chaos_json()) {
                let mut state = make_state();
                let _ = state.process_event(&data);
            }

            #[test]
            fn process_event_sequence_never_panics(
                events in prop::collection::vec(openai_chunk_json(), 1..8)
            ) {
                let mut state = make_state();
                for event in &events {
                    let _ = state.process_event(event);
                }
            }

            #[test]
            fn process_event_mixed_sequence_never_panics(
                events in prop::collection::vec(
                    prop_oneof![openai_chunk_json(), chaos_json()],
                    1..12
                )
            ) {
                let mut state = make_state();
                for event in &events {
                    let _ = state.process_event(event);
                }
            }
        }
    }
}

// ============================================================================
// Fuzzing support
// ============================================================================

#[cfg(feature = "fuzzing")]
pub mod fuzz {
    use super::*;
    use futures::stream;
    use std::pin::Pin;

    type FuzzStream =
        Pin<Box<futures::stream::Empty<std::result::Result<Vec<u8>, std::io::Error>>>>;

    /// Opaque wrapper around the OpenAI stream processor state.
    pub struct Processor(StreamState<FuzzStream>);

    impl Default for Processor {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Processor {
        /// Create a fresh processor with default state.
        pub fn new() -> Self {
            let empty = stream::empty::<std::result::Result<Vec<u8>, std::io::Error>>();
            Self(StreamState::new(
                crate::sse::SseStream::new(Box::pin(empty)),
                "gpt-fuzz".into(),
                "openai".into(),
                "openai".into(),
            ))
        }

        /// Feed one SSE data payload and return any emitted `StreamEvent`s.
        pub fn process_event(&mut self, data: &str) -> crate::error::Result<Vec<StreamEvent>> {
            self.0.process_event(data)?;
            Ok(self.0.pending_events.drain(..).collect())
        }
    }
}

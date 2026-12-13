//! GitLab Duo provider implementation.
//!
//! GitLab Duo uses the `/api/v4/chat/completions` endpoint with a proprietary
//! request/response format (NOT OpenAI-compatible).
//!
//! Authentication is via a GitLab Personal Access Token (PAT) or OAuth token
//! passed as `Authorization: Bearer <token>`.
//!
//! Self-hosted GitLab instances are supported via a configurable base URL
//! (defaults to `https://gitlab.com`).
//!
//! bd-3uqg.3.5

use crate::error::{Error, Result};
use crate::http::client::{Client, effective_default_request_timeout};
use crate::model::{
    AssistantMessage, BillingUsage, ContentBlock, Message, StopReason, StreamEvent, TextContent,
    Usage, UserContent,
};
use crate::models::CompatConfig;
use crate::provider::{Context, Provider, StreamOptions};
use async_trait::async_trait;
use futures::Stream;
use futures::stream;
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

// ── Constants ────────────────────────────────────────────────────

/// Default GitLab instance base URL.
const DEFAULT_GITLAB_BASE: &str = "https://gitlab.com";

/// Chat completions API path.
const CHAT_API_PATH: &str = "/api/v4/chat/completions";

/// GitLab Chat returns one finite JSON string rather than an SSE stream. Keep
/// both success and error collection far below the generic 50 MiB HTTP-client
/// ceiling so a misbehaving endpoint cannot turn diagnostics into an allocation
/// sink.
const MAX_GITLAB_SUCCESS_BODY_BYTES: usize = 8 * 1024 * 1024;
const MAX_GITLAB_ERROR_BODY_BYTES: usize = 64 * 1024;
const MAX_GITLAB_ERROR_DIAGNOSTIC_BYTES: usize = 4 * 1024;
const MAX_GITLAB_REQUEST_BODY_BYTES: usize = 8 * 1024 * 1024;
const MAX_GITLAB_REQUEST_TEXT_BYTES: usize = 8 * 1024 * 1024;
const MAX_GITLAB_CONTEXT_ITEMS: usize = 4096;
const MAX_GITLAB_REQUEST_JSON_DEPTH: usize = 128;
// Every serialized JSON node occupies at least one byte. This work bound
// cannot reject a value that fits the existing request text allowance.
const MAX_GITLAB_REQUEST_JSON_NODES: usize = MAX_GITLAB_REQUEST_TEXT_BYTES;
const MAX_GITLAB_HEADER_BYTES: usize = 64 * 1024;
const MAX_GITLAB_HEADER_COUNT: usize = 100;

// ── Request types ────────────────────────────────────────────────

/// GitLab Duo Chat request body.
#[derive(Debug, Serialize)]
pub struct GitLabChatRequest {
    /// The user's question/prompt.
    content: String,
    /// Reset GitLab's authenticated server-side chat history around this
    /// request so independent Pi sessions cannot contaminate each other.
    with_clean_history: bool,
    /// Additional context items (files, MRs, issues).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    additional_context: Vec<GitLabContextItem>,
}

/// A context item attached to a GitLab Chat request.
#[derive(Debug, Serialize)]
struct GitLabContextItem {
    /// Category: "file", "merge_request", "issue", "snippet".
    category: String,
    /// Identifier for the context item.
    id: String,
    /// Content of the context item.
    content: String,
}

#[derive(Debug, Deserialize)]
struct GitLabReportedUsage {
    #[serde(alias = "prompt_tokens")]
    input_tokens: u64,
    #[serde(alias = "completion_tokens")]
    output_tokens: u64,
    #[serde(default, deserialize_with = "deserialize_gitlab_token_total")]
    total_tokens: Option<u64>,
}

fn deserialize_gitlab_token_total<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    u64::deserialize(deserializer).map(Some)
}

#[derive(Default)]
struct GitLabUsageEnvelope {
    usage: Option<Box<serde_json::value::RawValue>>,
    duplicate_usage: bool,
}

impl<'de> Deserialize<'de> for GitLabUsageEnvelope {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct EnvelopeVisitor;

        impl<'de> serde::de::Visitor<'de> for EnvelopeVisitor {
            type Value = GitLabUsageEnvelope;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a GitLab Chat response object")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut envelope = GitLabUsageEnvelope::default();
                while let Some(key) = map.next_key::<String>()? {
                    if key == "usage" {
                        if envelope.usage.is_some() {
                            envelope.duplicate_usage = true;
                            map.next_value::<serde::de::IgnoredAny>()?;
                        } else {
                            // Retain even null so a repeated key cannot erase
                            // the earlier bill or become an omitted estimate.
                            envelope.usage = Some(map.next_value()?);
                        }
                    } else {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(envelope)
            }
        }

        deserializer.deserialize_map(EnvelopeVisitor)
    }
}

/// Decode acknowledged billing independently of tool and content admission.
/// A gateway can charge for a reply whose local tool batch must be refused.
/// Ambiguous or malformed usage must quarantine the spend account instead of
/// becoming a retryable response error with a fabricated zero-dollar bill.
fn gitlab_reported_usage(text: &str) -> Option<Usage> {
    let envelope = serde_json::from_str::<GitLabUsageEnvelope>(text).ok()?;
    let unavailable = |reason: &str| Usage {
        billing: Some(BillingUsage::Unavailable {
            reason: reason.to_string(),
        }),
        ..Usage::default()
    };
    if envelope.duplicate_usage {
        return Some(unavailable("GitLab Chat reported duplicate usage metadata"));
    }
    let raw = envelope.usage?;
    if !raw.get().trim_start().starts_with('{') {
        return Some(unavailable("GitLab Chat reported non-object token usage"));
    }
    // Typed decoding rejects repeated fields, including an alias paired with
    // its canonical name, without exposing untrusted values in diagnostics.
    let Ok(usage) = serde_json::from_str::<GitLabReportedUsage>(raw.get()) else {
        return Some(unavailable("GitLab Chat reported invalid token usage"));
    };
    let Some(total) = usage.input_tokens.checked_add(usage.output_tokens) else {
        return Some(unavailable("GitLab Chat reported overflowing token usage"));
    };
    if usage.total_tokens.is_some_and(|reported| reported != total) {
        return Some(unavailable("GitLab Chat reported inconsistent token usage"));
    }
    Some(Usage {
        input: usage.input_tokens,
        output: usage.output_tokens,
        total_tokens: total,
        ..Usage::default()
    })
}

#[derive(Debug, Deserialize)]
struct GitLabReportedToolCall {
    #[serde(default)]
    id: Option<String>,
    name: String,
    #[serde(default = "empty_tool_arguments")]
    arguments: serde_json::Value,
}

fn empty_tool_arguments() -> serde_json::Value {
    serde_json::json!({})
}

/// GitLab Chat response wrapper used by some self-hosted / AI Gateway versions.
#[derive(Debug, Deserialize)]
struct GitLabChatResponse {
    /// The generated response text.
    #[serde(default)]
    response: String,
    /// Alternative: some GitLab versions return content directly.
    #[serde(default)]
    content: String,
    #[serde(default)]
    tool_calls: Vec<GitLabReportedToolCall>,
}

struct ParsedGitLabPayload {
    text: String,
    reported_tool_calls: Vec<crate::model::ToolCall>,
}

fn gitlab_json_response_error(error: serde_json::Error) -> Error {
    Error::provider(
        "gitlab",
        format!(
            "Invalid GitLab Chat JSON success response at line {}, column {}",
            error.line(),
            error.column()
        ),
    )
}

fn parse_gitlab_payload(
    text: &str,
    allowed_tools: &std::collections::HashSet<String>,
) -> Result<ParsedGitLabPayload> {
    // Check the original bytes before Value can discard a repeated field.
    serde_json::from_str::<super::openai::UniqueToolArgumentKeys>(text)
        .map_err(gitlab_json_response_error)?;
    let value =
        serde_json::from_str::<serde_json::Value>(text).map_err(gitlab_json_response_error)?;
    match value {
        serde_json::Value::String(response) => {
            if response.trim().is_empty() {
                return Err(Error::provider(
                    "gitlab",
                    "GitLab Chat returned an empty success response",
                ));
            }
            Ok(ParsedGitLabPayload {
                text: response,
                reported_tool_calls: Vec::new(),
            })
        }
        value @ serde_json::Value::Object(_) => {
            let parsed: GitLabChatResponse = serde_json::from_value(value).map_err(|_| {
                // Type errors can quote arbitrary response strings, including
                // echoed credentials. Keep payload values out of diagnostics.
                Error::provider("gitlab", "Unsupported GitLab Chat response object")
            })?;
            let response_text = if parsed.response.trim().is_empty() {
                parsed.content
            } else {
                parsed.response
            };
            let mut reported_tool_calls = Vec::new();
            for (idx, tc) in parsed.tool_calls.into_iter().enumerate() {
                let trimmed_name = tc.name.trim();
                if trimmed_name.is_empty() || !allowed_tools.contains(trimmed_name) {
                    continue;
                }
                let invalid_arguments = || {
                    Error::provider(
                        "gitlab",
                        format!(
                            "PI_TOOL_CALL_PROTOCOL: invalid GitLab tool arguments at index {idx}: arguments must be a JSON object; local tool batch withheld"
                        ),
                    )
                };
                let args = match tc.arguments {
                    val @ serde_json::Value::Object(_) => val,
                    serde_json::Value::String(raw) if !raw.trim().is_empty() => {
                        super::openai::parse_final_tool_arguments(&raw)
                            .map_err(|_| invalid_arguments())?
                    }
                    _ => return Err(invalid_arguments()),
                };
                reported_tool_calls.push(crate::model::ToolCall {
                    id: tc
                        .id
                        .map(|id| id.trim().to_string())
                        .filter(|id| !id.is_empty())
                        .unwrap_or_else(|| format!("gitlab_call_{}", idx + 1)),
                    name: trimmed_name.to_string(),
                    arguments: args,
                    thought_signature: None,
                });
            }
            if response_text.trim().is_empty() && reported_tool_calls.is_empty() {
                return Err(Error::provider(
                    "gitlab",
                    "GitLab Chat returned an empty success response",
                ));
            }
            Ok(ParsedGitLabPayload {
                text: response_text,
                reported_tool_calls,
            })
        }
        _ => Err(Error::provider(
            "gitlab",
            "Unsupported GitLab Chat success response shape",
        )),
    }
}

/// Some gateways repeat native calls inside the textual bridge. One call ID
/// names one invocation: accept an exact repeat once, but never guess which
/// payload a conflicting ID meant. Validate the whole batch before emitting
/// any events so a later malformed peer cannot authorize earlier tool work.
fn merge_tool_calls(
    reported: Vec<crate::model::ToolCall>,
    prompt: Vec<crate::model::ToolCall>,
) -> Result<Vec<crate::model::ToolCall>> {
    let mut calls: Vec<crate::model::ToolCall> = Vec::new();
    let mut call_indices: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    for (index, call) in reported.into_iter().chain(prompt).enumerate() {
        match call_indices.entry(call.id.clone()) {
            std::collections::hash_map::Entry::Occupied(entry) => {
                let previous = &calls[*entry.get()];
                if previous.name != call.name || previous.arguments != call.arguments {
                    return Err(Error::provider(
                        "gitlab",
                        format!(
                            "PI_TOOL_CALL_PROTOCOL: conflicting GitLab tool call ID at index {index}; local tool batch withheld"
                        ),
                    ));
                }
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(calls.len());
                calls.push(call);
            }
        }
    }
    Ok(calls)
}

#[cfg(test)]
fn parse_gitlab_response(text: &str) -> Result<String> {
    parse_gitlab_payload(text, &std::collections::HashSet::new()).map(|p| p.text)
}

fn validate_request_rewrite(
    value: serde_json::Value,
) -> std::result::Result<serde_json::Value, String> {
    let value = super::validate_streamed_json_rewrite(
        value,
        &["content"],
        &[],
        &[("with_clean_history", serde_json::Value::Bool(true))],
    )?;
    if value
        .get("content")
        .and_then(serde_json::Value::as_str)
        .is_none_or(|content| content.trim().is_empty())
    {
        return Err("GitLab request content must contain non-whitespace text".to_string());
    }
    Ok(value)
}

fn push_error_secret(secrets: &mut Vec<String>, value: &str, authorization: bool) {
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

const fn is_bidi_control(character: char) -> bool {
    matches!(
        character,
        '\u{061c}'
            | '\u{200e}'
            | '\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2066}'..='\u{2069}'
    )
}

fn escape_untrusted_diagnostic(text: &str, max_bytes: usize) -> String {
    const TRUNCATION_MARKER: &str = "...[truncated]";
    let mut escaped = String::with_capacity(text.len().min(max_bytes));
    for character in text.chars() {
        let rendered = if character.is_control()
            || is_bidi_control(character)
            || matches!(character, '\u{2028}' | '\u{2029}')
        {
            character.escape_unicode().to_string()
        } else {
            character.to_string()
        };
        if rendered.len() > max_bytes.saturating_sub(escaped.len()) {
            let available = max_bytes.saturating_sub(TRUNCATION_MARKER.len());
            while escaped.len() > available {
                escaped.pop();
            }
            escaped.push_str(&TRUNCATION_MARKER[..TRUNCATION_MARKER.len().min(max_bytes)]);
            break;
        }
        escaped.push_str(&rendered);
    }
    escaped
}

struct BoundedJsonWriter {
    bytes: Vec<u8>,
    max_bytes: usize,
    exceeded: bool,
}

impl BoundedJsonWriter {
    fn new(max_bytes: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(max_bytes.min(8192)),
            max_bytes,
            exceeded: false,
        }
    }
}

impl std::io::Write for BoundedJsonWriter {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        if buffer.len() > self.max_bytes.saturating_sub(self.bytes.len()) {
            self.exceeded = true;
            return Err(std::io::Error::other(
                "GitLab request body exceeds configured limit",
            ));
        }
        self.bytes.extend_from_slice(buffer);
        Ok(buffer.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn serialize_json_bounded<T: Serialize + ?Sized>(value: &T, max_bytes: usize) -> Result<Vec<u8>> {
    let mut writer = BoundedJsonWriter::new(max_bytes);
    if let Err(err) = serde_json::to_writer(&mut writer, value) {
        if writer.exceeded {
            return Err(Error::provider(
                "gitlab",
                format!("GitLab Chat request body exceeds the {max_bytes}-byte limit"),
            ));
        }
        return Err(Error::provider(
            "gitlab",
            format!("Failed to serialize request: {err}"),
        ));
    }
    Ok(writer.bytes)
}

fn serialize_request_bounded<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>> {
    serialize_json_bounded(value, MAX_GITLAB_REQUEST_BODY_BYTES)
}

fn redacted_gitlab_error_body(
    body: &str,
    api_key: &str,
    headers: &std::collections::HashMap<String, String>,
) -> String {
    let mut secrets = Vec::with_capacity(headers.len().saturating_add(1));
    push_error_secret(&mut secrets, api_key, false);
    for (name, value) in headers {
        push_error_secret(
            &mut secrets,
            value,
            name.eq_ignore_ascii_case("authorization")
                || name.eq_ignore_ascii_case("proxy-authorization"),
        );
    }
    let secret_refs = secrets.iter().map(String::as_str).collect::<Vec<_>>();
    let redacted = crate::auth::redact_known_secrets_bounded(
        body,
        &secret_refs,
        MAX_GITLAB_ERROR_DIAGNOSTIC_BYTES,
    );
    escape_untrusted_diagnostic(&redacted, MAX_GITLAB_ERROR_DIAGNOSTIC_BYTES)
}

async fn apply_overall_deadline<T, F>(operation: F, timeout: Option<Duration>) -> Result<T>
where
    F: Future<Output = Result<T>>,
{
    let Some(timeout) = timeout else {
        return operation.await;
    };
    asupersync::time::timeout(asupersync::time::wall_now(), timeout, Box::pin(operation))
        .await
        .map_err(|_| {
            Error::provider(
                "gitlab",
                format!(
                    "GitLab Chat request timed out after the configured {timeout:?} overall deadline"
                ),
            )
        })?
}

fn user_content_text(content: &UserContent) -> String {
    match content {
        UserContent::Text(text) => text.clone(),
        UserContent::Blocks(blocks) => blocks
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text(text) => Some(text.text.clone()),
                ContentBlock::Media(media) => Some(media.placeholder()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

fn text_block_bytes<'a>(blocks: impl Iterator<Item = &'a ContentBlock>) -> usize {
    let mut total = 0usize;
    let mut text_blocks = 0usize;
    for block in blocks {
        let len = match block {
            ContentBlock::Text(text) => text.text.len(),
            ContentBlock::Media(media) => "[media omitted: "
                .len()
                .saturating_add(media.name.as_deref().unwrap_or("unnamed").len())
                .saturating_add(", ".len())
                .saturating_add(media.mime_type.len())
                .saturating_add(", ".len())
                .saturating_add(crate::model::format_media_size(media.decoded_size_bytes()).len())
                .saturating_add("]".len()),
            _ => continue,
        };
        if text_blocks > 0 {
            total = total.saturating_add(1);
        }
        total = total.saturating_add(len);
        text_blocks = text_blocks.saturating_add(1);
    }
    total
}

fn user_content_text_bytes(content: &UserContent) -> usize {
    match content {
        UserContent::Text(text) => text.len(),
        UserContent::Blocks(blocks) => text_block_bytes(blocks.iter()),
    }
}

fn charge_request_text(total: &mut usize, bytes: usize) -> Result<()> {
    *total = total.saturating_add(bytes);
    if *total > MAX_GITLAB_REQUEST_TEXT_BYTES {
        return Err(Error::provider(
            "gitlab",
            format!(
                "GitLab Chat request text exceeds the {MAX_GITLAB_REQUEST_TEXT_BYTES}-byte limit"
            ),
        ));
    }
    Ok(())
}

/// Count the serialized form without first allocating it. The surrounding
/// request shares this budget with ordinary text and framing.
struct RequestTextCounter<'a> {
    total: &'a mut usize,
    exceeded: bool,
}

impl std::io::Write for RequestTextCounter<'_> {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        if buffer.len() > MAX_GITLAB_REQUEST_TEXT_BYTES.saturating_sub(*self.total) {
            self.exceeded = true;
            return Err(std::io::Error::other(
                "GitLab request text exceeds configured limit",
            ));
        }
        *self.total += buffer.len();
        Ok(buffer.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn charge_request_json<T: Serialize + ?Sized>(total: &mut usize, value: &T) -> Result<()> {
    let mut writer = RequestTextCounter {
        total,
        exceeded: false,
    };
    if let Err(err) = serde_json::to_writer(&mut writer, value) {
        if writer.exceeded {
            return Err(Error::provider(
                "gitlab",
                format!(
                    "GitLab Chat request text exceeds the {MAX_GITLAB_REQUEST_TEXT_BYTES}-byte limit"
                ),
            ));
        }
        return Err(Error::provider(
            "gitlab",
            format!("Failed to serialize request text: {err}"),
        ));
    }
    Ok(())
}

/// Programmatically supplied schemas and arguments need not have passed
/// serde_json's deserialization depth guard. Inspect borrowed nodes before
/// recursive serialization or cloning; this traversal is itself depth bounded.
fn validate_request_json_shape(
    value: &serde_json::Value,
    depth: usize,
    remaining_nodes: &mut usize,
) -> Result<()> {
    if depth > MAX_GITLAB_REQUEST_JSON_DEPTH {
        return Err(Error::provider(
            "gitlab",
            format!(
                "GitLab Chat request exceeds the {MAX_GITLAB_REQUEST_JSON_DEPTH}-level JSON nesting limit"
            ),
        ));
    }
    *remaining_nodes = remaining_nodes.checked_sub(1).ok_or_else(|| {
        Error::provider(
            "gitlab",
            format!(
                "GitLab Chat request exceeds the {MAX_GITLAB_REQUEST_JSON_NODES}-node JSON limit"
            ),
        )
    })?;
    match value {
        serde_json::Value::Array(items) => {
            for item in items {
                validate_request_json_shape(item, depth + 1, remaining_nodes)?;
            }
        }
        serde_json::Value::Object(fields) => {
            for item in fields.values() {
                validate_request_json_shape(item, depth + 1, remaining_nodes)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn charge_prompt_tool_instructions(
    total: &mut usize,
    tools: &[crate::provider::ToolDef],
    remaining_nodes: &mut usize,
) -> Result<()> {
    if tools.is_empty() {
        return Ok(());
    }
    #[derive(Serialize)]
    struct BorrowedTool<'a> {
        description: &'a str,
        name: &'a str,
        parameters: &'a serde_json::Value,
    }

    charge_request_text(
        total,
        crate::provider::PROMPT_TOOL_INSTRUCTIONS_OVERHEAD_BYTES + 2,
    )?;
    for (index, tool) in tools.iter().enumerate() {
        if index > 0 {
            charge_request_text(total, 1)?;
        }
        validate_request_json_shape(&tool.parameters, 0, remaining_nodes)?;
        charge_request_json(
            total,
            &BorrowedTool {
                description: &tool.description,
                name: &tool.name,
                parameters: &tool.parameters,
            },
        )?;
    }
    Ok(())
}

fn charge_assistant_text(
    total: &mut usize,
    assistant: &AssistantMessage,
    remaining_nodes: &mut usize,
) -> Result<()> {
    let mut has_part = false;
    for block in &assistant.content {
        let included = match block {
            ContentBlock::Text(text) => !text.text.trim().is_empty(),
            ContentBlock::ToolCall(_) => true,
            _ => false,
        };
        if !included {
            continue;
        }
        charge_request_text(total, if has_part { 1 } else { "[Assistant]: ".len() })?;
        has_part = true;
        match block {
            ContentBlock::Text(text) => charge_request_text(total, text.text.len())?,
            ContentBlock::ToolCall(call) => {
                validate_request_json_shape(&call.arguments, 0, remaining_nodes)?;
                charge_request_text(
                    total,
                    crate::provider::PI_TOOL_CALL_OPEN.len()
                        + r#"{"id":,"name":,"arguments":}"#.len()
                        + crate::provider::PI_TOOL_CALL_CLOSE.len(),
                )?;
                charge_request_json(total, &call.id)?;
                charge_request_json(total, &call.name)?;
                charge_request_json(total, &call.arguments)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn charge_tool_result_text(
    total: &mut usize,
    tool_result: &crate::model::ToolResultMessage,
) -> Result<()> {
    charge_request_text(
        total,
        "[ToolResult id="
            .len()
            .saturating_add(tool_result.tool_call_id.len())
            .saturating_add(" name=".len())
            .saturating_add(tool_result.tool_name.len())
            .saturating_add(" is_error=".len())
            .saturating_add(if tool_result.is_error { 4 } else { 5 })
            .saturating_add("]: ".len())
            .saturating_add(text_block_bytes(
                tool_result
                    .content
                    .iter()
                    .filter(|block| matches!(block, ContentBlock::Text(_))),
            )),
    )
}

fn push_context_item(
    additional_context: &mut Vec<GitLabContextItem>,
    item: GitLabContextItem,
) -> Result<()> {
    if additional_context.len() >= MAX_GITLAB_CONTEXT_ITEMS {
        return Err(Error::provider(
            "gitlab",
            format!(
                "GitLab Chat request exceeds the {MAX_GITLAB_CONTEXT_ITEMS}-item context limit"
            ),
        ));
    }
    additional_context.push(item);
    Ok(())
}

fn batch_response_events(message: AssistantMessage) -> Vec<Result<StreamEvent>> {
    // `Start.partial` represents the state before deltas are applied. Including
    // the final content here would make consumers that accumulate deltas render
    // every GitLab response twice.
    let mut partial = message.clone();
    partial.content.clear();
    let stop_reason = message.stop_reason;

    let mut events = vec![Ok(StreamEvent::Start { partial })];
    for (content_index, block) in message.content.iter().enumerate() {
        match block {
            ContentBlock::Text(text) => {
                events.push(Ok(StreamEvent::TextStart { content_index }));
                events.push(Ok(StreamEvent::TextDelta {
                    content_index,
                    delta: text.text.clone(),
                }));
                events.push(Ok(StreamEvent::TextEnd {
                    content_index,
                    content: text.text.clone(),
                }));
            }
            ContentBlock::ToolCall(tool_call) => {
                let args_json = serde_json::to_string(&tool_call.arguments)
                    .unwrap_or_else(|_| "{}".to_string());
                events.push(Ok(StreamEvent::ToolCallStart {
                    content_index,
                    id: tool_call.id.clone(),
                    name: tool_call.name.clone(),
                }));
                events.push(Ok(StreamEvent::ToolCallDelta {
                    content_index,
                    delta: args_json,
                }));
                events.push(Ok(StreamEvent::ToolCallEnd {
                    content_index,
                    tool_call: tool_call.clone(),
                }));
            }
            _ => {}
        }
    }
    events.push(Ok(StreamEvent::Done {
        reason: stop_reason,
        message,
    }));
    events
}

// ── Provider ─────────────────────────────────────────────────────

/// GitLab Duo provider.
pub struct GitLabProvider {
    /// HTTP client.
    client: Client,
    /// Model identifier.
    model: String,
    /// GitLab instance base URL (e.g., `https://gitlab.com` or `https://gitlab.example.com`).
    base_url: String,
    /// Provider name for event attribution.
    provider_name: String,
    /// Catalog headers used by self-hosted GitLab and authenticated gateways.
    compat: Option<CompatConfig>,
}

impl GitLabProvider {
    /// Create a new GitLab Duo provider.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            model: model.into(),
            base_url: DEFAULT_GITLAB_BASE.to_string(),
            provider_name: "gitlab".to_string(),
            compat: None,
        }
    }

    /// Set the GitLab instance base URL (for self-hosted).
    #[must_use]
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        let url = url.into();
        let trimmed = url.trim();
        if !trimmed.is_empty() {
            self.base_url = trimmed.to_string();
        }
        self
    }

    /// Set the provider name for event attribution.
    #[must_use]
    pub fn with_provider_name(mut self, name: impl Into<String>) -> Self {
        self.provider_name = name.into();
        self
    }

    /// Attach catalog request headers.
    #[must_use]
    pub fn with_compat(mut self, compat: Option<CompatConfig>) -> Self {
        self.compat = compat;
        self
    }

    /// Inject a custom HTTP client (for testing / VCR).
    #[must_use]
    pub fn with_client(mut self, client: Client) -> Self {
        self.client = client;
        self
    }

    fn request_headers(
        &self,
        options: &StreamOptions,
    ) -> Result<std::collections::HashMap<String, String>> {
        let compatibility = self
            .compat
            .as_ref()
            .and_then(|compat| compat.custom_headers.as_ref());
        let mut bytes = 0usize;
        for layer in compatibility
            .into_iter()
            .chain(std::iter::once(&options.headers))
        {
            if layer.len() > MAX_GITLAB_HEADER_COUNT {
                return Err(Error::config(
                    "GitLab custom headers exceed the header count limit",
                ));
            }
            for (name, value) in layer {
                bytes = bytes.saturating_add(name.len()).saturating_add(value.len());
                if bytes > MAX_GITLAB_HEADER_BYTES {
                    return Err(Error::config(
                        "GitLab custom headers exceed the 64 KiB byte limit",
                    ));
                }
            }
        }
        let headers =
            super::resolve_request_headers(compatibility, &options.headers, &["authorization"])?;
        for (name, value) in &headers {
            // The adapter owns the JSON body and the configured endpoint.
            // Caller headers may not redefine their routing or wire framing.
            let valid = match name.as_str() {
                "content-type" => value.split(';').next().is_some_and(|media_type| {
                    media_type.trim().eq_ignore_ascii_case("application/json")
                }),
                "content-length" | "transfer-encoding" | "content-encoding" | "host" => false,
                _ => true,
            };
            if !valid {
                return Err(Error::config(format!(
                    "GitLab request header {name:?} conflicts with the configured endpoint or JSON framing"
                )));
            }
        }
        Ok(headers)
    }

    /// Build the chat completions URL.
    fn chat_url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        format!("{base}{CHAT_API_PATH}")
    }

    /// Build a GitLab Chat request from the agent context.
    #[allow(clippy::too_many_lines)]
    pub fn build_request(context: &Context<'_>) -> Result<GitLabChatRequest> {
        let primary_index = context
            .messages
            .iter()
            .rposition(|msg| match msg {
                Message::User(_) => true,
                Message::Custom(custom) => !custom.content.trim().is_empty(),
                _ => false,
            })
            .ok_or_else(|| Error::provider("gitlab", "GitLab Chat requires a user text message"))?;
        // An appended extension instruction must not turn an unsupported user
        // attachment into silently discarded history.
        let latest_user_input = context.messages.iter().rev().find_map(|msg| match msg {
            Message::User(user) => Some(&user.content),
            _ => None,
        });
        if let Some(UserContent::Blocks(blocks)) = latest_user_input
            && blocks
                .iter()
                .any(|block| !matches!(block, ContentBlock::Text(_)))
        {
            return Err(Error::provider(
                "gitlab",
                "GitLab Chat does not support non-text blocks in the latest user message",
            ));
        }
        let mut request_text_bytes = 0usize;
        let mut remaining_json_nodes = MAX_GITLAB_REQUEST_JSON_NODES;
        let has_trailing_tool_turns = context.messages[primary_index + 1..]
            .iter()
            .any(|msg| matches!(msg, Message::Assistant(_) | Message::ToolResult(_)));
        let mut primary_text = None;
        let mut additional_context = Vec::new();

        if let Some(system) = &context.system_prompt {
            charge_request_text(
                &mut request_text_bytes,
                "[System]: ".len().saturating_add(system.len()),
            )?;
            push_context_item(
                &mut additional_context,
                GitLabContextItem {
                    category: "file".to_string(),
                    id: "system-prompt".to_string(),
                    content: format!("[System]: {system}"),
                },
            )?;
        }

        if !context.tools.is_empty() {
            charge_prompt_tool_instructions(
                &mut request_text_bytes,
                &context.tools,
                &mut remaining_json_nodes,
            )?;
            let tool_instructions =
                crate::provider::format_prompt_tool_instructions(&context.tools);
            push_context_item(
                &mut additional_context,
                GitLabContextItem {
                    category: "file".to_string(),
                    id: "pi-tool-definitions".to_string(),
                    content: tool_instructions,
                },
            )?;
        }

        for (i, msg) in context.messages.iter().enumerate() {
            let text = match msg {
                Message::User(user) => {
                    charge_request_text(
                        &mut request_text_bytes,
                        user_content_text_bytes(&user.content),
                    )?;
                    user_content_text(&user.content)
                }
                Message::Custom(custom) => {
                    if custom.content.trim().is_empty() {
                        continue;
                    }
                    charge_request_text(&mut request_text_bytes, custom.content.len())?;
                    custom.content.clone()
                }
                Message::Assistant(asst_msg) => {
                    charge_assistant_text(
                        &mut request_text_bytes,
                        asst_msg,
                        &mut remaining_json_nodes,
                    )?;
                    let mut parts = Vec::new();
                    for block in &asst_msg.content {
                        match block {
                            ContentBlock::Text(t) if !t.text.trim().is_empty() => {
                                parts.push(t.text.clone());
                            }
                            ContentBlock::ToolCall(tc) => {
                                let args = serde_json::to_string(&tc.arguments)
                                    .unwrap_or_else(|_| "{}".to_string());
                                parts.push(format!(
                                    "{}{{\"id\":{},\"name\":{},\"arguments\":{args}}}{}",
                                    crate::provider::PI_TOOL_CALL_OPEN,
                                    serde_json::to_string(&tc.id)
                                        .unwrap_or_else(|_| "\"call\"".to_string()),
                                    serde_json::to_string(&tc.name)
                                        .unwrap_or_else(|_| "\"tool\"".to_string()),
                                    crate::provider::PI_TOOL_CALL_CLOSE,
                                ));
                            }
                            _ => {}
                        }
                    }
                    let text = parts.join("\n");
                    if !text.trim().is_empty() {
                        let rendered = format!("[Assistant]: {text}");
                        push_context_item(
                            &mut additional_context,
                            GitLabContextItem {
                                category: "file".to_string(),
                                id: format!("message-{i}"),
                                content: rendered,
                            },
                        )?;
                    }
                    continue;
                }
                Message::ToolResult(tool_result) => {
                    charge_tool_result_text(&mut request_text_bytes, tool_result)?;
                    let body = tool_result
                        .content
                        .iter()
                        .filter_map(|block| match block {
                            ContentBlock::Text(t) => Some(t.text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    let rendered = format!(
                        "[ToolResult id={} name={} is_error={}]: {}",
                        tool_result.tool_call_id, tool_result.tool_name, tool_result.is_error, body
                    );
                    push_context_item(
                        &mut additional_context,
                        GitLabContextItem {
                            category: "file".to_string(),
                            id: format!("message-{i}"),
                            content: rendered,
                        },
                    )?;
                    continue;
                }
            };
            if text.trim().is_empty() {
                if i == primary_index {
                    return Err(Error::provider(
                        "gitlab",
                        "GitLab Chat requires non-empty text in the latest user message",
                    ));
                }
            } else if i == primary_index && !has_trailing_tool_turns {
                primary_text = Some(text);
            } else {
                charge_request_text(&mut request_text_bytes, "[User]: ".len())?;
                push_context_item(
                    &mut additional_context,
                    GitLabContextItem {
                        category: "file".to_string(),
                        id: format!("message-{i}"),
                        content: format!("[User]: {text}"),
                    },
                )?;
            }
        }

        let content = if let Some(text) = primary_text {
            text
        } else {
            let continuation = "Continue solving the user's request using the tool execution results in additional_context. Emit <pi_tool_call> if another tool step is required, or provide the final answer.".to_string();
            charge_request_text(&mut request_text_bytes, continuation.len())?;
            continuation
        };

        Ok(GitLabChatRequest {
            content,
            with_clean_history: true,
            additional_context,
        })
    }

    async fn stream_with_timeout(
        &self,
        context: &Context<'_>,
        options: &StreamOptions,
        overall_timeout: Option<Duration>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamEvent>> + Send>>> {
        apply_overall_deadline(self.stream_inner(context, options), overall_timeout).await
    }

    async fn stream_inner(
        &self,
        context: &Context<'_>,
        options: &StreamOptions,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamEvent>> + Send>>> {
        let url = self.chat_url();
        let mut headers = self.request_headers(options)?;
        headers
            .entry("content-type".to_string())
            .or_insert_with(|| "application/json".to_string());
        headers
            .entry("accept".to_string())
            .or_insert_with(|| "application/json".to_string());
        let header_bytes = headers.iter().fold(0usize, |bytes, (name, value)| {
            bytes.saturating_add(name.len()).saturating_add(value.len())
        });
        if headers.len() > MAX_GITLAB_HEADER_COUNT || header_bytes > MAX_GITLAB_HEADER_BYTES {
            return Err(Error::config(
                "GitLab effective headers exceed the count or 64 KiB byte limit",
            ));
        }
        // A configured Authorization header is a complete credential. Do not
        // require, resolve or validate an unused fallback token.
        let api_key = if headers.contains_key("authorization") {
            None
        } else {
            Some(
                options
                    .api_key
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .ok_or_else(|| {
                        Error::auth(
                            "GitLab API token or Authorization header is required. Set GITLAB_TOKEN or GITLAB_API_KEY environment variable.",
                        )
                    })?,
            )
        };
        if let Some(api_key) = api_key {
            let fallback_header_bytes = "authorization"
                .len()
                .saturating_add("Bearer ".len())
                .saturating_add(api_key.len());
            if headers.len() >= MAX_GITLAB_HEADER_COUNT
                || header_bytes.saturating_add(fallback_header_bytes) > MAX_GITLAB_HEADER_BYTES
            {
                return Err(Error::config(
                    "GitLab credential exceeds the effective header count or byte limit",
                ));
            }
            headers.insert("authorization".to_string(), format!("Bearer {api_key}"));
        }
        // Validate every effective header before cloning the conversation or
        // invoking a request hook. Invalid gateway configuration has no I/O.
        let mut request = self.client.post(&url);
        for (key, value) in &headers {
            request = request.try_header(key, value)?;
        }

        let request_body = Self::build_request(context)?;
        let original_body_bytes = serialize_request_bounded(&request_body)?;
        let original_body_len = original_body_bytes.len();
        let rewritten_body = super::offer_before_provider_request(
            options,
            self.name(),
            self.api(),
            self.model_id(),
            &url,
            &request_body,
            validate_request_rewrite,
        )
        .await;
        let body_bytes = if let Some(rewritten_body) = rewritten_body.as_ref() {
            serialize_request_bounded(rewritten_body)?
        } else {
            original_body_bytes
        };

        let response = Box::pin(request.body(body_bytes).send())
            .await
            .map_err(|e| Error::provider("gitlab", format!("Request failed: {e}")))?;
        let status = response.status();
        let max_body_bytes = if (200..300).contains(&status) {
            MAX_GITLAB_SUCCESS_BODY_BYTES
        } else {
            MAX_GITLAB_ERROR_BODY_BYTES
        };
        let text = response.text_limited(max_body_bytes).await.map_err(|err| {
            Error::provider(
                "gitlab",
                format!("Failed to read GitLab response body (HTTP {status}): {err}"),
            )
        })?;

        if !(200..300).contains(&status) {
            let body = redacted_gitlab_error_body(&text, api_key.unwrap_or_default(), &headers);
            return Err(Error::provider(
                "gitlab",
                format!("GitLab API error (HTTP {status}): {body}"),
            ));
        }

        let mut reported_usage = gitlab_reported_usage(&text);
        if let Some(usage) = &mut reported_usage {
            if let Some(observer) = &options.usage_observer {
                observer.observe_authoritative(usage)?;
            }
            if let Some(BillingUsage::Unavailable { reason }) = &usage.billing {
                return Err(Error::provider("gitlab", reason));
            }
        }

        // GitLab documents a JSON string response. Wrapper tolerance remains
        // for known self-hosted variants, and structured `<pi_tool_call>` blocks
        // bridge local tool calls when `context.tools` is populated.
        let allowed_tools: std::collections::HashSet<String> =
            context.tools.iter().map(|t| t.name.clone()).collect();
        let parsed = parse_gitlab_payload(&text, &allowed_tools)?;
        let (cleaned_text, prompt_tool_calls) =
            crate::provider::extract_prompt_tool_calls(&parsed.text, &allowed_tools);

        let tool_calls = merge_tool_calls(parsed.reported_tool_calls, prompt_tool_calls)?;

        let mut content_blocks = Vec::new();
        if tool_calls.is_empty() {
            content_blocks.push(ContentBlock::Text(TextContent {
                text: parsed.text.clone(),
                text_signature: None,
            }));
        } else {
            let trimmed_prose = cleaned_text.trim();
            if !trimmed_prose.is_empty() {
                content_blocks.push(ContentBlock::Text(TextContent {
                    text: trimmed_prose.to_string(),
                    text_signature: None,
                }));
            }
            for call in tool_calls {
                content_blocks.push(ContentBlock::ToolCall(call));
            }
        }

        let has_tool_calls = content_blocks
            .iter()
            .any(|b| matches!(b, ContentBlock::ToolCall(_)));
        let estimated_input = u64::try_from(original_body_len)
            .unwrap_or(u64::MAX)
            .div_ceil(4)
            .max(1);
        let estimated_output = u64::try_from(parsed.text.len())
            .unwrap_or(u64::MAX)
            .div_ceil(4)
            .max(1);
        let estimated_usage = reported_usage.is_none();
        let mut usage = reported_usage.unwrap_or_else(|| Usage {
            input: estimated_input,
            output: estimated_output,
            total_tokens: estimated_input.saturating_add(estimated_output),
            ..Usage::default()
        });
        if estimated_usage && let Some(observer) = &options.usage_observer {
            observer.observe_authoritative(&mut usage)?;
        }

        // Build the final assistant message.
        let message = AssistantMessage {
            content: content_blocks,
            api: "gitlab-chat".to_string(),
            provider: self.provider_name.clone(),
            model: self.model.clone(),
            usage,
            stop_reason: if has_tool_calls {
                StopReason::ToolUse
            } else {
                StopReason::Stop
            },
            stop_details: None,
            error_message: None,
            timestamp: chrono::Utc::now().timestamp_millis(),
        };

        // GitLab Chat API is non-streaming, so we emit the full event sequence.
        let events = batch_response_events(message);

        Ok(Box::pin(stream::iter(events)))
    }
}

#[async_trait]
impl Provider for GitLabProvider {
    fn name(&self) -> &str {
        &self.provider_name
    }

    fn api(&self) -> &'static str {
        "gitlab-chat"
    }

    fn model_id(&self) -> &str {
        &self.model
    }

    fn capabilities(&self) -> crate::provider::ProviderCapabilities {
        crate::provider::ProviderCapabilities {
            multi_turn: true,
            tool_use: true,
            native_tool_wire: false,
            streaming: false,
            vision: false,
            authoritative_usage: false,
        }
    }

    async fn stream(
        &self,
        context: &Context<'_>,
        options: &StreamOptions,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamEvent>> + Send>>> {
        let url = self.chat_url();
        self.stream_with_timeout(context, options, effective_default_request_timeout(&url))
            .await
    }
}

// ── Tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ImageContent, UserMessage};
    use crate::provider::ToolDef;
    use std::io::{ErrorKind, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::time::{Duration, Instant};

    /// Polling interval for a fixture socket read. NOT the budget — see
    /// [`read_with_deadline`].
    const FIXTURE_POLL: Duration = Duration::from_millis(250);
    /// Wall-clock budget for one fixture request.
    const FIXTURE_BUDGET: Duration = Duration::from_secs(30);

    /// Read into `chunk`, treating a socket read timeout as "keep waiting"
    /// until `deadline` rather than as a hard error.
    ///
    /// macOS surfaces a read timeout as EAGAIN/`WouldBlock` (errno 35), not
    /// `TimedOut`, so `read().expect(..)` failed the test outright whenever a
    /// client had merely not been scheduled in time. These fixtures allowed two
    /// seconds, which is nothing under a parallel lib suite: the same shape
    /// took seven tests out of the Gemini and Vertex fixtures before it was
    /// fixed there (bd-eg6ng). The accept loops above have always been patient
    /// this way; the reads were not.
    fn read_with_deadline(
        socket: &mut TcpStream,
        chunk: &mut [u8],
        deadline: Instant,
        what: &str,
    ) -> usize {
        loop {
            match socket.read(chunk) {
                Ok(count) => return count,
                Err(err) if matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    assert!(
                        Instant::now() < deadline,
                        "fixture timed out waiting for {what}"
                    );
                }
                // ubs:ignore an unexpected socket error in a fixture is an assertion failure
                Err(err) => panic!("{what}: {err}"),
            }
        }
    }

    // Ownership is part of the call contract here: consuming the listener
    // closes it after the single accepted connection.
    fn accept_test_request(listener: TcpListener) -> std::net::TcpStream {
        capture_test_request(listener).0
    }

    #[allow(clippy::needless_pass_by_value)]
    fn capture_test_request(listener: TcpListener) -> (std::net::TcpStream, Vec<u8>) {
        listener
            .set_nonblocking(true)
            .expect("set nonblocking listener");
        let deadline = Instant::now() + FIXTURE_BUDGET;
        let (mut socket, _) = loop {
            match listener.accept() {
                Ok(connection) => break connection,
                Err(err) if err.kind() == ErrorKind::WouldBlock => {
                    assert!(Instant::now() < deadline, "timed out accepting request");
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(err) => panic!("accept request: {err}"),
            }
        };
        socket
            .set_read_timeout(Some(FIXTURE_POLL))
            .expect("set request read timeout");
        socket
            .set_write_timeout(Some(Duration::from_secs(2)))
            .expect("set response write timeout");
        let deadline = Instant::now() + FIXTURE_BUDGET;
        let mut request = Vec::new();
        let mut chunk = [0_u8; 4096];
        while !request.windows(4).any(|window| window == b"\r\n\r\n") {
            let read = read_with_deadline(&mut socket, &mut chunk, deadline, "read request");
            if read == 0 {
                break;
            }
            request.extend_from_slice(&chunk[..read]);
        }
        // Consume the body before closing the connection after our response.
        // Otherwise a split request can leave unread bytes and reset the
        // socket, hiding the provider behavior this fixture should exercise.
        let header_end = request
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("complete request headers");
        let body_len = String::from_utf8_lossy(&request[..header_end])
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().expect("content length"))
            })
            .unwrap_or_default();
        while request.len() < header_end + 4 + body_len {
            let read = read_with_deadline(&mut socket, &mut chunk, deadline, "request body");
            assert!(read > 0, "request body ended early");
            request.extend_from_slice(&chunk[..read]);
        }
        (socket, request)
    }

    fn stream_tool_response(
        response: serde_json::Value,
        tools: Vec<ToolDef>,
    ) -> Result<Vec<StreamEvent>> {
        use futures::TryStreamExt;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind GitLab fixture");
        let address = listener.local_addr().expect("fixture address");
        let body = response.to_string();
        let server = std::thread::spawn(move || {
            let mut socket = accept_test_request(listener);
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .expect("write GitLab response");
        });
        let provider =
            GitLabProvider::new("gitlab-duo-chat").with_base_url(format!("http://{address}"));
        let context = Context::owned(
            None,
            vec![Message::User(UserMessage {
                content: UserContent::Text("Use the available tools.".to_string()),
                timestamp: 1,
            })],
            tools,
        );
        let options = StreamOptions {
            api_key: Some("glpat-fixture".to_string()),
            ..StreamOptions::default()
        };
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("fixture runtime");
        let result = runtime.block_on(async {
            provider
                .stream(&context, &options)
                .await?
                .try_collect()
                .await
        });
        server.join().expect("GitLab fixture completed");
        result
    }

    fn tool_definition(name: &str) -> ToolDef {
        ToolDef {
            name: name.to_string(),
            description: "Test tool".to_string(),
            parameters: serde_json::json!({"type": "object"}),
        }
    }

    fn gitlab_fixture_entry(base_url: String) -> crate::models::ModelEntry {
        crate::models::ModelEntry {
            model: crate::provider::Model {
                id: "gitlab-duo-chat".to_string(),
                name: "GitLab native fixture".to_string(),
                api: "gitlab-chat".to_string(),
                provider: "gitlab".to_string(),
                base_url,
                reasoning: false,
                input: vec![crate::provider::InputType::Text],
                cost: crate::provider::ModelCost {
                    input: 1_000_000.0,
                    output: 1_000_000.0,
                    ..crate::provider::ModelCost::default()
                },
                context_window: 32_768,
                max_tokens: 4096,
                headers: std::collections::HashMap::new(),
            },
            api_key: None,
            headers: std::collections::HashMap::new(),
            auth_header: true,
            compat: None,
            oauth_config: None,
        }
    }

    fn metered_gitlab_fixture(
        body: String,
    ) -> (
        std::sync::Arc<dyn Provider>,
        crate::cost::CostBudget,
        std::thread::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind GitLab billing fixture");
        let address = listener.local_addr().expect("billing fixture address");
        let server = std::thread::spawn(move || {
            let mut socket = accept_test_request(listener);
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .expect("write GitLab billing response");
        });
        let entry = gitlab_fixture_entry(format!("http://{address}"));
        let provider = crate::providers::create_provider(&entry, None).expect("catalog provider");
        let budget = crate::cost::CostBudget::new(None, Some(11.0), 0.0).expect("cost budget");
        (
            crate::provider::guard_with_cost_budget(provider, budget.clone()),
            budget,
            server,
        )
    }

    fn run_stream_bounded(
        provider: GitLabProvider,
        context: Context<'static>,
        options: StreamOptions,
        overall_timeout: Option<Duration>,
    ) -> std::result::Result<(), String> {
        let (result_tx, result_rx) = std::sync::mpsc::sync_channel(1);
        let worker = std::thread::spawn(move || {
            let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
                .build()
                .expect("runtime");
            let result = runtime
                .block_on(provider.stream_with_timeout(&context, &options, overall_timeout))
                .map(|_| ())
                .map_err(|err| err.to_string());
            let _ = result_tx.send(result);
        });
        let result = result_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("GitLab provider worker must not hang");
        worker.join().expect("provider worker");
        result
    }

    #[test]
    fn test_gitlab_provider_defaults() {
        let p = GitLabProvider::new("gitlab-duo-chat");
        assert_eq!(p.name(), "gitlab");
        assert_eq!(p.api(), "gitlab-chat");
        assert_eq!(p.model_id(), "gitlab-duo-chat");
        assert_eq!(p.base_url, DEFAULT_GITLAB_BASE);
    }

    #[test]
    fn test_gitlab_provider_builder() {
        let p = GitLabProvider::new("gitlab-duo-chat")
            .with_provider_name("gitlab-duo")
            .with_base_url("https://gitlab.example.com");

        assert_eq!(p.name(), "gitlab-duo");
        assert_eq!(p.base_url, "https://gitlab.example.com");
    }

    #[test]
    fn test_gitlab_chat_url_construction() {
        let p = GitLabProvider::new("model");
        assert_eq!(p.chat_url(), "https://gitlab.com/api/v4/chat/completions");

        let p = GitLabProvider::new("model").with_base_url("https://gitlab.example.com/");
        assert_eq!(
            p.chat_url(),
            "https://gitlab.example.com/api/v4/chat/completions"
        );
    }

    #[test]
    fn test_build_request_simple() {
        let context = Context::owned(
            Some("Be helpful.".to_string()),
            vec![Message::User(UserMessage {
                content: UserContent::Text("How do I define a class?".to_string()),
                timestamp: 0,
            })],
            Vec::new(),
        );

        let req = GitLabProvider::build_request(&context).expect("valid request");
        assert_eq!(req.content, "How do I define a class?");
        assert!(req.with_clean_history);
        assert_eq!(req.additional_context.len(), 1); // system prompt
        assert_eq!(req.additional_context[0].id, "system-prompt");
    }

    #[test]
    fn test_build_request_multi_turn() {
        let context = Context::owned(
            None,
            vec![
                Message::User(UserMessage {
                    content: UserContent::Text("What is Rust?".to_string()),
                    timestamp: 0,
                }),
                Message::assistant(AssistantMessage {
                    content: vec![ContentBlock::Text(TextContent {
                        text: "Rust is a systems language.".to_string(),
                        text_signature: None,
                    })],
                    api: String::new(),
                    provider: String::new(),
                    model: String::new(),
                    usage: Usage::default(),
                    stop_reason: StopReason::default(),
                    stop_details: None,
                    error_message: None,
                    timestamp: 0,
                }),
                Message::User(UserMessage {
                    content: UserContent::Text("Tell me more.".to_string()),
                    timestamp: 0,
                }),
            ],
            Vec::new(),
        );

        let req = GitLabProvider::build_request(&context).expect("valid request");
        assert_eq!(req.content, "Tell me more.");
        // Should have 2 context items: first user msg + assistant response.
        assert_eq!(req.additional_context.len(), 2);
    }

    #[test]
    fn custom_inputs_reach_gitlab_as_user_text_in_transcript_order() {
        let custom = |content: &str| {
            Message::Custom(crate::model::CustomMessage {
                content: content.into(),
                custom_type: "extension-event".into(),
                display: false,
                details: Some(serde_json::json!({"private": "host-only"})),
                timestamp: 0,
            })
        };
        let ctx = Context::owned(None, vec![custom("extension prompt")], Vec::new());
        let request = GitLabProvider::build_request(&ctx).expect("custom-only turn");
        assert_eq!(request.content, "extension prompt");
        assert!(request.additional_context.is_empty());

        let mut messages = vec![
            custom("earlier extension input"),
            Message::User(UserMessage {
                content: UserContent::Text("original task".into()),
                timestamp: 0,
            }),
            custom("correct the interrupted draft"),
        ];
        let ctx = Context::owned(Some("system".into()), messages.clone(), Vec::new());
        let request = GitLabProvider::build_request(&ctx).expect("retry turn");
        assert_eq!(
            serde_json::to_value(request).unwrap(),
            serde_json::json!({
                "content": "correct the interrupted draft",
                "with_clean_history": true,
                "additional_context": [
                    {"category": "file", "id": "system-prompt", "content": "[System]: system"},
                    {"category": "file", "id": "message-0", "content": "[User]: earlier extension input"},
                    {"category": "file", "id": "message-1", "content": "[User]: original task"}
                ]
            }),
        );

        messages.push(Message::tool_result(crate::model::ToolResultMessage {
            tool_call_id: "id".into(),
            tool_name: "read".into(),
            content: vec![ContentBlock::Text(TextContent::new("file contents"))],
            details: None,
            is_error: false,
            timestamp: 0,
        }));
        let ctx = Context::owned(None, messages, Vec::new());
        let request = GitLabProvider::build_request(&ctx).expect("tool continuation");
        assert!(request.content.starts_with("Continue solving"));
        assert_eq!(request.additional_context.len(), 4);
        assert_eq!(
            request.additional_context[2].content,
            "[User]: correct the interrupted draft"
        );
        assert!(
            request.additional_context[3]
                .content
                .ends_with("file contents")
        );
    }

    #[test]
    fn gitlab_custom_inputs_share_the_request_text_limit() {
        let oversized = Message::Custom(crate::model::CustomMessage {
            content: "x".repeat(MAX_GITLAB_REQUEST_TEXT_BYTES + 1),
            custom_type: "extension-event".into(),
            display: true,
            details: None,
            timestamp: 0,
        });
        let ctx = Context::owned(None, vec![oversized], Vec::new());
        let error = GitLabProvider::build_request(&ctx).expect_err("oversized custom input");
        assert!(error.to_string().contains("byte limit"));
    }

    #[test]
    fn test_build_request_rejects_missing_user_message() {
        let context = Context::owned(None, Vec::new(), Vec::new());

        let err = GitLabProvider::build_request(&context).expect_err("missing user must fail");
        assert!(err.to_string().contains("requires a user text message"));
    }

    #[test]
    fn test_build_request_does_not_replay_older_text_for_image_only_latest_turn() {
        let context = Context::owned(
            None,
            vec![
                Message::User(UserMessage {
                    content: UserContent::Text("older prompt must not be resent".to_string()),
                    timestamp: 0,
                }),
                Message::User(UserMessage {
                    content: UserContent::Blocks(vec![ContentBlock::Image(ImageContent {
                        data: "AA==".to_string(),
                        mime_type: "image/png".to_string(),
                    })]),
                    timestamp: 1,
                }),
            ],
            Vec::new(),
        );

        let err = GitLabProvider::build_request(&context)
            .expect_err("an image-only GitLab turn must be rejected");
        assert!(err.to_string().contains("latest user message"));
        assert!(!err.to_string().contains("older prompt"));
    }

    #[test]
    fn test_build_request_rejects_mixed_text_and_image_latest_turn() {
        let context = Context::owned(
            None,
            vec![Message::User(UserMessage {
                content: UserContent::Blocks(vec![
                    ContentBlock::Text(TextContent::new("describe this image")),
                    ContentBlock::Image(ImageContent {
                        data: "AA==".to_string(),
                        mime_type: "image/png".to_string(),
                    }),
                ]),
                timestamp: 0,
            })],
            Vec::new(),
        );

        let err = GitLabProvider::build_request(&context)
            .expect_err("mixed text/image GitLab turns must not silently lose the image");
        assert!(err.to_string().contains("does not support non-text blocks"));
    }

    #[test]
    fn test_build_request_omits_standard_tool_call_schema() {
        let context = Context::owned(
            Some("Use tools when available.".to_string()),
            vec![Message::User(UserMessage {
                content: UserContent::Text("Call echo with hello.".to_string()),
                timestamp: 0,
            })],
            vec![ToolDef {
                name: "echo".to_string(),
                description: "Echo text back to the caller.".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"}
                    },
                    "required": ["text"]
                }),
            }],
        );

        let req = GitLabProvider::build_request(&context).expect("valid request");
        let encoded = serde_json::to_value(&req).expect("serialize gitlab request");

        assert_eq!(req.content, "Call echo with hello.");
        assert_eq!(encoded["with_clean_history"], serde_json::Value::Bool(true));
        assert_eq!(context.tools.len(), 1);
        assert!(encoded.get("tools").is_none());
        assert!(encoded.get("tool_choice").is_none());
        assert!(encoded.get("functions").is_none());
    }

    #[test]
    fn test_gitlab_documented_json_string_response() {
        let json = r#""line one\nline \"two\" \\ path — 🦀""#;
        assert_eq!(
            parse_gitlab_response(json).expect("documented response"),
            "line one\nline \"two\" \\ path — 🦀"
        );
    }

    #[test]
    fn test_gitlab_wrapper_response_tolerance() {
        let json = r#"{"response": "Here is how you define a class in Ruby..."}"#;
        assert_eq!(
            parse_gitlab_response(json).expect("wrapper response"),
            "Here is how you define a class in Ruby..."
        );
        let whitespace_response = r#"{"response": " \n\t ", "content": "fallback"}"#;
        assert_eq!(
            parse_gitlab_response(whitespace_response).expect("nonblank fallback content"),
            "fallback"
        );
    }

    #[test]
    fn test_gitlab_content_wrapper_tolerance_and_non_json_rejection() {
        let json = r#"{"content": "Alternative response format"}"#;
        assert_eq!(
            parse_gitlab_response(json).expect("content wrapper"),
            "Alternative response format"
        );
        for body in [
            "",
            "   \n\t",
            "plain response",
            "<html>proxy error</html>",
            "{\"response\":",
        ] {
            let error = parse_gitlab_response(body).expect_err("non-JSON success must fail");
            assert!(error.to_string().contains("Invalid GitLab Chat JSON"));
        }
    }

    #[test]
    fn test_gitlab_valid_unsupported_json_is_a_protocol_error() {
        for body in [
            "{}",
            "null",
            "[]",
            r#"{"response":""}"#,
            r#"{"response":" \n\t ","content":" "}"#,
            r#"" \n\t ""#,
        ] {
            let err = parse_gitlab_response(body).expect_err("unsupported JSON must fail");
            assert!(
                err.to_string().contains("GitLab Chat")
                    && (err.to_string().contains("Unsupported")
                        || err.to_string().contains("empty success")),
                "{body}: {err}"
            );
        }
    }

    #[test]
    fn test_gitlab_batch_events_do_not_duplicate_final_text_in_start() {
        let message = AssistantMessage {
            content: vec![ContentBlock::Text(TextContent::new("answer"))],
            api: "gitlab-chat".to_string(),
            provider: "gitlab".to_string(),
            model: "model".to_string(),
            usage: Usage::default(),
            stop_reason: StopReason::Stop,
            stop_details: None,
            error_message: None,
            timestamp: 0,
        };
        let events = batch_response_events(message)
            .into_iter()
            .collect::<Result<Vec<_>>>()
            .expect("event sequence");

        let StreamEvent::Start { partial } = &events[0] else {
            panic!("first event must be Start");
        };
        assert!(partial.content.is_empty());
        assert!(matches!(
            &events[2],
            StreamEvent::TextDelta { delta, .. } if delta == "answer"
        ));
        let StreamEvent::Done { message, .. } = &events[4] else {
            panic!("last event must be Done");
        };
        assert!(matches!(
            message.content.as_slice(),
            [ContentBlock::Text(text)] if text.text == "answer"
        ));
    }

    #[test]
    fn test_gitlab_rewrite_cannot_disable_clean_history() {
        let rewritten = validate_request_rewrite(serde_json::json!({
            "content": "hello",
            "with_clean_history": false
        }))
        .expect("valid rewrite");
        assert_eq!(
            rewritten["with_clean_history"],
            serde_json::Value::Bool(true)
        );
    }

    #[test]
    fn test_gitlab_rewrite_rejects_whitespace_only_content() {
        let error = validate_request_rewrite(serde_json::json!({
            "content": " \n\t ",
            "with_clean_history": true
        }))
        .expect_err("rewritten content must preserve the nonblank request invariant");
        assert!(error.contains("non-whitespace"), "{error}");
    }

    #[test]
    fn test_gitlab_error_diagnostic_is_bounded_redacted_and_control_safe() {
        let headers = std::collections::HashMap::from([(
            "Authorization".to_string(),
            "Bearer custom-secret".to_string(),
        )]);
        let body = format!(
            "token=test-token custom=custom-secret esc=\u{1b}[31m bidi=\u{202e} lines=\u{2028}\u{2029} {}",
            "x".repeat(MAX_GITLAB_ERROR_DIAGNOSTIC_BYTES * 2)
        );
        let diagnostic = redacted_gitlab_error_body(&body, "test-token", &headers);

        assert!(diagnostic.len() <= MAX_GITLAB_ERROR_DIAGNOSTIC_BYTES);
        assert!(!diagnostic.contains("test-token"));
        assert!(!diagnostic.contains("custom-secret"));
        assert!(diagnostic.contains("[REDACTED]"));
        assert!(!diagnostic.contains('\u{1b}'));
        assert!(!diagnostic.contains('\u{202e}'));
        assert!(!diagnostic.contains('\u{2028}'));
        assert!(!diagnostic.contains('\u{2029}'));
        assert!(diagnostic.contains(r"\u{1b}"));
        assert!(diagnostic.contains(r"\u{202e}"));
        assert!(diagnostic.contains(r"\u{2028}"));
        assert!(diagnostic.contains(r"\u{2029}"));
    }

    fn preflight_assistant(content: Vec<ContentBlock>) -> AssistantMessage {
        AssistantMessage {
            content,
            api: "gitlab-chat".to_string(),
            provider: "gitlab".to_string(),
            model: "model".to_string(),
            usage: Usage::default(),
            stop_reason: StopReason::Stop,
            stop_details: None,
            error_message: None,
            timestamp: 0,
        }
    }

    fn nested_request_json(depth: usize) -> serde_json::Value {
        let mut value = serde_json::json!({});
        for _ in 0..depth {
            value = serde_json::Value::Object(serde_json::Map::from_iter([(
                "child".to_string(),
                value,
            )]));
        }
        value
    }

    #[test]
    fn test_gitlab_tool_preflight_matches_escaped_catalog_and_exact_limit() {
        let tools = vec![
            ToolDef {
                name: "echo\"\n🦀".to_string(),
                description: "quoted \"value\"\t\\\u{0}".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {"text": {"enum": ["é", "\u{1f}", "line\nbreak"]}},
                    "required": ["text"]
                }),
            },
            tool_definition("second"),
        ];
        let rendered = crate::provider::format_prompt_tool_instructions(&tools);
        let mut total = 0;
        let mut nodes = MAX_GITLAB_REQUEST_JSON_NODES;
        charge_prompt_tool_instructions(&mut total, &tools, &mut nodes).expect("count catalog");
        assert_eq!(total, rendered.len());

        let mut exact = MAX_GITLAB_REQUEST_TEXT_BYTES - rendered.len();
        charge_prompt_tool_instructions(&mut exact, &tools, &mut nodes)
            .expect("exact shared text limit");
        assert_eq!(exact, MAX_GITLAB_REQUEST_TEXT_BYTES);
        let mut over = MAX_GITLAB_REQUEST_TEXT_BYTES - rendered.len() + 1;
        let error = charge_prompt_tool_instructions(&mut over, &tools, &mut nodes)
            .expect_err("escaped catalog must share the remaining request budget");
        assert!(error.to_string().contains("request text exceeds"));
        let mut empty = MAX_GITLAB_REQUEST_TEXT_BYTES;
        charge_prompt_tool_instructions(&mut empty, &[], &mut nodes)
            .expect("no tools add no framing");
        assert_eq!(empty, MAX_GITLAB_REQUEST_TEXT_BYTES);
    }

    #[test]
    fn test_gitlab_history_preflight_matches_rendered_text_and_exact_limit() {
        let assistant = preflight_assistant(vec![
            ContentBlock::Text(TextContent::new(" \n\t ")),
            ContentBlock::Text(TextContent::new("preface\n🦀")),
            ContentBlock::ToolCall(crate::model::ToolCall {
                id: "call\"\n".to_string(),
                name: "echo\\name".to_string(),
                arguments: serde_json::json!({"text": "\u{0}\té", "nested": [true, null]}),
                thought_signature: None,
            }),
            ContentBlock::Text(TextContent::new("tail")),
        ]);
        for is_error in [false, true] {
            let result = crate::model::ToolResultMessage {
                tool_call_id: "call\"\n".to_string(),
                tool_name: "echo\\name".to_string(),
                content: vec![
                    ContentBlock::Text(TextContent::new("")),
                    ContentBlock::Image(ImageContent {
                        data: "ignored".to_string(),
                        mime_type: "image/png".to_string(),
                    }),
                    ContentBlock::Text(TextContent::new("line\n🦀")),
                    ContentBlock::Text(TextContent::new("")),
                ],
                details: None,
                is_error,
                timestamp: 0,
            };
            let context = Context::owned(
                None,
                vec![
                    Message::User(UserMessage {
                        content: UserContent::Text("hello".to_string()),
                        timestamp: 0,
                    }),
                    Message::assistant(assistant.clone()),
                    Message::tool_result(result.clone()),
                ],
                Vec::new(),
            );
            let request = GitLabProvider::build_request(&context).expect("valid history");
            let assistant_bytes = request.additional_context[1].content.len();
            let result_bytes = request.additional_context[2].content.len();

            let mut counted = 0;
            let mut nodes = MAX_GITLAB_REQUEST_JSON_NODES;
            charge_assistant_text(&mut counted, &assistant, &mut nodes).expect("count assistant");
            assert_eq!(counted, assistant_bytes);
            charge_tool_result_text(&mut counted, &result).expect("count tool result");
            assert_eq!(counted, assistant_bytes + result_bytes);

            let mut exact = MAX_GITLAB_REQUEST_TEXT_BYTES - assistant_bytes - result_bytes;
            charge_assistant_text(&mut exact, &assistant, &mut nodes).expect("admit assistant");
            charge_tool_result_text(&mut exact, &result).expect("exact result limit");
            assert_eq!(exact, MAX_GITLAB_REQUEST_TEXT_BYTES);
            let error = charge_tool_result_text(&mut exact, &result)
                .expect_err("the next result must not allocate beyond the shared limit");
            assert!(error.to_string().contains("request text exceeds"));
        }
    }

    #[test]
    fn test_gitlab_programmatic_json_depth_and_node_limits_precede_serialization() {
        let accepted = nested_request_json(MAX_GITLAB_REQUEST_JSON_DEPTH);
        let mut remaining = MAX_GITLAB_REQUEST_JSON_NODES;
        validate_request_json_shape(&accepted, 0, &mut remaining).expect("exact nesting limit");
        let too_deep = nested_request_json(MAX_GITLAB_REQUEST_JSON_DEPTH + 1);
        let error = validate_request_json_shape(&too_deep, 0, &mut remaining)
            .expect_err("recursive serialization must never see excess depth");
        assert!(error.to_string().contains("JSON nesting limit"));
        let nodes = serde_json::json!([null, null]);
        let mut remaining = 3;
        validate_request_json_shape(&nodes, 0, &mut remaining).expect("exact node budget");
        assert_eq!(remaining, 0);
        let mut remaining = 2;
        let error = validate_request_json_shape(&nodes, 0, &mut remaining)
            .expect_err("borrowed traversal must stop at its node budget");
        assert!(error.to_string().contains("node JSON limit"));
    }

    #[test]
    fn test_gitlab_media_preflight_counts_only_the_rendered_placeholder() {
        for name in [None, Some("clip, 🦀".to_string())] {
            for data in ["", "AA==", "AAAAAA== \n"] {
                let media = crate::model::MediaContent {
                    data: data.to_string(),
                    mime_type: "video/mp4".to_string(),
                    name: name.clone(),
                };
                let content = UserContent::Blocks(vec![
                    ContentBlock::Text(TextContent::new("before")),
                    ContentBlock::Media(media),
                    ContentBlock::Text(TextContent::new("")),
                ]);
                assert_eq!(
                    user_content_text_bytes(&content),
                    user_content_text(&content).len()
                );
            }
        }
    }

    fn inadmissible_context(field: &str) -> Context<'static> {
        let oversized = match field {
            "schema" | "assistant_arguments" => {
                "\u{0}".repeat(MAX_GITLAB_REQUEST_TEXT_BYTES / 6 + 1)
            }
            "schema_depth" | "assistant_depth" => String::new(),
            _ => "x".repeat(MAX_GITLAB_REQUEST_TEXT_BYTES + 1),
        };
        let mut tool = tool_definition("echo");
        let mut call = crate::model::ToolCall {
            id: "call".to_string(),
            name: "echo".to_string(),
            arguments: serde_json::json!({}),
            thought_signature: None,
        };
        let mut assistant_text = "answer".to_string();
        let mut result = crate::model::ToolResultMessage {
            tool_call_id: "call".to_string(),
            tool_name: "echo".to_string(),
            content: vec![ContentBlock::Text(TextContent::new("result"))],
            details: None,
            is_error: false,
            timestamp: 0,
        };
        let mut media = crate::model::MediaContent {
            data: "AA==".to_string(),
            mime_type: "video/mp4".to_string(),
            name: None,
        };
        match field {
            "schema" => tool.parameters = serde_json::json!({"description": oversized}),
            "tool_name" => tool.name = oversized,
            "tool_description" => tool.description = oversized,
            "assistant_text" => assistant_text = oversized,
            "assistant_id" => call.id = oversized,
            "assistant_name" => call.name = oversized,
            "assistant_arguments" => call.arguments = serde_json::json!({"text": oversized}),
            "tool_result_id" => result.tool_call_id = oversized,
            "tool_result_name" => result.tool_name = oversized,
            "tool_result_text" => {
                result.content = vec![ContentBlock::Text(TextContent::new(oversized))];
            }
            "media_name" => media.name = Some(oversized),
            "media_mime" => media.mime_type = oversized,
            "schema_depth" => {
                tool.parameters = nested_request_json(MAX_GITLAB_REQUEST_JSON_DEPTH + 1);
            }
            "assistant_depth" => {
                call.arguments = nested_request_json(MAX_GITLAB_REQUEST_JSON_DEPTH + 1);
            }
            _ => panic!("unknown fixture field"),
        }
        Context::owned(
            None,
            vec![
                Message::User(UserMessage {
                    content: UserContent::Blocks(vec![ContentBlock::Media(media)]),
                    timestamp: 0,
                }),
                Message::assistant(preflight_assistant(vec![
                    ContentBlock::Text(TextContent::new(assistant_text)),
                    ContentBlock::ToolCall(call),
                ])),
                Message::tool_result(result),
                Message::User(UserMessage {
                    content: UserContent::Text("continue".to_string()),
                    timestamp: 1,
                }),
            ],
            vec![tool],
        )
    }

    #[test]
    fn test_gitlab_context_limits_fail_before_hooks_and_network_io() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("runtime");
        for field in [
            "schema",
            "tool_name",
            "tool_description",
            "assistant_text",
            "assistant_id",
            "assistant_name",
            "assistant_arguments",
            "tool_result_id",
            "tool_result_name",
            "tool_result_text",
            "media_name",
            "media_mime",
            "schema_depth",
            "assistant_depth",
        ] {
            let context = inadmissible_context(field);
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind admission probe");
            listener
                .set_nonblocking(true)
                .expect("nonblocking admission probe");
            let provider = GitLabProvider::new("model").with_base_url(format!(
                "http://{}",
                listener.local_addr().expect("admission probe address")
            ));
            let calls = Arc::new(AtomicUsize::new(0));
            let hook_calls = Arc::clone(&calls);
            let options = StreamOptions {
                api_key: Some("test-token".to_string()),
                before_provider_request: Some(crate::provider::BeforeProviderRequestHook::new(
                    move |_| {
                        hook_calls.fetch_add(1, Ordering::SeqCst);
                        Box::pin(async { None })
                    },
                )),
                ..StreamOptions::default()
            };
            let error = runtime
                .block_on(provider.stream_with_timeout(
                    &context,
                    &options,
                    Some(Duration::from_secs(1)),
                ))
                .map(|_| ())
                .expect_err("invalid context must fail admission")
                .to_string();
            let expected = if field.ends_with("_depth") {
                "JSON nesting limit"
            } else {
                "request text exceeds"
            };
            assert!(error.contains(expected), "{field}: {error}");
            assert_eq!(calls.load(Ordering::SeqCst), 0, "{field}");
            assert!(
                matches!(listener.accept(), Err(error) if error.kind() == ErrorKind::WouldBlock),
                "{field}"
            );
        }
    }

    #[test]
    fn test_gitlab_request_serialization_is_bounded() {
        let request = serde_json::json!({"content": "payload"});
        let error = serialize_json_bounded(&request, 8)
            .expect_err("serialized request above the limit must fail");
        assert!(error.to_string().contains("8-byte limit"));
    }

    #[test]
    fn test_gitlab_request_text_and_context_item_limits_are_exact() {
        let mut text_bytes = MAX_GITLAB_REQUEST_TEXT_BYTES;
        charge_request_text(&mut text_bytes, 0).expect("exact text limit");
        let error = charge_request_text(&mut text_bytes, 1)
            .expect_err("text beyond the exact limit must fail");
        assert!(error.to_string().contains("request text exceeds"));

        let mut context = (0..MAX_GITLAB_CONTEXT_ITEMS - 1)
            .map(|index| GitLabContextItem {
                category: "file".to_string(),
                id: format!("context-{index}"),
                content: String::new(),
            })
            .collect::<Vec<_>>();
        push_context_item(
            &mut context,
            GitLabContextItem {
                category: "file".to_string(),
                id: "exact-limit".to_string(),
                content: String::new(),
            },
        )
        .expect("the exact context-item limit must be accepted");
        assert_eq!(context.len(), MAX_GITLAB_CONTEXT_ITEMS);
        let error = push_context_item(
            &mut context,
            GitLabContextItem {
                category: "file".to_string(),
                id: "one-too-many".to_string(),
                content: String::new(),
            },
        )
        .expect_err("context beyond the exact item limit must fail");
        assert!(error.to_string().contains("item context limit"));
    }

    #[test]
    fn test_gitlab_rewrite_cannot_expand_the_serialized_body_without_bound() {
        let provider = GitLabProvider::new("model").with_base_url("http://127.0.0.1:1");
        let context = Context::owned(
            None,
            vec![Message::User(UserMessage {
                content: UserContent::Text("hello".to_string()),
                timestamp: 0,
            })],
            Vec::new(),
        );
        let options = StreamOptions {
            api_key: Some("test-token".to_string()),
            before_provider_request: Some(crate::provider::BeforeProviderRequestHook::new(|_| {
                Box::pin(futures::future::ready(Some(serde_json::json!({
                    "content": "x".repeat(MAX_GITLAB_REQUEST_BODY_BYTES),
                    "with_clean_history": true
                }))))
            })),
            ..StreamOptions::default()
        };
        let error = run_stream_bounded(provider, context, options, None)
            .expect_err("oversized rewrite must fail before network I/O");
        assert!(error.contains("request body exceeds"), "{error}");
    }

    #[test]
    fn test_gitlab_overall_deadline_includes_rewrite_hook() {
        let provider = GitLabProvider::new("model").with_base_url("http://127.0.0.1:1");
        let context = Context::owned(
            None,
            vec![Message::User(UserMessage {
                content: UserContent::Text("hello".to_string()),
                timestamp: 0,
            })],
            Vec::new(),
        );
        let options = StreamOptions {
            api_key: Some("test-token".to_string()),
            before_provider_request: Some(crate::provider::BeforeProviderRequestHook::new(|_| {
                Box::pin(futures::future::pending())
            })),
            ..StreamOptions::default()
        };
        let error = run_stream_bounded(provider, context, options, Some(Duration::from_millis(25)))
            .expect_err("stalled rewrite hook must hit the overall deadline");
        assert!(error.contains("overall deadline"), "{error}");
    }

    #[test]
    fn test_gitlab_error_response_uses_status_aware_body_limit() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test server");
        let address = listener.local_addr().expect("test server address");
        let body = format!(
            "test-token\u{1b}\u{202e}{}",
            "x".repeat(MAX_GITLAB_ERROR_BODY_BYTES)
        );
        let server = std::thread::spawn(move || {
            let mut socket = accept_test_request(listener);
            let _ = write!(
                socket,
                "HTTP/1.1 401 Unauthorized\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
        });

        let provider = GitLabProvider::new("model").with_base_url(format!("http://{address}"));
        let context = Context::owned(
            None,
            vec![Message::User(UserMessage {
                content: UserContent::Text("hello".to_string()),
                timestamp: 0,
            })],
            Vec::new(),
        );
        let options = StreamOptions {
            api_key: Some("test-token".to_string()),
            ..StreamOptions::default()
        };
        let error = run_stream_bounded(provider, context, options, Some(Duration::from_secs(3)))
            .expect_err("oversized error response must fail closed");
        server.join().expect("test server");
        assert!(error.contains("response body too large"), "{error}");
        assert!(!error.contains("test-token"));
        assert!(!error.contains('\u{1b}'));
        assert!(!error.contains('\u{202e}'));
    }

    #[test]
    fn test_gitlab_finite_response_has_overall_deadline() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test server");
        let address = listener.local_addr().expect("test server address");
        let server = std::thread::spawn(move || {
            let mut socket = accept_test_request(listener);
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 20\r\nConnection: close\r\n\r\n",
                )
                .expect("write response headers");
            for _ in 0..20 {
                if socket.write_all(b"x").is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        });

        let provider = GitLabProvider::new("model").with_base_url(format!("http://{address}"));
        let context = Context::owned(
            None,
            vec![Message::User(UserMessage {
                content: UserContent::Text("hello".to_string()),
                timestamp: 0,
            })],
            Vec::new(),
        );
        let options = StreamOptions {
            api_key: Some("test-token".to_string()),
            ..StreamOptions::default()
        };
        let started = Instant::now();
        let error =
            run_stream_bounded(provider, context, options, Some(Duration::from_millis(125)))
                .expect_err("slow-drip response must hit the overall deadline");
        let request_elapsed = started.elapsed();
        server.join().expect("test server");
        assert!(error.contains("overall deadline"), "{error}");
        assert!(request_elapsed < Duration::from_secs(1));
    }

    #[test]
    fn test_gitlab_catalog_gateway_headers_and_authorization_reach_the_wire() {
        use futures::TryStreamExt as _;

        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("runtime");
        let context = Context::owned(
            None,
            vec![Message::User(UserMessage {
                content: UserContent::Text("hello".to_string()),
                timestamp: 1,
            })],
            Vec::new(),
        );
        for (catalog_auth, request_auth, api_key, expected_auth) in [
            (
                Some("Bearer catalog-secret"),
                None,
                None,
                "Bearer catalog-secret",
            ),
            (
                Some("Bearer catalog-secret"),
                Some("Bearer request-secret"),
                Some("unused\r\ninvalid-token"),
                "Bearer request-secret",
            ),
            (
                Some("Bearer catalog-secret"),
                Some(" \t "),
                None,
                "Bearer catalog-secret",
            ),
            (
                None,
                Some("Bearer request-secret"),
                None,
                "Bearer request-secret",
            ),
            (
                None,
                Some(" "),
                Some(" fallback-token "),
                "Bearer fallback-token",
            ),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind GitLab header fixture");
            let address = listener.local_addr().expect("header fixture address");
            let server = std::thread::spawn(move || {
                let (mut socket, request) = capture_test_request(listener);
                let body = r#""answer""#;
                write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
                .expect("write GitLab header response");
                request
            });
            let mut catalog = std::collections::HashMap::from([
                ("X-Catalog-Only".to_string(), "catalog-value".to_string()),
                ("X-Route".to_string(), "catalog-route".to_string()),
                (
                    "Content-Type".to_string(),
                    "application/json; charset=utf-8".to_string(),
                ),
            ]);
            if let Some(value) = catalog_auth {
                catalog.insert("Authorization".to_string(), value.to_string());
            }
            let mut entry = gitlab_fixture_entry(format!("http://{address}"));
            entry.compat = Some(CompatConfig {
                custom_headers: Some(catalog),
                ..CompatConfig::default()
            });
            let provider =
                crate::providers::create_provider(&entry, None).expect("catalog provider");
            let mut options = StreamOptions {
                api_key: api_key.map(str::to_string),
                headers: std::collections::HashMap::from([(
                    "x-route".to_string(),
                    "request-route".to_string(),
                )]),
                ..StreamOptions::default()
            };
            if let Some(value) = request_auth {
                options
                    .headers
                    .insert("AUTHORIZATION".to_string(), value.to_string());
            }
            let result = runtime.block_on(async {
                provider
                    .stream(&context, &options)
                    .await?
                    .try_collect::<Vec<_>>()
                    .await
            });
            let request = server.join().expect("header fixture completed");
            result.expect("configured gateway authorization must work without a fallback key");
            let header_end = request
                .windows(4)
                .position(|window| window == b"\r\n\r\n")
                .expect("request headers");
            let header_text = std::str::from_utf8(&request[..header_end]).expect("UTF-8 headers");
            assert!(header_text.starts_with("POST /api/v4/chat/completions HTTP/1.1\r\n"));
            let headers = header_text
                .lines()
                .filter_map(|line| line.split_once(':'))
                .map(|(name, value)| (name.to_ascii_lowercase(), value.trim()))
                .collect::<Vec<_>>();
            let authorization = headers
                .iter()
                .filter(|(name, _)| name == "authorization")
                .map(|(_, value)| *value)
                .collect::<Vec<_>>();
            assert_eq!(authorization, [expected_auth]);
            assert!(
                headers
                    .iter()
                    .any(|(name, value)| { name == "x-catalog-only" && *value == "catalog-value" })
            );
            assert!(
                headers
                    .iter()
                    .any(|(name, value)| { name == "x-route" && *value == "request-route" })
            );
            assert!(!header_text.contains("unused"));
        }
    }

    #[test]
    fn test_gitlab_invalid_headers_are_refused_before_hooks_and_network_io() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let headers = |pairs: &[(&str, &str)]| {
            pairs
                .iter()
                .map(|(name, value)| (name.to_string(), value.to_string()))
                .collect::<std::collections::HashMap<_, _>>()
        };
        let token = Some("glpat-fixture".to_string());
        let mut cases = vec![
            (
                headers(&[
                    ("Authorization", "Bearer private-one"),
                    ("authorization", "Bearer private-two"),
                ]),
                headers(&[]),
                token.clone(),
                "Conflicting",
            ),
            (
                headers(&[]),
                headers(&[("X-Route", "private-one"), ("x-route", "private-two")]),
                token.clone(),
                "Conflicting",
            ),
            (
                headers(&[("Bad\r\nName", "private-value")]),
                headers(&[]),
                token.clone(),
                "header",
            ),
            (
                headers(&[]),
                headers(&[("X-Route", "private\r\ninjected")]),
                token.clone(),
                "header",
            ),
            (
                headers(&[("Host", "private-host")]),
                headers(&[]),
                token.clone(),
                "framing",
            ),
            (
                headers(&[]),
                headers(&[("Content-Length", "0")]),
                token.clone(),
                "framing",
            ),
            (
                headers(&[]),
                headers(&[("Transfer-Encoding", "chunked")]),
                token.clone(),
                "framing",
            ),
            (
                headers(&[]),
                headers(&[("Content-Encoding", "gzip")]),
                token.clone(),
                "framing",
            ),
            (
                headers(&[]),
                headers(&[("Content-Type", "text/plain")]),
                token.clone(),
                "framing",
            ),
            (
                headers(&[("Authorization", " ")]),
                headers(&[]),
                None,
                "required",
            ),
            (
                headers(&[("X-Padding", &"x".repeat(MAX_GITLAB_HEADER_BYTES / 2))]),
                headers(&[]),
                Some("t".repeat(MAX_GITLAB_HEADER_BYTES / 2)),
                "limit",
            ),
            (
                headers(&[("X-Padding", &"x".repeat(MAX_GITLAB_HEADER_BYTES))]),
                headers(&[]),
                token.clone(),
                "limit",
            ),
        ];
        cases.push((
            (0..MAX_GITLAB_HEADER_COUNT + 1)
                .map(|index| (format!("X-Header-{index}"), "value".to_string()))
                .collect(),
            headers(&[]),
            token.clone(),
            "limit",
        ));
        // Each input layer fits independently; their distinct effective keys
        // plus defaults and generated authorization must still fit together.
        cases.push((
            (0..50)
                .map(|index| (format!("X-Catalog-{index}"), "value".to_string()))
                .collect(),
            (0..50)
                .map(|index| (format!("X-Request-{index}"), "value".to_string()))
                .collect(),
            token,
            "limit",
        ));
        let context = Context::owned(
            None,
            vec![Message::User(UserMessage {
                content: UserContent::Text("hello".to_string()),
                timestamp: 1,
            })],
            Vec::new(),
        );
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("runtime");
        for (catalog, request, api_key, expected) in cases {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind admission probe");
            listener
                .set_nonblocking(true)
                .expect("nonblocking admission probe");
            let address = listener.local_addr().expect("admission probe address");
            let provider = GitLabProvider::new("gitlab-duo-chat")
                .with_base_url(format!("http://{address}"))
                .with_compat(Some(CompatConfig {
                    custom_headers: Some(catalog),
                    ..CompatConfig::default()
                }));
            let calls = Arc::new(AtomicUsize::new(0));
            let hook_calls = Arc::clone(&calls);
            let options = StreamOptions {
                api_key,
                headers: request,
                before_provider_request: Some(crate::provider::BeforeProviderRequestHook::new(
                    move |_| {
                        hook_calls.fetch_add(1, Ordering::SeqCst);
                        Box::pin(async { None })
                    },
                )),
                ..StreamOptions::default()
            };
            let error = runtime
                .block_on(provider.stream_with_timeout(
                    &context,
                    &options,
                    Some(Duration::from_millis(250)),
                ))
                .map(|_| ())
                .expect_err("invalid headers must fail admission")
                .to_string();
            assert!(error.contains(expected), "{error}");
            assert!(!error.contains("private"), "{error}");
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            assert!(matches!(
                listener.accept(),
                Err(error) if error.kind() == ErrorKind::WouldBlock
            ));
        }
    }

    #[test]
    fn test_gitlab_gateway_errors_redact_effective_authentication_headers() {
        for (status, body, expected) in [
            (
                "401 Unauthorized",
                "request-secret gateway-secret proxy-secret \u{1b}[31m\u{202e}",
                "HTTP 401",
            ),
            (
                "200 OK",
                r#"{"tool_calls":"request-secret gateway-secret proxy-secret \u001b[31m\u202e"}"#,
                "Unsupported GitLab Chat response object",
            ),
        ] {
            let listener =
                TcpListener::bind("127.0.0.1:0").expect("bind GitLab diagnostic fixture");
            let address = listener.local_addr().expect("diagnostic fixture address");
            let server = std::thread::spawn(move || {
                let mut socket = accept_test_request(listener);
                write!(
                    socket,
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
                .expect("write GitLab error response");
            });
            let mut entry = gitlab_fixture_entry(format!("http://{address}"));
            entry.compat = Some(CompatConfig {
                custom_headers: Some(std::collections::HashMap::from([
                    (
                        "Authorization".to_string(),
                        "Bearer catalog-secret".to_string(),
                    ),
                    ("X-Gateway-Key".to_string(), "gateway-secret".to_string()),
                    (
                        "Proxy-Authorization".to_string(),
                        "Bearer proxy-secret".to_string(),
                    ),
                ])),
                ..CompatConfig::default()
            });
            let provider =
                crate::providers::create_provider(&entry, None).expect("catalog provider");
            let context = Context::owned(
                None,
                vec![Message::User(UserMessage {
                    content: UserContent::Text("hello".to_string()),
                    timestamp: 1,
                })],
                Vec::new(),
            );
            let options = StreamOptions {
                api_key: Some("ignored\r\ninvalid-token".to_string()),
                headers: std::collections::HashMap::from([(
                    "authorization".to_string(),
                    "Bearer request-secret".to_string(),
                )]),
                ..StreamOptions::default()
            };
            let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
                .build()
                .expect("runtime");
            let error = runtime
                .block_on(provider.stream(&context, &options))
                .map(|_| ())
                .expect_err("gateway rejection must remain an error")
                .to_string();
            server.join().expect("diagnostic fixture completed");
            assert!(error.contains(expected), "{error}");
            if status.starts_with("401") {
                assert!(error.contains("[REDACTED]"), "{error}");
            }
            for secret in ["request-secret", "gateway-secret", "proxy-secret"] {
                assert!(!error.contains(secret), "{error}");
            }
            assert!(!error.contains('\u{1b}') && !error.contains('\u{202e}'));
        }
    }

    #[test]
    fn test_gitlab_api_key_cannot_inject_headers() {
        let provider = GitLabProvider::new("model").with_base_url("http://127.0.0.1:1");
        let context = Context::owned(
            None,
            vec![Message::User(UserMessage {
                content: UserContent::Text("hello".to_string()),
                timestamp: 0,
            })],
            Vec::new(),
        );
        let options = StreamOptions {
            api_key: Some("token\r\nX-Injected: yes".to_string()),
            ..StreamOptions::default()
        };
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("runtime");
        let error = runtime
            .block_on(provider.stream_with_timeout(&context, &options, None))
            .map(|_| ())
            .expect_err("credential control bytes must fail before network I/O");
        let error = error.to_string();
        assert!(error.contains("header"), "{error}");
        assert!(!error.contains("token"), "{error}");
        assert!(!error.contains("X-Injected"), "{error}");
        assert!(!error.contains('\r'), "{error:?}");
        assert!(!error.contains('\n'), "{error:?}");
    }

    #[test]
    fn test_gitlab_success_body_io_failure_is_not_an_assistant_message() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test server");
        listener
            .set_nonblocking(true)
            .expect("set nonblocking listener");
        let address = listener.local_addr().expect("test server address");
        let server = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(2);
            let (mut socket, _) = loop {
                match listener.accept() {
                    Ok(connection) => break connection,
                    Err(err) if err.kind() == ErrorKind::WouldBlock => {
                        assert!(Instant::now() < deadline, "timed out accepting request");
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(err) => panic!("accept request: {err}"),
                }
            };
            socket
                .set_read_timeout(Some(FIXTURE_POLL))
                .expect("set request read timeout");
            let deadline = Instant::now() + FIXTURE_BUDGET;
            let mut request = Vec::new();
            let mut chunk = [0_u8; 4096];
            while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                let read = read_with_deadline(&mut socket, &mut chunk, deadline, "read request");
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&chunk[..read]);
            }
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 128\r\nConnection: close\r\n\r\n\"truncated",
                )
                .expect("write truncated response");
        });

        let provider = GitLabProvider::new("model").with_base_url(format!("http://{address}"));
        let context = Context::owned(
            None,
            vec![Message::User(UserMessage {
                content: UserContent::Text("hello".to_string()),
                timestamp: 0,
            })],
            Vec::new(),
        );
        let options = StreamOptions {
            api_key: Some("test-token".to_string()),
            ..StreamOptions::default()
        };
        let (result_tx, result_rx) = std::sync::mpsc::sync_channel(1);
        let provider_worker = std::thread::spawn(move || {
            let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
                .build()
                .expect("runtime");
            let result = runtime
                .block_on(provider.stream(&context, &options))
                .map(|_| ())
                .map_err(|err| err.to_string());
            let _ = result_tx.send(result);
        });
        let result = result_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("GitLab response-body failure path must not hang");
        provider_worker.join().expect("provider worker");
        server.join().expect("test server");
        let err = result.expect_err("truncated successful body must remain an error");
        assert!(
            err.contains("Failed to read GitLab response body (HTTP 200)"),
            "{err}"
        );
    }

    #[test]
    fn test_gitlab_reported_usage_survives_rejected_content_and_tool_batches() {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("runtime");
        let context = Context::owned(
            None,
            vec![Message::User(UserMessage {
                content: UserContent::Text("Use the available tools.".to_string()),
                timestamp: 1,
            })],
            vec![tool_definition("echo")],
        );
        let options = StreamOptions {
            api_key: Some("glpat-fixture".to_string()),
            ..StreamOptions::default()
        };
        for body in [
            r#"{"response":42,"usage":{"input_tokens":5,"output_tokens":7}}"#,
            r#"{"response":"first","response":"second","usage":{"input_tokens":5,"output_tokens":7}}"#,
            r#"{"usage":{"input_tokens":5,"output_tokens":7}}"#,
            r#"{"tool_calls":[{"name":"echo","arguments":[]}],"usage":{"input_tokens":5,"output_tokens":7}}"#,
            r#"{"tool_calls":[{"id":"one","name":"echo","arguments":{}},{"id":"one","name":"echo","arguments":{"changed":true}}],"usage":{"input_tokens":5,"output_tokens":7}}"#,
            r#"{"response":"<pi_tool_call>{\"id\":\"one\",\"name\":\"echo\",\"arguments\":{\"changed\":true}}</pi_tool_call>","tool_calls":[{"id":"one","name":"echo","arguments":{}}],"usage":{"input_tokens":5,"output_tokens":7}}"#,
        ] {
            let (provider, budget, server) = metered_gitlab_fixture(body.to_string());
            let error = runtime
                .block_on(provider.stream(&context, &options))
                .map(|_| ())
                .expect_err("invalid content must not publish a successful reply");
            server.join().expect("billing fixture completed");
            assert!(!error.is_session_persistence(), "{error}");
            assert!(
                (budget.spent() - 12.0).abs() < f64::EPSILON,
                "a rejected reply still has its received bill"
            );
            assert!(
                budget.snapshot().pending.abs() < f64::EPSILON,
                "failed setup settles its bill"
            );
            assert!(matches!(
                runtime.block_on(provider.stream(&context, &options)),
                Err(Error::CostCap { .. })
            ));
            assert!(
                (budget.spent() - 12.0).abs() < f64::EPSILON,
                "refused re-entry must not charge twice"
            );
        }
    }

    #[test]
    fn test_gitlab_reported_bill_is_reserved_before_events_and_settled_once() {
        use futures::TryStreamExt as _;

        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("runtime");
        let context = Context::owned(
            None,
            vec![Message::User(UserMessage {
                content: UserContent::Text("hello".to_string()),
                timestamp: 1,
            })],
            Vec::new(),
        );
        let options = StreamOptions {
            api_key: Some("glpat-fixture".to_string()),
            ..StreamOptions::default()
        };
        for usage in [
            r#"{"input_tokens":5,"output_tokens":7,"total_tokens":12}"#,
            r#"{"prompt_tokens":5,"completion_tokens":7}"#,
        ] {
            for consume in [false, true] {
                let body = format!(r#"{{"response":"answer","usage":{usage}}}"#);
                let (provider, budget, server) = metered_gitlab_fixture(body);
                let output = runtime
                    .block_on(provider.stream(&context, &options))
                    .expect("valid finite reply");
                server.join().expect("billing fixture completed");
                assert!((budget.snapshot().pending - 12.0).abs() < f64::EPSILON);
                assert!(budget.spent().abs() < f64::EPSILON);
                assert!(matches!(
                    runtime.block_on(provider.stream(&context, &options)),
                    Err(Error::CostCap { .. })
                ));
                if consume {
                    let events = runtime
                        .block_on(output.try_collect::<Vec<_>>())
                        .expect("valid completion events");
                    assert!(matches!(
                        events.last(),
                        Some(StreamEvent::Done { message, .. })
                            if message.usage.input == 5
                                && message.usage.output == 7
                                && message.usage.total_tokens == 12
                                && (message.usage.cost.total - 12.0).abs() < f64::EPSILON
                    ));
                } else {
                    drop(output);
                }
                assert!((budget.spent() - 12.0).abs() < f64::EPSILON);
                assert!(budget.snapshot().pending.abs() < f64::EPSILON);
            }
        }
    }

    #[test]
    fn test_gitlab_invalid_reported_usage_quarantines_model_spend() {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("runtime");
        let context = Context::owned(
            None,
            vec![Message::User(UserMessage {
                content: UserContent::Text("hello".to_string()),
                timestamp: 1,
            })],
            Vec::new(),
        );
        let options = StreamOptions {
            api_key: Some("glpat-fixture".to_string()),
            ..StreamOptions::default()
        };
        for body in [
            r#"{"response":"answer","usage":null}"#,
            r#"{"response":"answer","usage":[5,7,12]}"#,
            r#"{"response":"answer","usage":{}}"#,
            r#"{"response":"answer","usage":{"input_tokens":5}}"#,
            r#"{"response":"answer","usage":{"input_tokens":-5,"output_tokens":7}}"#,
            r#"{"response":"answer","usage":{"input_tokens":5,"output_tokens":"private-billing-value"}}"#,
            r#"{"response":"answer","usage":{"input_tokens":5,"input_tokens":0,"output_tokens":7}}"#,
            r#"{"response":"answer","usage":{"input_tokens":5,"prompt_tokens":0,"output_tokens":7}}"#,
            r#"{"response":"answer","usage":{"input_tokens":5,"output_tokens":7,"total_tokens":0}}"#,
            r#"{"response":"answer","usage":{"input_tokens":5,"output_tokens":7,"total_tokens":null}}"#,
            r#"{"response":"answer","usage":{"input_tokens":18446744073709551615,"output_tokens":1}}"#,
            r#"{"response":"answer","usage":{"input_tokens":5,"output_tokens":7},"usage":null}"#,
            r#"{"response":"answer","usage":null,"usage":{"input_tokens":0,"output_tokens":0}}"#,
        ] {
            let (provider, budget, server) = metered_gitlab_fixture(body.to_string());
            let error = runtime
                .block_on(provider.stream(&context, &options))
                .map(|_| ())
                .expect_err("invalid usage cannot become an ordinary free reply");
            server.join().expect("billing fixture completed");
            assert!(error.is_session_persistence(), "{error}");
            assert!(!error.to_string().contains("private-billing-value"));
            assert!(
                budget.admit().is_err(),
                "ambiguous billing must block further spend"
            );
            assert!(
                runtime
                    .block_on(provider.stream(&context, &options))
                    .is_err()
            );
        }
    }

    #[test]
    fn test_gitlab_absent_and_explicit_zero_usage_keep_distinct_billing_paths() {
        use futures::TryStreamExt as _;

        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("runtime");
        let context = Context::owned(
            None,
            vec![Message::User(UserMessage {
                content: UserContent::Text("hello".to_string()),
                timestamp: 1,
            })],
            Vec::new(),
        );
        let options = StreamOptions {
            api_key: Some("glpat-fixture".to_string()),
            ..StreamOptions::default()
        };
        for (body, reported_zero) in [
            (r#""answer""#, false),
            (r#"{"response":"answer"}"#, false),
            (
                r#"{"response":"answer","usage":{"input_tokens":0,"output_tokens":0,"total_tokens":0}}"#,
                true,
            ),
        ] {
            let (provider, budget, server) = metered_gitlab_fixture(body.to_string());
            let events = runtime.block_on(async {
                provider
                    .stream(&context, &options)
                    .await?
                    .try_collect::<Vec<_>>()
                    .await
            });
            server.join().expect("billing fixture completed");
            let events = events.expect("documented response or explicit zero bill");
            let Some(StreamEvent::Done { message, .. }) = events.last() else {
                panic!("missing successful terminal event");
            };
            if reported_zero {
                assert_eq!(message.usage.total_tokens, 0);
                assert!(budget.spent().abs() < f64::EPSILON);
                assert!(budget.admit().is_ok());
            } else {
                assert!(message.usage.input > 0 && message.usage.output > 0);
                assert!(budget.spent() > 0.0);
                assert!((budget.spent() - message.usage.cost.total).abs() < f64::EPSILON);
            }
            assert!(budget.snapshot().pending.abs() < f64::EPSILON);
        }
    }

    #[test]
    fn test_gitlab_empty_base_url_uses_default() {
        let p = GitLabProvider::new("model").with_base_url("");
        assert_eq!(p.base_url, DEFAULT_GITLAB_BASE);
    }

    #[test]
    fn test_gitlab_whitespace_base_url_uses_default() {
        let p = GitLabProvider::new("model").with_base_url("   \n\t  ");
        assert_eq!(p.base_url, DEFAULT_GITLAB_BASE);
    }

    #[test]
    fn test_gitlab_base_url_is_trimmed() {
        let p = GitLabProvider::new("model").with_base_url(" https://gitlab.example.com/ ");
        assert_eq!(p.base_url, "https://gitlab.example.com/");
        assert_eq!(
            p.chat_url(),
            "https://gitlab.example.com/api/v4/chat/completions"
        );
    }

    #[test]
    fn test_gitlab_native_calls_require_an_advertised_tool() {
        for tools in [Vec::new(), vec![tool_definition("other")]] {
            let events = stream_tool_response(
                serde_json::json!({
                    "response": "Ordinary answer.",
                    "tool_calls": [{
                        "id": "unrequested", "name": "echo", "arguments": {"text": "hello"}
                    }]
                }),
                tools,
            )
            .expect("text remains available without admitting an unadvertised tool");
            assert!(!events.iter().any(|event| matches!(
                event,
                StreamEvent::ToolCallStart { .. } | StreamEvent::ToolCallEnd { .. }
            )));
            assert!(matches!(
                events.last(),
                Some(StreamEvent::Done { reason: StopReason::Stop, message })
                    if matches!(message.content.as_slice(), [ContentBlock::Text(text)]
                        if text.text == "Ordinary answer.")
            ));
        }
    }

    #[test]
    fn test_gitlab_duplicate_json_keys_withhold_the_native_batch() {
        let tools = std::collections::HashSet::from(["echo".to_string()]);
        for ambiguous in [
            r#"{"name":"echo","name":"echo"}"#,
            r#"{"name":"echo","arguments":{"items":[{"text":1,"te\u0078t":2}]}}"#,
            r#"{"name":"echo","arguments":"{\"text\":1,\"text\":2}"}"#,
        ] {
            let raw = format!(r#"{{"tool_calls":[{{"name":"echo"}},{ambiguous}]}}"#);
            assert!(parse_gitlab_payload(&raw, &tools).is_err());
        }
        let ambiguous_usage = r#"{"response":"ok","usage":{"input_tokens":10,"input_tokens":1}}"#;
        assert!(parse_gitlab_payload(ambiguous_usage, &tools).is_err());
    }

    #[test]
    fn test_gitlab_malformed_native_arguments_withhold_the_entire_batch() {
        for arguments in [
            serde_json::Value::Null,
            serde_json::json!(false),
            serde_json::json!(12),
            serde_json::json!([]),
            serde_json::json!("[1, 2]"),
            serde_json::json!("null"),
            serde_json::json!("{\"text\":\"private-argument-token\""),
        ] {
            let error = stream_tool_response(
                serde_json::json!({
                    "response": "Run these tools.",
                    "tool_calls": [
                        {"id": "valid-peer", "name": "echo", "arguments": {}},
                        {"id": "private-call-token", "name": "echo", "arguments": arguments}
                    ]
                }),
                vec![tool_definition("echo")],
            )
            .expect_err("invalid peer must fail before any tool event is emitted")
            .to_string();
            assert!(error.contains("PI_TOOL_CALL_PROTOCOL"), "{error}");
            assert!(error.contains("index 1"), "{error}");
            assert!(!error.contains("private-"), "{error}");
        }
    }

    #[test]
    fn test_gitlab_native_arguments_accept_objects_and_omitted_empty_input() {
        for (arguments, expected) in [
            (None, serde_json::json!({})),
            (Some(serde_json::json!({})), serde_json::json!({})),
            (
                Some(serde_json::json!({"text": "hello"})),
                serde_json::json!({"text": "hello"}),
            ),
            (
                Some(serde_json::json!("{\"text\":\"hello\"}")),
                serde_json::json!({"text": "hello"}),
            ),
        ] {
            let mut call = serde_json::json!({"id": " call-1 ", "name": "echo"});
            if let Some(arguments) = arguments {
                call["arguments"] = arguments;
            }
            let events = stream_tool_response(
                serde_json::json!({"tool_calls": [call]}),
                vec![tool_definition("echo")],
            )
            .expect("valid native arguments");
            assert!(matches!(
                events.last(),
                Some(StreamEvent::Done { reason: StopReason::ToolUse, message })
                    if matches!(message.content.as_slice(), [ContentBlock::ToolCall(call)]
                        if call.id == "call-1" && call.arguments == expected)
            ));
        }
    }

    #[test]
    fn test_gitlab_repeated_native_and_prompt_call_is_one_invocation() {
        let call = serde_json::json!({
            "id": "call-1", "name": "echo", "arguments": {"text": "hello"}
        });
        let events = stream_tool_response(
            serde_json::json!({
                "response": format!("Checking. <pi_tool_call>{call}</pi_tool_call>"),
                "tool_calls": [call.clone(), call]
            }),
            vec![tool_definition("echo")],
        )
        .expect("matching native and textual representations identify one invocation");
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, StreamEvent::ToolCallStart { .. }))
                .count(),
            1
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, StreamEvent::ToolCallEnd { .. }))
                .count(),
            1
        );
        assert!(matches!(
            events.last(),
            Some(StreamEvent::Done { reason: StopReason::ToolUse, message })
                if matches!(message.content.as_slice(), [ContentBlock::Text(text), ContentBlock::ToolCall(call)]
                    if text.text == "Checking." && call.id == "call-1")
        ));
    }

    #[test]
    fn test_gitlab_conflicting_tool_id_withholds_native_and_prompt_batches() {
        let original = serde_json::json!({
            "id": "private-call-token", "name": "echo", "arguments": {"text": "original"}
        });
        for conflicting in [
            serde_json::json!({
                "id": "private-call-token", "name": "echo", "arguments": {"text": "private-argument-token"}
            }),
            serde_json::json!({
                "id": "private-call-token", "name": "other", "arguments": {"text": "original"}
            }),
        ] {
            for native_conflict in [false, true] {
                let response = if native_conflict {
                    serde_json::json!({"tool_calls": [original.clone(), conflicting.clone()]})
                } else {
                    serde_json::json!({
                        "response": format!("<pi_tool_call>{conflicting}</pi_tool_call>"),
                        "tool_calls": [original.clone()]
                    })
                };
                let error = stream_tool_response(
                    response,
                    vec![tool_definition("echo"), tool_definition("other")],
                )
                .expect_err("one ID cannot authorize different tool invocations")
                .to_string();
                assert!(error.contains("PI_TOOL_CALL_PROTOCOL"), "{error}");
                assert!(error.contains("conflicting"), "{error}");
                assert!(!error.contains("private-"), "{error}");
            }
        }
    }

    #[test]
    fn test_gitlab_distinct_tool_ids_preserve_repeated_intent() {
        let events = stream_tool_response(
            serde_json::json!({
                "response": "<pi_tool_call>{\"id\":\"call-2\",\"name\":\"echo\",\"arguments\":{}}</pi_tool_call>",
                "tool_calls": [{"id": "call-1", "name": "echo", "arguments": {}}]
            }),
            vec![tool_definition("echo")],
        )
        .expect("different IDs remain separate invocations");
        let ids = events
            .iter()
            .filter_map(|event| match event {
                StreamEvent::ToolCallEnd { tool_call, .. } => Some(tool_call.id.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(ids, ["call-1", "call-2"]);
    }

    #[test]
    fn test_gitlab_multi_turn_tool_call_and_tool_result_round_trip() {
        use futures::StreamExt;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock GitLab");
        let addr = listener.local_addr().expect("addr");

        let server = std::thread::spawn(move || {
            for turn in 0..2 {
                let (mut socket, _) = listener.accept().expect("accept");
                socket
                    .set_read_timeout(Some(Duration::from_millis(250)))
                    .expect("read timeout");
                let deadline = std::time::Instant::now() + Duration::from_secs(30);
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                loop {
                    let n = match socket.read(&mut buf) {
                        Ok(n) => n,
                        Err(e)
                            if matches!(
                                e.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                            ) =>
                        {
                            assert!(
                                std::time::Instant::now() < deadline,
                                "fixture timed out waiting for GitLab HTTP request"
                            );
                            continue;
                        }
                        Err(e) => panic!("read: {e}"),
                    };
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let hdrs = String::from_utf8_lossy(&raw[..hdr_end]);
                        let content_len = hdrs
                            .lines()
                            .find_map(|line| {
                                let (k, v) = line.split_once(':')?;
                                k.trim()
                                    .eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        if raw.len() >= hdr_end + 4 + content_len {
                            let body_slice = &raw[hdr_end + 4..hdr_end + 4 + content_len];
                            let req_json: serde_json::Value =
                                serde_json::from_slice(body_slice).expect("valid GitLab JSON");
                            let ctx_items = req_json["additional_context"]
                                .as_array()
                                .expect("additional_context array");
                            if turn == 0 {
                                assert!(
                                    ctx_items
                                        .iter()
                                        .any(|item| item["id"] == "pi-tool-definitions"),
                                    "turn 0 must attach tool definitions in additional_context"
                                );
                                let resp_body = serde_json::to_string(
                                    r#"Let me check.<pi_tool_call>{"id":"call_gl_1","name":"echo","arguments":{"text":"hello-gitlab"}}</pi_tool_call>"#,
                                )
                                .expect("json string");
                                write!(
                                    socket,
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                    resp_body.len(),
                                    resp_body
                                )
                                .expect("write turn 0");
                            } else {
                                assert!(
                                    ctx_items.iter().any(|item| {
                                        item["content"]
                                            .as_str()
                                            .is_some_and(|c| c.contains("tool-output-42"))
                                    }),
                                    "turn 1 must forward ToolResult in additional_context"
                                );
                                let resp_body = r#"{"response":"Echo returned tool-output-42.","usage":{"input_tokens":50,"output_tokens":12}}"#;
                                write!(
                                    socket,
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                    resp_body.len(),
                                    resp_body
                                )
                                .expect("write turn 1");
                            }
                            break;
                        }
                    }
                }
            }
        });

        let provider =
            GitLabProvider::new("gitlab-duo-chat").with_base_url(format!("http://{addr}"));
        let caps = provider.capabilities();
        assert!(caps.multi_turn && caps.tool_use && !caps.native_tool_wire && !caps.streaming);

        let tools = vec![ToolDef {
            name: "echo".to_string(),
            description: "Echo text".to_string(),
            parameters: serde_json::json!({"type": "object", "properties": {"text": {"type": "string"}}}),
        }];
        let options = StreamOptions {
            api_key: Some("glpat-test".to_string()),
            ..StreamOptions::default()
        };

        let rt = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("rt");
        rt.block_on(async {
            let user_msg = Message::User(UserMessage {
                content: UserContent::Text("Echo hello-gitlab".to_string()),
                timestamp: 1,
            });
            let ctx1 = Context::owned(None, vec![user_msg.clone()], tools.clone());
            let events1: Vec<StreamEvent> = provider
                .stream(&ctx1, &options)
                .await
                .expect("turn 0 stream")
                .map(|e| e.expect("event"))
                .collect()
                .await;
            assert!(events1.iter().any(|e| matches!(e, StreamEvent::ToolCallEnd { tool_call, .. } if tool_call.name == "echo" && tool_call.id == "call_gl_1")));
            let Some(StreamEvent::Done {
                reason: StopReason::ToolUse,
                message: asst1,
            }) = events1.last().cloned()
            else {
                panic!("expected ToolUse Done on turn 0, got {events1:?}");
            };
            assert!(asst1.usage.total_tokens > 0);

            let tool_res = Message::ToolResult(std::sync::Arc::new(crate::model::ToolResultMessage {
                tool_call_id: "call_gl_1".to_string(),
                tool_name: "echo".to_string(),
                content: vec![ContentBlock::Text(TextContent::new("tool-output-42"))],
                details: None,
                is_error: false,
                timestamp: 2,
            }));
            let ctx2 = Context::owned(
                None,
                vec![user_msg, Message::assistant(asst1), tool_res],
                tools,
            );
            let events2: Vec<StreamEvent> = provider
                .stream(&ctx2, &options)
                .await
                .expect("turn 1 stream")
                .map(|e| e.expect("event"))
                .collect()
                .await;
            let Some(StreamEvent::Done {
                reason: StopReason::Stop,
                message: asst2,
            }) = events2.last()
            else {
                panic!("expected Stop Done on turn 1, got {events2:?}");
            };
            assert_eq!(asst2.usage.input, 50);
            assert_eq!(asst2.usage.output, 12);
            assert_eq!(asst2.usage.total_tokens, 62);
        });
        server.join().expect("join server");
    }
}

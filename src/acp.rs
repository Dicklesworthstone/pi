//! ACP (Agent Client Protocol) support for Zed editor integration.
//!
//! ACP is a JSON-RPC 2.0 protocol over stdio that Zed editor uses to
//! communicate with external agents. This module implements the server
//! side of the protocol, translating ACP method calls into pi's core
//! agent/session/tool infrastructure.
//!
//! ## Protocol methods
//!
//! - `initialize` — exchange capabilities and protocol version (integer)
//! - `session/new` — create a new agent session
//! - `session/prompt` — send a prompt; the response (with `stopReason`) is
//!   delivered only after the turn completes
//! - `session/cancel` — abort the current prompt turn for a session
//! - `_session/steering` — inject native input into a running turn or its
//!   follow-up queue without starting a second prompt
//! - `session/list`, `session/load`, `session/resume` — session management
//! - `session/fork` — create an independent active conversation from a session
//! - `session/set_mode` — select read-only planning or code mode
//! - `session/set_model` — switch the live session's provider/model at runtime
//! - `session/set_config_option` — set a runtime option (e.g. thinking/effort)
//!
//! ## Streaming
//!
//! Incremental output is streamed via `session/update` notifications, whose
//! `params.update.sessionUpdate` discriminator identifies the kind of update
//! (`agent_message_chunk`, `agent_thought_chunk`, `tool_call`,
//! `tool_call_update`). Clients render in real time and the in-flight
//! `session/prompt` request stays open until the turn produces a `stopReason`.

#![allow(clippy::too_many_lines)]
#![allow(clippy::significant_drop_tightening)]

mod client_files;
mod client_terminals;
mod commands;
mod content;
mod elicitation;
mod history;
mod mcp;
mod planning;
#[cfg(test)]
mod recovery_tests;
mod steering;

use crate::agent::{
    AbortHandle, AbortSignal, AgentEvent, AgentSession, ToolApprovalDecision, ToolApprovalHandler,
    ToolApprovalRequest,
};
use crate::agent_cx::AgentCx;
use crate::auth::AuthStorage;
use crate::config::Config;
use crate::error::{Error, Result};
use crate::model::ContentBlock;
use crate::models::{ModelEntry, ModelRegistry};
#[cfg(test)]
use crate::provider::StreamOptions;
use crate::provider_metadata::provider_ids_match;
use crate::providers;
use crate::sdk::{AgentSessionHandle, EventListeners, FailoverOptions};
use crate::session::{Session, SessionStoreKind};
use crate::tools::ToolRegistry;
use asupersync::channel::oneshot;
use asupersync::runtime::RuntimeHandle;
use asupersync::sync::{Mutex, OwnedMutexGuard};
use asupersync::time::{sleep, timeout, wall_now};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

// ============================================================================
// JSON-RPC 2.0 types
// ============================================================================

/// A JSON-RPC 2.0 request.
#[derive(Debug, Clone, Deserialize)]
struct JsonRpcRequest {
    jsonrpc: String,
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

/// A JSON-RPC 2.0 response.
#[derive(Debug, Clone, Serialize)]
struct JsonRpcResponse {
    jsonrpc: String,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

/// A JSON-RPC 2.0 notification (no `id` field).
#[derive(Debug, Clone, Serialize)]
struct JsonRpcNotification {
    jsonrpc: String,
    method: String,
    params: Value,
}

/// A JSON-RPC 2.0 error object.
#[derive(Debug, Clone, Serialize)]
struct JsonRpcError {
    code: i64,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<Value>,
}

// Standard JSON-RPC error codes.
const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const INTERNAL_ERROR: i64 = -32603;

// ACP-specific error codes.
const SESSION_NOT_FOUND: i64 = -32001;
const PROMPT_IN_PROGRESS: i64 = -32002;

fn json_rpc_ok(id: Value, result: Value) -> String {
    serde_json::to_string(&JsonRpcResponse {
        jsonrpc: "2.0".to_string(),
        id,
        result: Some(result),
        error: None,
    })
    .expect("serialize json-rpc response")
}

fn json_rpc_error(id: Value, code: i64, message: impl Into<String>) -> String {
    serde_json::to_string(&JsonRpcResponse {
        jsonrpc: "2.0".to_string(),
        id,
        result: None,
        error: Some(JsonRpcError {
            code,
            message: message.into(),
            data: None,
        }),
    })
    .expect("serialize json-rpc error")
}

fn json_rpc_notification(method: &str, params: Value) -> String {
    serde_json::to_string(&JsonRpcNotification {
        jsonrpc: "2.0".to_string(),
        method: method.to_string(),
        params,
    })
    .expect("serialize json-rpc notification")
}

// ============================================================================
// ACP Protocol types
// ============================================================================

type AcpSessionsMap = Arc<Mutex<HashMap<String, Arc<Mutex<AcpSessionState>>>>>;
type PendingPermissionMap = Arc<StdMutex<HashMap<String, PendingPermission>>>;

struct PendingPermission {
    session_id: String,
    request_id: Value,
    sender: oneshot::Sender<Value>,
}

/// Synchronous agent callbacks cannot wait for the editor to drain stdout.
/// Preserve the bounded FIFO, but turn saturation into a terminal transport
/// failure instead of parking an async worker inside SyncSender::send.
/// Once any frame is lost, no later response may claim a successful delivery.
#[derive(Clone)]
struct AcpOutput {
    sender: std::sync::mpsc::SyncSender<String>,
    shared: Arc<AcpOutputShared>,
}

struct AcpOutputShared {
    state: StdMutex<AcpOutputState>,
    failed: AbortHandle,
    failure: AbortSignal,
    pending_permissions: PendingPermissionMap,
    elicitation: elicitation::Requests,
    files: client_files::Requests,
    terminals: client_terminals::Requests,
}

#[derive(Default)]
struct AcpOutputState {
    failure: Option<&'static str>,
    stopping: bool,
    prompts: HashMap<String, AcpPromptState>,
    mode_changes: HashSet<String>,
}

struct AcpPromptState {
    abort: AbortHandle,
    input: Arc<steering::Mailbox>,
}

impl AcpOutputShared {
    fn record_failure(&self, state: &mut AcpOutputState, reason: &'static str) {
        state.failure.get_or_insert(reason);
        state.stopping = true;
        for prompt in state.prompts.values() {
            // Use the native abort lane. Cancelling the runtime context can
            // prevent the task from running its persistence/owner cleanup.
            prompt.abort.abort();
            drop(prompt.input.close());
        }
        self.pending_permissions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.elicitation.close();
        self.files.close();
        self.terminals.close();
        self.failed.abort();
    }

    fn fail(&self, reason: &'static str) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.record_failure(&mut state, reason);
    }
}

impl AcpOutput {
    fn new(sender: std::sync::mpsc::SyncSender<String>) -> Self {
        let (failed, failure) = AbortHandle::new();
        Self {
            sender,
            shared: Arc::new(AcpOutputShared {
                state: StdMutex::new(AcpOutputState::default()),
                failed,
                failure,
                pending_permissions: Arc::new(StdMutex::new(HashMap::new())),
                elicitation: elicitation::Requests::default(),
                files: client_files::Requests::default(),
                terminals: client_terminals::Requests::default(),
            }),
        }
    }

    fn send(&self, line: String) -> std::result::Result<(), std::sync::mpsc::TrySendError<String>> {
        self.admit(line, true)
    }

    /// Async replay can retain the unsent frame and wait for bounded
    /// backpressure. Synchronous callbacks instead call send and fail closed
    /// on overflow; they must never silently skip a delta or tool result.
    fn try_send(
        &self,
        line: String,
    ) -> std::result::Result<(), std::sync::mpsc::TrySendError<String>> {
        self.admit(line, false)
    }

    fn admit(
        &self,
        line: String,
        fail_when_full: bool,
    ) -> std::result::Result<(), std::sync::mpsc::TrySendError<String>> {
        use std::sync::mpsc::TrySendError;

        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.failure.is_some() {
            return Err(TrySendError::Disconnected(line));
        }
        let result = self.sender.try_send(line);
        match &result {
            Err(TrySendError::Full(_)) if fail_when_full => self.shared.record_failure(
                &mut state,
                "ACP output queue is full; cannot deliver all updates",
            ),
            Err(TrySendError::Disconnected(_)) => self
                .shared
                .record_failure(&mut state, "ACP output client disconnected"),
            _ => {}
        }
        result
    }

    fn failure_reason(&self) -> Option<&'static str> {
        self.shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .failure
    }

    fn prompt_is_active(&self, session_id: &str) -> bool {
        self.shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .prompts
            .contains_key(session_id)
    }

    fn begin_prompt(&self, session_id: String, abort: AbortHandle) -> Result<AcpPromptGuard> {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.stopping || state.failure.is_some() {
            abort.abort();
            return Err(Error::session("ACP output is closed to new prompts"));
        }
        if state.prompts.contains_key(&session_id) || state.mode_changes.contains(&session_id) {
            return Err(Error::session(
                "ACP session already has an active prompt or mode change",
            ));
        }
        if self.shared.files.has_write(&session_id) {
            return Err(Error::session(
                "Waiting for the editor to acknowledge a previous file write",
            ));
        }
        if self.shared.terminals.has_unsettled(&session_id) {
            return Err(Error::session(
                "Editor terminal cleanup is unconfirmed; cancel this session to retry cleanup or reconnect the editor",
            ));
        }
        let input = Arc::new(steering::Mailbox::new());
        state.prompts.insert(
            session_id.clone(),
            AcpPromptState {
                abort,
                input: Arc::clone(&input),
            },
        );
        Ok(AcpPromptGuard {
            shared: Arc::clone(&self.shared),
            output: self.clone(),
            input,
            session_id,
            started: false,
            settled: false,
        })
    }

    /// Serialize approval admission with EOF/failure cleanup. A permission
    /// inserted after finish_prompts clears the registry would have no editor
    /// left to answer it.
    fn register_permission(
        &self,
        key: String,
        session_id: &str,
        request_id: Value,
        sender: oneshot::Sender<Value>,
        frame: String,
    ) -> std::result::Result<(), &'static str> {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.stopping || state.failure.is_some() {
            return Err(state
                .failure
                .unwrap_or("permission request client is shutting down"));
        }
        if state
            .prompts
            .get(session_id)
            .is_some_and(|prompt| !prompt.input.permits_tool())
        {
            return Err("permission request superseded by queued steering");
        }
        self.shared
            .pending_permissions
            .lock()
            .map_err(|_| "permission request registry unavailable")?
            .insert(
                key,
                PendingPermission {
                    session_id: session_id.to_string(),
                    request_id,
                    sender,
                },
            );
        // Publication shares the admission lock with steering/cancel. A
        // cancellation frame can never precede this dialog's request frame.
        if self.sender.try_send(frame).is_err() {
            self.shared
                .record_failure(&mut state, "ACP permission request could not be delivered");
            return Err("permission request client disconnected");
        }
        Ok(())
    }

    fn abort_prompt(&self, session_id: &str) {
        let (cancelled, reads) = {
            let state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(prompt) = state.prompts.get(session_id) {
                prompt.input.seal();
                prompt.abort.abort();
            }
            let mut requests = self.shared.files.cancel_reads(session_id);
            requests.extend(self.shared.elicitation.cancel_session(session_id));
            (self.take_permissions(session_id), requests)
        };
        self.cancel_permissions(cancelled);
        for request_id in reads {
            let _ = self.send(json_rpc_notification(
                "$/cancel_request",
                json!({"requestId":request_id}),
            ));
        }
        self.shared.terminals.cancel_session(self, session_id);
    }

    /// Detach under the output-state lock so admission cannot race a new
    /// permission publication or cancellation of a subsequent prompt.
    fn take_permissions(&self, session_id: &str) -> Vec<PendingPermission> {
        self.shared
            .pending_permissions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extract_if(|_, permission| permission.session_id == session_id)
            .map(|(_, permission)| permission)
            .collect()
    }

    fn cancel_permissions(&self, cancelled: Vec<PendingPermission>) {
        for permission in cancelled {
            let _ = self.send(json_rpc_notification(
                "$/cancel_request",
                json!({ "requestId": permission.request_id }),
            ));
            // Closing just this response channel denies the pending tool.
            // Late editor replies cannot authorize it or affect another turn.
            drop(permission.sender);
        }
    }

    fn prompt_input(&self, session_id: &str) -> Option<Arc<steering::Mailbox>> {
        self.shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .prompts
            .get(session_id)
            .map(|prompt| Arc::clone(&prompt.input))
    }

    fn finish_steering(&self, session_id: &str) {
        if let Some(input) = self.prompt_input(session_id) {
            input.seal();
        }
    }

    fn enqueue_steering(&self, session_id: &str, input: steering::Input) {
        let state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(prompt) = state.prompts.get(session_id) else {
            drop(state);
            input.reply(self, "promptRequired");
            return;
        };
        let steer = input.is_steering();
        let admitted = prompt.input.enqueue(input);
        let cancelled = if admitted.is_ok() && steer {
            self.take_permissions(session_id)
        } else {
            Vec::new()
        };
        let reads = if admitted.is_ok() && steer {
            let mut requests = self.shared.files.cancel_reads(session_id);
            requests.extend(self.shared.elicitation.cancel_session(session_id));
            requests
        } else {
            Vec::new()
        };
        drop(state);
        self.cancel_permissions(cancelled);
        for request_id in reads {
            let _ = self.send(json_rpc_notification(
                "$/cancel_request",
                json!({"requestId":request_id}),
            ));
        }
        match admitted {
            Ok(()) => {}
            Err((input, false)) => {
                input.reply(self, "promptRequired");
            }
            Err((input, true)) => input.reply_full(self),
        }
    }

    /// Stop admission, signal every turn, and wait for their owners to return.
    /// Dropping an output clone is not proof that a session was persisted.
    async fn finish_prompts(&self) -> Result<()> {
        {
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.stopping = true;
            for prompt in state.prompts.values() {
                prompt.input.seal();
                prompt.abort.abort();
            }
        }
        self.shared
            .pending_permissions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.shared.elicitation.close();
        self.shared.files.close();
        self.shared.terminals.shutdown(self);
        let drain = async {
            loop {
                let settled = {
                    let state = self
                        .shared
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    state.prompts.is_empty() && state.mode_changes.is_empty()
                };
                if settled {
                    return;
                }
                sleep(wall_now(), Duration::from_millis(5)).await;
            }
        };
        timeout(wall_now(), Duration::from_secs(30), Box::pin(drain))
            .await
            .map_err(|_| {
                Error::session("ACP prompt cleanup timed out; persistence is incomplete")
            })?;
        if self.shared.terminals.has_pending() {
            return Err(Error::session(
                "Editor terminal cleanup could not be confirmed before ACP shutdown",
            ));
        }
        Ok(())
    }
}

/// Acquired before spawn so queued, not-yet-polled turns are also cancelled.
/// Retirement follows the durable prompt result and owner restoration.
struct AcpPromptGuard {
    shared: Arc<AcpOutputShared>,
    output: AcpOutput,
    input: Arc<steering::Mailbox>,
    session_id: String,
    started: bool,
    settled: bool,
}

impl Drop for AcpPromptGuard {
    fn drop(&mut self) {
        let pending = {
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.prompts.remove(&self.session_id);
            let pending = self.input.close();
            if self.started && !self.settled {
                self.shared.record_failure(
                    &mut state,
                    "ACP prompt task ended before session cleanup completed",
                );
            }
            pending
        };
        for input in pending {
            input.reply(&self.output, "promptRequired");
        }
    }
}

const ACP_PERMISSION_ALLOW_ONCE: &str = "allow-once";
const ACP_PERMISSION_REJECT_ONCE: &str = "reject-once";
const ACP_PERMISSION_TIMEOUT_MS: u64 = 120_000;

// Note: AcpServerCapabilities and AcpServerInfo are constructed inline
// via json!() in handle_initialize for simplicity.

/// Legacy ACP model state. Modern clients use `configOptions`; older clients
/// still require this object (not a bare model array) during session setup.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct AcpModelState {
    current_model_id: String,
    available_models: Vec<AcpModel>,
}

/// Model identifiers are opaque, provider-qualified values on both ACP
/// selection surfaces, including when the model's own ID contains slashes.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct AcpModel {
    model_id: String,
    name: String,
    description: String,
}

// ============================================================================
// ACP Session state
// ============================================================================

struct AcpSessionState {
    /// The agent session. Wrapped in Option so it can be temporarily taken
    /// out during prompt execution without holding the session lock.
    agent_session: Option<AgentSessionHandle>,
    /// Ready launch catalog plus the admitted startup entry, retained across
    /// model changes so a selected ad-hoc model remains available to return to.
    available_models: Vec<ModelEntry>,
    cwd: PathBuf,
    /// Effective settings admitted when this session was constructed.
    config: Arc<Config>,
    /// Plan review policy from the admitted workspace and explicit host flags.
    /// Ordinary editor tool permissions remain independent of this decision.
    plan_auto_approve: bool,
    /// The prompt owner carries automatic model-role authority with its SDK handle.
    plan_models: planning::ModelRoles,
    global_dir: PathBuf,
    /// Remains reachable during a turn so EOF/exit can close external tools.
    mcp: Option<Arc<mcp::SessionMcp>>,
}

// ============================================================================
// ACP Server
// ============================================================================

/// Host settings supplied by the process launching the editor agent. Reopening
/// a branch restores its own model and effort, while credentials and execution
/// controls remain runtime-only.
#[derive(Clone, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct AcpLaunchOptions {
    pub provider: Option<String>,
    pub model: Option<String>,
    pub thinking: Option<String>,
    pub models: Option<String>,
    pub api_key: Option<String>,
    pub subagent_fallback_policy: Option<crate::failover::ChildFallbackPolicy>,
    pub tools: Option<String>,
    pub no_tools: bool,
    /// Keep automatically configured built-ins within the explicit selection.
    pub no_implicit_tools: bool,
    /// Host-level refusal of all client-supplied MCP servers.
    pub no_mcp: bool,
    pub skills: Vec<String>,
    pub no_skills: bool,
    pub extensions: Vec<String>,
    /// Parsed extension flags, applied before startup/session_start hooks.
    pub extension_flags: Vec<crate::cli::ExtensionCliFlag>,
    pub no_extensions: bool,
    pub extension_policy: Option<String>,
    pub repair_policy: Option<String>,
    pub system_prompt: Option<String>,
    pub append_system_prompt: Option<String>,
    pub no_context_files: bool,
    pub hide_cwd_in_prompt: bool,
    pub max_tool_iterations: Option<usize>,
    pub max_time: Option<u64>,
    pub warn_cost: Option<f64>,
    pub max_cost: Option<f64>,
    /// Explicit launch intent; settings never implicitly arm editor sessions.
    pub prewalk: bool,
    pub prewalk_into: Option<String>,
    pub no_prewalk: bool,
    pub smol: Option<String>,
    pub slow: Option<String>,
    pub plan: Option<String>,
    /// Explicit startup intent, applied before extensions or editor prompts.
    pub plan_mode: bool,
    /// Approve exact native proposals without a separate plan-review dialog.
    pub plan_yolo: bool,
    pub advisor: Option<String>,
}

impl AcpLaunchOptions {
    #[must_use]
    pub fn from_cli(cli: &crate::cli::Cli) -> Self {
        Self {
            provider: cli.provider.clone(),
            model: cli.model.clone(),
            thinking: cli.thinking.clone(),
            models: cli.models.clone(),
            api_key: crate::models::normalize_api_key_opt(cli.api_key.clone()),
            subagent_fallback_policy: cli.subagent_fallback_policy.clone(),
            tools: cli.tools.clone(),
            no_tools: cli.no_tools,
            no_implicit_tools: cli.no_implicit_tools,
            no_mcp: cli.no_mcp,
            skills: cli.skill.clone(),
            no_skills: cli.no_skills,
            extensions: cli.extension.clone(),
            extension_flags: Vec::new(),
            no_extensions: cli.no_extensions,
            extension_policy: cli.extension_policy.clone(),
            repair_policy: cli.repair_policy.clone(),
            system_prompt: cli.system_prompt.clone(),
            append_system_prompt: cli.append_system_prompt.clone(),
            no_context_files: cli.no_context_files,
            hide_cwd_in_prompt: cli.hide_cwd_in_prompt,
            max_tool_iterations: cli.max_tool_iterations,
            max_time: cli.max_time,
            warn_cost: cli.warn_cost,
            max_cost: cli.max_cost,
            prewalk: cli.prewalk,
            prewalk_into: cli.prewalk_into.clone(),
            no_prewalk: cli.no_prewalk,
            smol: cli.smol.clone(),
            slow: cli.slow.clone(),
            plan: cli.plan.clone(),
            plan_mode: cli.plan_mode,
            plan_yolo: cli.plan_yolo,
            advisor: cli.advisor.clone(),
        }
    }

    fn selection_cli(&self) -> Result<crate::cli::Cli> {
        use clap::{CommandFactory as _, FromArgMatches as _};

        if self.no_implicit_tools && self.tools.is_none() && !self.no_tools {
            return Err(Error::validation(
                "no_implicit_tools requires an explicit tools selection or no_tools",
            ));
        }
        // The host already parsed its flags and environment once. Construct
        // neutral defaults here: re-reading unrelated typed environment flags
        // can reject a session even when the host overrode them successfully.
        let matches = crate::cli::Cli::command()
            .mut_args(|arg| arg.env(None::<&str>))
            .try_get_matches_from(["pi"])
            .map_err(|error| Error::config(error.to_string()))?;
        let mut cli = crate::cli::Cli::from_arg_matches(&matches)
            .map_err(|error| Error::config(error.to_string()))?;
        cli.provider.clone_from(&self.provider);
        cli.model.clone_from(&self.model);
        cli.thinking.clone_from(&self.thinking);
        cli.models.clone_from(&self.models);
        cli.api_key = crate::models::normalize_api_key_opt(self.api_key.clone());
        cli.subagent_fallback_policy
            .clone_from(&self.subagent_fallback_policy);
        cli.tools.clone_from(&self.tools);
        cli.no_tools = self.no_tools;
        cli.no_implicit_tools = self.no_implicit_tools;
        cli.no_mcp = self.no_mcp;
        cli.skill.clone_from(&self.skills);
        cli.no_skills = self.no_skills;
        cli.extension.clone_from(&self.extensions);
        cli.no_extensions = self.no_extensions;
        cli.extension_policy.clone_from(&self.extension_policy);
        cli.repair_policy.clone_from(&self.repair_policy);
        cli.system_prompt.clone_from(&self.system_prompt);
        cli.append_system_prompt
            .clone_from(&self.append_system_prompt);
        cli.no_context_files = self.no_context_files;
        cli.hide_cwd_in_prompt = self.hide_cwd_in_prompt;
        cli.max_tool_iterations = self.max_tool_iterations;
        cli.max_time = self.max_time;
        cli.prewalk = self.prewalk;
        cli.prewalk_into.clone_from(&self.prewalk_into);
        cli.no_prewalk = self.no_prewalk;
        cli.warn_cost = self.warn_cost;
        cli.max_cost = self.max_cost;
        cli.smol.clone_from(&self.smol);
        cli.slow.clone_from(&self.slow);
        cli.plan.clone_from(&self.plan);
        cli.plan_mode = self.plan_mode;
        cli.plan_yolo = self.plan_yolo;
        cli.advisor.clone_from(&self.advisor);
        Ok(cli)
    }
}

/// Settings provenance captured by the process launching the ACP server.
/// Relative configuration overrides remain anchored at the launch workspace.
#[derive(Clone)]
pub struct AcpSettingsSource {
    pub global_dir: PathBuf,
    pub config_override: Option<PathBuf>,
    pub workspace_trust_env: Option<String>,
    pub launch_cwd: PathBuf,
}

/// Options for starting the ACP server.
#[derive(Clone)]
pub struct AcpOptions {
    pub config: Config,
    /// None preserves a programmatic host's supplied configuration.
    pub settings_source: Option<AcpSettingsSource>,
    /// Admission for project agent definitions discovered by native subagents.
    /// Hosts without filesystem provenance default to excluding those profiles.
    pub workspace_trust_guard: Option<crate::workspace_trust::WorkspaceTrustGuard>,
    pub launch: AcpLaunchOptions,
    pub available_models: Vec<ModelEntry>,
    /// Full model registry (every known/loaded model, not just the ready ones in
    /// `available_models`). Used so a live session can switch to any registered
    /// model via `session/set_model` and resolve its credentials/headers — the
    /// `AgentSession::set_provider_model` path requires the registry to locate
    /// the target model entry.
    pub model_registry: ModelRegistry,
    pub auth: AuthStorage,
    /// Providers whose startup OAuth refresh failed. Keep only identities here;
    /// remote refresh error bodies must not reach editor protocol responses.
    pub oauth_refresh_failures: Vec<String>,
    pub runtime_handle: RuntimeHandle,
    /// When set (from the `--session-dir` CLI flag), ACP sessions persist to
    /// this directory and autosave is enabled. After an editor restart they
    /// can be reopened by ID via `session/load` or `session/resume`, as well
    /// as via `pi --session`/`--resume`. When `None`, sessions remain in-memory.
    pub session_dir: Option<PathBuf>,
    /// Initial skills catalog supplied by the host. Filesystem-backed hosts
    /// reload admitted resources for each editor workspace before extensions
    /// start; programmatic hosts retain their supplied block.
    pub skills_prompt: Option<String>,
}

impl AcpOptions {
    fn global_dir(&self) -> PathBuf {
        self.settings_source.as_ref().map_or_else(
            || {
                self.workspace_trust_guard
                    .as_ref()
                    .map_or_else(Config::global_dir, |guard| guard.global_dir().to_path_buf())
            },
            |source| source.global_dir.clone(),
        )
    }

    /// Resolve once before constructing a new, restored, or forked session.
    /// Reattaching a live session keeps that session's admitted snapshot.
    fn for_workspace(&self, cwd: &std::path::Path) -> Result<Self> {
        let mut resolved = self.clone();
        if let Some(source) = &self.settings_source {
            let config_override = source
                .config_override
                .as_deref()
                .map(|path| Config::resolve_config_override_path(path, &source.launch_cwd));
            let global = Config::load_with_roots_and_project_trust(
                config_override.as_deref(),
                &source.global_dir,
                cwd,
                false,
            )?;
            let inputs = crate::workspace_trust::TrustInputs {
                // main already recorded the launch workspace/digest only.
                cli_trust: false,
                trust_all_workspaces: global.trust_all_workspaces.unwrap_or(false),
                env_override: source.workspace_trust_env.clone(),
                interactive: false,
            };
            let state = crate::workspace_trust::establish(
                cwd,
                &source
                    .global_dir
                    .join(crate::workspace_trust::TRUST_STORE_FILE),
                &inputs,
                |_| Ok(false),
            )?;
            resolved.workspace_trust_guard = Some(
                crate::workspace_trust::WorkspaceTrustGuard::from_established(
                    cwd,
                    &state,
                    &inputs,
                    &source.global_dir,
                    config_override.as_deref(),
                ),
            );
            resolved.config = Config::load_with_roots_and_project_trust(
                config_override.as_deref(),
                &source.global_dir,
                cwd,
                state.trusted,
            )?;
            if !state.trusted
                && let Some(surface) = &state.surface
            {
                eprintln!(
                    "Warning: project-local ACP settings were skipped for untrusted workspace {}. Trust that workspace with Pi before reopening it.",
                    surface.workspace_display
                );
            }
            // Startup resources can include launch-workspace skills. Bootstrap
            // replaces this block with resources admitted for the target workspace.
            if !state.trusted
                || crate::workspace_trust::workspace_key(cwd)
                    != crate::workspace_trust::workspace_key(&source.launch_cwd)
            {
                resolved.skills_prompt = None;
            }
        } else if let Some(guard) = &resolved.workspace_trust_guard {
            guard.validate_workspace(cwd)?;
        }
        if let Some(policy) = &self.launch.subagent_fallback_policy {
            policy.apply_to_config(&mut resolved.config);
        }
        Ok(resolved)
    }
}

#[derive(Clone)]
struct AcpPermissionClient {
    out_tx: AcpOutput,
    pending: PendingPermissionMap,
    request_counter: Arc<AtomicU64>,
    timeout: Duration,
    cx: AgentCx,
}

struct PendingPermissionGuard {
    pending: PendingPermissionMap,
    key: String,
}

impl Drop for PendingPermissionGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.pending.lock() {
            guard.remove(&self.key);
        }
    }
}

impl AcpPermissionClient {
    fn handler_for_session(&self, session_id: String) -> ToolApprovalHandler {
        let client = self.clone();
        Arc::new(move |request: ToolApprovalRequest| {
            let client = client.clone();
            let session_id = session_id.clone();
            Box::pin(async move { client.request_permission(&session_id, request).await })
        })
    }

    async fn request_permission(
        &self,
        session_id: &str,
        request: ToolApprovalRequest,
    ) -> ToolApprovalDecision {
        let request_id = Value::String(format!(
            "pi-tool-permission-{}",
            self.request_counter.fetch_add(1, Ordering::SeqCst)
        ));
        let request_key = json_rpc_id_key(&request_id);
        let (reply_tx, mut reply_rx) = oneshot::channel();

        if let Err(reason) = self.out_tx.register_permission(
            request_key.clone(),
            session_id,
            request_id.clone(),
            reply_tx,
            json_rpc_permission_request(&request_id, session_id, &request),
        ) {
            return ToolApprovalDecision::deny(reason);
        }
        let _pending_guard = PendingPermissionGuard {
            pending: Arc::clone(&self.pending),
            key: request_key,
        };

        let response = timeout(
            wall_now(),
            self.timeout,
            Box::pin(reply_rx.recv(self.cx.cx())),
        )
        .await;

        match response {
            Ok(Ok(value)) => permission_response_to_decision(&value),
            Ok(Err(_)) => ToolApprovalDecision::deny("permission response channel closed"),
            Err(_) => ToolApprovalDecision::deny("permission request timed out"),
        }
    }
}

// The content decoder applies smaller semantic budgets. Bound the wire frame
// before JSON parsing as well, including metadata and escaped text, and keep
// only two unread frames rather than hundreds of attachment-bearing requests.
const MAX_ACP_INPUT_FRAME_BYTES: usize = 128 * 1024 * 1024;
const ACP_INPUT_QUEUE_CAPACITY: usize = 2;

enum AcpInput {
    Stdio(asupersync::channel::mpsc::Receiver<io::Result<String>>),
    #[cfg(test)]
    Lines(asupersync::channel::mpsc::Receiver<String>),
}

impl AcpInput {
    async fn recv(&mut self, cx: &AgentCx) -> Option<io::Result<String>> {
        match self {
            Self::Stdio(receiver) => receiver.recv(cx).await.ok(),
            #[cfg(test)]
            Self::Lines(receiver) => receiver.recv(cx).await.ok().map(Ok),
        }
    }
}

fn acp_input_limit_error(max_bytes: usize) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("PI_ACP_INPUT_LIMIT: command exceeds the {max_bytes}-byte frame limit"),
    )
}

/// LF terminates a frame; an optional CR remains part of its byte budget.
/// Reject before copying an oversized suffix, and never resynchronize through
/// a rejected frame. A bounded final frame without LF remains valid at EOF.
fn read_acp_input_frame(reader: &mut impl BufRead, max_bytes: usize) -> io::Result<Option<String>> {
    let mut frame = Vec::new();
    loop {
        let available = match reader.fill_buf() {
            Ok(available) => available,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        if available.is_empty() {
            if frame.is_empty() {
                return Ok(None);
            }
            break;
        }
        let newline = available.iter().position(|byte| *byte == b'\n');
        let take = newline.unwrap_or(available.len());
        if take > max_bytes.saturating_sub(frame.len()) {
            return Err(acp_input_limit_error(max_bytes));
        }
        frame.extend_from_slice(&available[..take]);
        reader.consume(take + usize::from(newline.is_some()));
        if newline.is_some() {
            break;
        }
    }
    String::from_utf8(frame).map(Some).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "PI_ACP_INPUT_UTF8: command is not valid UTF-8",
        )
    })
}

fn forward_acp_input(
    reader: &mut impl BufRead,
    sender: &asupersync::channel::mpsc::Sender<io::Result<String>>,
    max_bytes: usize,
) {
    loop {
        let mut frame = match read_acp_input_frame(reader, max_bytes) {
            Ok(Some(line)) => Ok(line),
            Ok(None) => return,
            Err(error) => Err(error),
        };
        let failed = frame.is_err();
        loop {
            match sender.try_send(frame) {
                Ok(()) => break,
                Err(asupersync::channel::mpsc::SendError::Full(unsent)) => {
                    frame = unsent;
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(_) => return,
            }
        }
        if failed {
            return;
        }
    }
}

/// Run the ACP server over stdio.
///
/// Reads JSON-RPC requests line-by-line from stdin, dispatches them,
/// and writes JSON-RPC responses/notifications to stdout.
pub async fn run_stdio(options: AcpOptions) -> Result<()> {
    Box::pin(run_stdio_inner(options, None)).await
}

/// Stop accepting input when the host requests shutdown, then await prompt
/// persistence, external-tool cleanup and final stdout delivery.
pub async fn run_stdio_with_shutdown(options: AcpOptions, shutdown: AbortSignal) -> Result<()> {
    Box::pin(run_stdio_inner(options, Some(shutdown))).await
}

async fn run_stdio_inner(options: AcpOptions, shutdown: Option<AbortSignal>) -> Result<()> {
    let (in_tx, in_rx) =
        asupersync::channel::mpsc::channel::<io::Result<String>>(ACP_INPUT_QUEUE_CAPACITY);
    let (out_tx, out_rx) = std::sync::mpsc::sync_channel::<String>(1024);
    let out_tx = AcpOutput::new(out_tx);

    // Stdin reader thread.
    std::thread::spawn(move || {
        let stdin = io::stdin();
        let mut reader = io::BufReader::new(stdin.lock());
        forward_acp_input(&mut reader, &in_tx, MAX_ACP_INPUT_FRAME_BYTES);
    });

    // Stdout writer thread.
    // Keep only failure state here: retaining a sender would keep our own
    // receiver alive forever when the dispatcher and prompt tasks finish.
    let writer_failure = Arc::clone(&out_tx.shared);
    let (writer_done_tx, writer_done_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let stdout = io::stdout();
        let mut writer = io::BufWriter::new(stdout.lock());
        let result = write_acp_output(out_rx, &mut writer);
        if let Err(reason) = result {
            writer_failure.fail(reason);
        }
        let _ = writer_done_tx.send(result);
    });

    let result = Box::pin(run_with_input(
        options,
        AcpInput::Stdio(in_rx),
        out_tx,
        shutdown,
    ))
    .await;
    // Prompt settlement can leave final frames queued. The process must keep
    // running until stdout flushes them, or report that delivery is incomplete.
    // A blocked OS write cannot be joined safely on an async worker.
    finish_acp_output(result, writer_done_rx, Duration::from_secs(30)).await
}

/// This blocking loop runs only on the dedicated stdout thread. Successful
/// completion means every queued frame, including the final response, flushed.
fn write_acp_output(
    receiver: std::sync::mpsc::Receiver<String>,
    writer: &mut impl Write,
) -> std::result::Result<(), &'static str> {
    for line in receiver {
        writer
            .write_all(line.as_bytes())
            .map_err(|_| "ACP stdout write failed")?;
        writer
            .write_all(b"\n")
            .map_err(|_| "ACP stdout write failed")?;
        writer.flush().map_err(|_| "ACP stdout flush failed")?;
    }
    writer.flush().map_err(|_| "ACP stdout flush failed")
}

#[allow(clippy::option_if_let_else)]
async fn finish_acp_output(
    result: Result<()>,
    completed: std::sync::mpsc::Receiver<std::result::Result<(), &'static str>>,
    deadline: Duration,
) -> Result<()> {
    let drain = async move {
        loop {
            match completed.try_recv() {
                Ok(Ok(())) => return Ok(()),
                Ok(Err(reason)) => return Err(Error::session(reason)),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    return Err(Error::session(
                        "ACP stdout writer stopped before delivery completed",
                    ));
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    sleep(wall_now(), Duration::from_millis(5)).await;
                }
            }
        }
    };
    let delivered = match timeout(wall_now(), deadline, Box::pin(drain)).await {
        Ok(delivered) => delivered,
        Err(_) => Err(Error::session(
            "ACP stdout delivery timed out; output is incomplete",
        )),
    };
    result.and(delivered)
}

#[cfg(test)]
async fn run(
    options: AcpOptions,
    in_rx: asupersync::channel::mpsc::Receiver<String>,
    out_tx: AcpOutput,
) -> Result<()> {
    Box::pin(run_with_input(
        options,
        AcpInput::Lines(in_rx),
        out_tx,
        None,
    ))
    .await
}

/// Core ACP event loop, including ordered stdin failures and owner cleanup.
async fn run_with_input(
    options: AcpOptions,
    mut input: AcpInput,
    out_tx: AcpOutput,
    shutdown: Option<AbortSignal>,
) -> Result<()> {
    let cx = AgentCx::for_current_or_request();
    let sessions: AcpSessionsMap = Arc::new(Mutex::new(HashMap::new()));
    let prompt_counter = Arc::new(AtomicU64::new(0));
    let permission_counter = Arc::new(AtomicU64::new(0));
    let pending_permissions = Arc::clone(&out_tx.shared.pending_permissions);
    let initialized = Arc::new(AtomicBool::new(false));

    // Capture dispatch errors so every exit path still tears down MCP state.
    let result: Result<()> = {
        let dispatch = async {
            while let Some(frame) = input.recv(&cx).await {
                // Buffered input can keep this future ready without returning to the
                // outer failure race. Never dispatch another request after a lost frame.
                if let Some(reason) = out_tx.failure_reason() {
                    return Err(Error::session(reason));
                }
                // Buffered input can stay ready within one poll. Stop before
                // admitting another request even if the outer race cannot run.
                if shutdown.as_ref().is_some_and(AbortSignal::is_aborted) {
                    return Ok(());
                }
                let line = match frame.and_then(|line| {
                    if line.strip_suffix('\n').unwrap_or(&line).len() > MAX_ACP_INPUT_FRAME_BYTES {
                        return Err(acp_input_limit_error(MAX_ACP_INPUT_FRAME_BYTES));
                    }
                    Ok(line)
                }) {
                    Ok(line) => line,
                    Err(error) => {
                        let _ = out_tx.send(json_rpc_error(
                            Value::Null,
                            PARSE_ERROR,
                            format!("Failed to read command: {error}"),
                        ));
                        return Err(Error::Io(Box::new(error)));
                    }
                };
                if line.trim().is_empty() {
                    continue;
                }
                let raw_message: Value = match serde_json::from_str(&line) {
                    Ok(value) => value,
                    Err(err) => {
                        let _ = out_tx.send(json_rpc_error(
                            Value::Null,
                            PARSE_ERROR,
                            format!("Parse error: {err}"),
                        ));
                        continue;
                    }
                };

                if raw_message.get("method").is_none() {
                    if !route_permission_response(&raw_message, &pending_permissions, &cx)
                        && !out_tx.shared.elicitation.route_response(&raw_message, &cx)
                        && !out_tx
                            .shared
                            .terminals
                            .route_response(&out_tx, &raw_message, &cx)
                    {
                        out_tx.shared.files.route_response(&raw_message, &cx);
                    }
                    continue;
                }

                // Parse the JSON-RPC request.
                let request: JsonRpcRequest = match serde_json::from_value(raw_message) {
                    Ok(req) => req,
                    Err(err) => {
                        let _ = out_tx.send(json_rpc_error(
                            Value::Null,
                            INVALID_REQUEST,
                            format!("Invalid request: {err}"),
                        ));
                        continue;
                    }
                };

                // Validate JSON-RPC version.
                if request.jsonrpc != "2.0" {
                    if let Some(ref id) = request.id {
                        let _ = out_tx.send(json_rpc_error(
                            id.clone(),
                            INVALID_REQUEST,
                            "Expected jsonrpc version 2.0",
                        ));
                    }
                    continue;
                }

                let id = request.id.clone().unwrap_or(Value::Null);

                match request.method.as_str() {
                    "initialize" => {
                        out_tx.shared.elicitation.negotiate(&request.params);
                        out_tx.shared.files.negotiate(&request.params);
                        out_tx.shared.terminals.negotiate(&request.params);
                        let result = handle_initialize();
                        initialized.store(true, Ordering::SeqCst);
                        let _ = out_tx.send(json_rpc_ok(id, result));
                    }

                    // `initialized` is a notification the client sends after
                    // processing the `initialize` response. We accept it silently.
                    "initialized" => {}

                    // `shutdown` is the graceful shutdown request.
                    "shutdown" => {
                        let _ = out_tx.send(json_rpc_ok(id, json!(null)));
                    }

                    // `exit` notification tells us to terminate.
                    "exit" => {
                        break;
                    }

                    "session/new" => {
                        if !initialized.load(Ordering::SeqCst) {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                INVALID_REQUEST,
                                "Server not initialized. Call 'initialize' first.",
                            ));
                            continue;
                        }

                        // Validate the entire definition list before constructing state.
                        // The constructor repeats this for non-dispatch callers/tests.
                        let validated = history::requested_cwd(&request.params)
                            .map_err(|error| error.message)
                            .and_then(|cwd| {
                                mcp::parse_servers(&request.params, &cwd, options.launch.no_mcp)
                                    .map(|_| ())
                            });
                        if let Err(error) = validated {
                            let _ = out_tx.send(json_rpc_error(id, INVALID_PARAMS, error));
                            continue;
                        }
                        let permission_client = AcpPermissionClient {
                            out_tx: out_tx.clone(),
                            pending: Arc::clone(&pending_permissions),
                            request_counter: Arc::clone(&permission_counter),
                            timeout: acp_permission_timeout(),
                            cx: cx.clone(),
                        };

                        match handle_session_new(
                            &request.params,
                            &options,
                            Some(&permission_client),
                        ) {
                            Ok((session_id, mut state)) => {
                                if let Err(error) =
                                    planning::initialize_launch(&mut state, &options, &cx).await
                                {
                                    let _ = out_tx.send(json_rpc_error(
                                        id,
                                        INVALID_PARAMS,
                                        format!("Cannot initialize session planning: {error}"),
                                    ));
                                    continue;
                                }
                                if let Err(error) = boot_acp_extensions(&mut state, &options).await
                                {
                                    let _ = out_tx.send(json_rpc_error(
                                        id,
                                        INTERNAL_ERROR,
                                        format!("Cannot load ACP extensions: {error}"),
                                    ));
                                    continue;
                                }
                                if let Err(error) =
                                    planning::initialize_models(&mut state, &cx).await
                                {
                                    let _ = out_tx.send(json_rpc_error(
                                        id,
                                        INVALID_PARAMS,
                                        format!("Cannot select session planning model: {error}"),
                                    ));
                                    continue;
                                }
                                if let Err(error) = arm_acp_prewalk(&mut state, &options).await {
                                    let _ = out_tx.send(json_rpc_error(
                                        id,
                                        INVALID_PARAMS,
                                        format!("Cannot arm prewalk: {error}"),
                                    ));
                                    continue;
                                }
                                let result = session_setup_response(&session_id, &state)?
                                    .ok_or_else(|| Error::session("New session is unavailable"))?;
                                let commands_notification =
                                    commands::for_state(&session_id, &state);
                                let mcp_state = state.mcp.clone();
                                let state_arc = Arc::new(Mutex::new(state));
                                {
                                    let mut guard = sessions.lock(&cx).await.map_err(|_| {
                                        Error::session("Session registry is unavailable")
                                    })?;
                                    guard.insert(session_id.clone(), state_arc);
                                }

                                let _ = out_tx.send(json_rpc_ok(id, result));
                                if let Some(notification) = commands_notification {
                                    history::send_line(&out_tx, notification)
                                        .await
                                        .map_err(|error| Error::session(error.message))?;
                                }
                                if let Some(mcp_state) = mcp_state {
                                    mcp::announce(&mcp_state, &session_id, &out_tx)
                                        .await
                                        .map_err(Error::session)?;
                                }
                            }
                            Err(err) => {
                                let _ = out_tx.send(json_rpc_error(
                                    id,
                                    INTERNAL_ERROR,
                                    format!("Failed to create session: {err}"),
                                ));
                            }
                        }
                    }

                    "session/prompt" => {
                        if !initialized.load(Ordering::SeqCst) {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                INVALID_REQUEST,
                                "Server not initialized",
                            ));
                            continue;
                        }

                        let session_id = request
                            .params
                            .get("sessionId")
                            .and_then(Value::as_str)
                            .map(String::from);

                        let Some(session_id) = session_id else {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                INVALID_PARAMS,
                                "Missing required parameter: sessionId",
                            ));
                            continue;
                        };

                        // Decode the complete ContentBlock[] before starting a turn.
                        // Images/audio/video stay native blocks, and embedded editor
                        // context retains its provenance without opening its URI.
                        let prompt_blocks = request.params.get("prompt").and_then(Value::as_array);
                        let Some(prompt_blocks) = prompt_blocks else {
                            let _ = out_tx.send(json_rpc_error(
                        id,
                        INVALID_PARAMS,
                        "Missing required parameter: prompt (expected array of ContentBlock)",
                    ));
                            continue;
                        };

                        let mut prompt_command = match commands::context_from_prompt(prompt_blocks)
                        {
                            Ok(Some(command)) => Some(command),
                            Ok(None) => match mcp::command_from_prompt(prompt_blocks) {
                                Ok(command) => command.map(commands::PromptCommand::Mcp),
                                Err(error) => {
                                    let _ = out_tx.send(json_rpc_error(id, INVALID_PARAMS, error));
                                    continue;
                                }
                            },
                            Err(error) => {
                                let _ = out_tx.send(json_rpc_error(id, INVALID_PARAMS, error));
                                continue;
                            }
                        };
                        let session_state = {
                            sessions
                                .lock(&cx)
                                .await
                                .map_or_else(|_| None, |guard| guard.get(&session_id).cloned())
                        };

                        let Some(session_state) = session_state else {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                SESSION_NOT_FOUND,
                                format!("Session not found: {session_id}"),
                            ));
                            continue;
                        };

                        let session_config = if let Ok(state) = session_state.lock(&cx).await {
                            if prompt_command.is_none() {
                                match commands::extension_from_prompt(
                                    prompt_blocks,
                                    state.agent_session.as_ref(),
                                ) {
                                    Ok(command) => prompt_command = command,
                                    Err(error) => {
                                        let _ =
                                            out_tx.send(json_rpc_error(id, INVALID_PARAMS, error));
                                        continue;
                                    }
                                }
                            }
                            Arc::clone(&state.config)
                        } else {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                INTERNAL_ERROR,
                                "Session settings are unavailable",
                            ));
                            continue;
                        };
                        let message_content =
                            match AcpPrompt::from_wire(prompt_blocks, &session_config) {
                                Ok(content) => content,
                                Err(err) => {
                                    let _ = out_tx.send(json_rpc_error(id, INVALID_PARAMS, err));
                                    continue;
                                }
                            };

                        // Per spec, only one prompt turn may be active per session.
                        {
                            let has_active = out_tx.session_is_busy(&session_id);
                            if has_active {
                                let _ = out_tx.send(json_rpc_error(
                                    id,
                                    PROMPT_IN_PROGRESS,
                                    format!("Session {session_id} already has an active prompt"),
                                ));
                                continue;
                            }
                        }

                        // Bump the counter so prompt-turn diagnostics stay unique even
                        // across the same session_id.
                        let _ = prompt_counter.fetch_add(1, Ordering::SeqCst);

                        let (abort_handle, abort_signal) = AbortHandle::new();
                        let mut prompt_guard =
                            match out_tx.begin_prompt(session_id.clone(), abort_handle) {
                                Ok(guard) => guard,
                                Err(error) => {
                                    let _ = out_tx.send(json_rpc_error(
                                        id,
                                        PROMPT_IN_PROGRESS,
                                        error.to_string(),
                                    ));
                                    continue;
                                }
                            };

                        // Per ACP, the server replies to session/prompt only after the
                        // turn completes — with a stopReason. Spawn the work and have
                        // the spawned task own the response (carrying the original `id`).
                        let out_tx_prompt = out_tx.clone();
                        let prompt_cx = cx.clone();
                        let prompt_session_id = session_id.clone();
                        let response_id = id.clone();

                        let spawned = options.runtime_handle.try_spawn(async move {
                            prompt_guard.started = true;
                            let stop_reason = Box::pin(run_prompt(
                                session_state,
                                message_content,
                                prompt_command,
                                abort_signal,
                                out_tx_prompt.clone(),
                                prompt_session_id.clone(),
                                prompt_cx.clone(),
                            ))
                            .await;

                            prompt_guard.settled = true;

                            let _ = out_tx_prompt.send(json_rpc_ok(
                                response_id,
                                json!({ "stopReason": stop_reason }),
                            ));
                            drop(prompt_guard);
                        });
                        if spawned.is_err() {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                INTERNAL_ERROR,
                                "Cannot start ACP prompt task",
                            ));
                        }
                    }

                    "_session/steering" => {
                        if !initialized.load(Ordering::SeqCst) {
                            if request.id.is_some() {
                                let _ = out_tx.send(json_rpc_error(
                                    id,
                                    INVALID_REQUEST,
                                    "Server not initialized",
                                ));
                            }
                            continue;
                        }
                        let Some(session_id) = request
                            .params
                            .get("sessionId")
                            .and_then(Value::as_str)
                            .filter(|id| !id.is_empty())
                        else {
                            if request.id.is_some() {
                                let _ = out_tx.send(json_rpc_error(
                                    id,
                                    INVALID_PARAMS,
                                    "sessionId required",
                                ));
                            }
                            continue;
                        };
                        let session_state = sessions
                            .lock(&cx)
                            .await
                            .ok()
                            .and_then(|sessions| sessions.get(session_id).cloned());
                        let Some(session_state) = session_state else {
                            if request.id.is_some() {
                                let _ = out_tx.send(json_rpc_error(
                                    id,
                                    INVALID_PARAMS,
                                    "Unknown ACP session",
                                ));
                            }
                            continue;
                        };
                        let session_config = if let Ok(state) = session_state.lock(&cx).await {
                            Arc::clone(&state.config)
                        } else {
                            if request.id.is_some() {
                                let _ = out_tx.send(json_rpc_error(
                                    id,
                                    INTERNAL_ERROR,
                                    "Session settings are unavailable",
                                ));
                            }
                            continue;
                        };
                        match steering::Input::parse(
                            &request.params,
                            request.id.clone(),
                            &session_config,
                        ) {
                            Ok(input) => out_tx.enqueue_steering(session_id, input),
                            Err(error) => {
                                if request.id.is_some() {
                                    let _ = out_tx.send(json_rpc_error(id, INVALID_PARAMS, error));
                                }
                            }
                        }
                        // The prompt's mailbox owns the eventual reply. Never
                        // wait here: this loop also receives editor approvals
                        // and session/cancel while the native turn is running.
                    }

                    // ACP defines session/cancel as a notification that aborts the
                    // current prompt turn for `sessionId`. We accept the request form
                    // too (some clients still send it as a request) and respond with
                    // an empty result so they don't error on a missing reply.
                    "session/cancel" => {
                        let session_id_opt = request
                            .params
                            .get("sessionId")
                            .and_then(Value::as_str)
                            .map(String::from);

                        let Some(session_id) = session_id_opt else {
                            if request.id.is_some() {
                                let _ = out_tx.send(json_rpc_error(
                                    id,
                                    INVALID_PARAMS,
                                    "Missing required parameter: sessionId",
                                ));
                            }
                            continue;
                        };

                        out_tx.abort_prompt(&session_id);

                        if request.id.is_some() {
                            let _ = out_tx.send(json_rpc_ok(id, json!({})));
                        }
                    }

                    "session/list" => {
                        if !initialized.load(Ordering::SeqCst) {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                INVALID_REQUEST,
                                "Server not initialized",
                            ));
                            continue;
                        }
                        let response =
                            match history::list(&request.params, &options, &sessions, &cx).await {
                                Ok(result) => json_rpc_ok(id, result),
                                Err(error) => json_rpc_error(id, error.code, error.message),
                            };
                        history::send_line(&out_tx, response)
                            .await
                            .map_err(|error| Error::session(error.message))?;
                    }

                    "session/load" | "session/resume" | "session/fork" => {
                        if !initialized.load(Ordering::SeqCst) {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                INVALID_REQUEST,
                                "Server not initialized",
                            ));
                            continue;
                        }
                        let session_id = match history::requested_session_id(&request.params) {
                            Ok(session_id) => session_id,
                            Err(error) => {
                                let _ = out_tx.send(json_rpc_error(id, error.code, error.message));
                                continue;
                            }
                        };
                        // Check the reservation as well as agent_session: a spawned
                        // prompt may not yet have taken the agent out of its state.
                        let busy = out_tx.session_is_busy(session_id)
                            || out_tx.shared.files.has_write(session_id)
                            || out_tx.shared.terminals.has_unsettled(session_id);
                        if busy {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                PROMPT_IN_PROGRESS,
                                "Cannot load, resume, or fork a session while a prompt, editor file write, or terminal cleanup is in progress",
                            ));
                            continue;
                        }
                        let permission_client = AcpPermissionClient {
                            out_tx: out_tx.clone(),
                            pending: Arc::clone(&pending_permissions),
                            request_counter: Arc::clone(&permission_counter),
                            timeout: acp_permission_timeout(),
                            cx: cx.clone(),
                        };
                        let replay = request.method == "session/load";
                        let result = if request.method == "session/fork" {
                            history::fork(
                                &request.params,
                                &options,
                                &permission_client,
                                &sessions,
                                &cx,
                                &out_tx,
                            )
                            .await
                        } else {
                            history::load(
                                &request.params,
                                &options,
                                &permission_client,
                                &sessions,
                                &cx,
                                &out_tx,
                                replay,
                            )
                            .await
                        };
                        // All replay notifications precede this response. Resume is
                        // intentionally history-free for clients that kept their view.
                        let response = match result {
                            Ok(mut result) => {
                                if request.method == "session/resume" {
                                    result["resumed"] = json!(true);
                                }
                                json_rpc_ok(id, result)
                            }
                            Err(error) => json_rpc_error(id, error.code, error.message),
                        };
                        history::send_line(&out_tx, response)
                            .await
                            .map_err(|error| Error::session(error.message))?;
                    }

                    "session/set_mode" => {
                        planning::dispatch(
                            &request.params,
                            id,
                            false,
                            initialized.load(Ordering::SeqCst),
                            &sessions,
                            &cx,
                            &out_tx,
                            &options.runtime_handle,
                        )
                        .await;
                    }

                    // Dynamic, per-session model switch (#105). Switches the live
                    // session's provider/model so clients can change models at runtime
                    // (e.g. to gpt-5.5) without restarting or editing static config.
                    "session/set_model" => {
                        let session_id = request
                            .params
                            .get("sessionId")
                            .and_then(Value::as_str)
                            .map(String::from);
                        let Some(session_id) = session_id else {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                INVALID_PARAMS,
                                "Missing required parameter: sessionId",
                            ));
                            continue;
                        };
                        if out_tx.session_is_busy(&session_id) {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                PROMPT_IN_PROGRESS,
                                "Cannot change model while a prompt or mode change is in progress",
                            ));
                            continue;
                        }

                        let session_state = {
                            sessions
                                .lock(&cx)
                                .await
                                .map_or_else(|_| None, |guard| guard.get(&session_id).cloned())
                        };
                        let Some(session_state) = session_state else {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                SESSION_NOT_FOUND,
                                format!("Session not found: {session_id}"),
                            ));
                            continue;
                        };

                        match apply_set_model_request(&session_state, &request.params, &cx).await {
                            Ok((provider, model)) => {
                                if let Err(error) = publish_config_options(
                                    &session_state,
                                    &session_id,
                                    &cx,
                                    &out_tx,
                                )
                                .await
                                {
                                    let _ = out_tx.send(json_rpc_error(id, INTERNAL_ERROR, error));
                                    continue;
                                }
                                let _ = out_tx.send(json_rpc_ok(
                                    id,
                                    json!({
                                        "sessionId": session_id,
                                        "model": { "provider": provider, "id": model },
                                    }),
                                ));
                            }
                            Err(msg) => {
                                let _ = out_tx.send(json_rpc_error(id, INVALID_PARAMS, msg));
                            }
                        }
                    }

                    // Dynamic, per-session config option (#105). Currently applies the
                    // reasoning/thinking effort to the live session; unknown or
                    // restart-only options return a structured error (never a silent
                    // success). See the runtime-vs-restart contract above.
                    "session/set_config_option" => {
                        if config_option_id(&request.params) == Some("mode") {
                            planning::dispatch(
                                &request.params,
                                id,
                                true,
                                initialized.load(Ordering::SeqCst),
                                &sessions,
                                &cx,
                                &out_tx,
                                &options.runtime_handle,
                            )
                            .await;
                            continue;
                        }
                        let session_id = request
                            .params
                            .get("sessionId")
                            .and_then(Value::as_str)
                            .map(String::from);
                        let Some(session_id) = session_id else {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                INVALID_PARAMS,
                                "Missing required parameter: sessionId",
                            ));
                            continue;
                        };
                        if out_tx.session_is_busy(&session_id) {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                PROMPT_IN_PROGRESS,
                                "Cannot change configuration while a prompt or mode change is in progress",
                            ));
                            continue;
                        }

                        // ACP's `configId` names the option (`name`/`key` accepted
                        // too); the value lives under `value`.
                        let Some(name) = config_option_id(&request.params) else {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                INVALID_PARAMS,
                                "Missing required parameter: configId",
                            ));
                            continue;
                        };
                        let value = request.params.get("value").cloned().unwrap_or(Value::Null);

                        // `model` is the ACP model selector: same switch as
                        // session/set_model, with the value as `provider/id` or an id.
                        let model_request = if name.eq_ignore_ascii_case("model") {
                            if let Some(model) = value.as_str() {
                                Some(json!({ "model": model }))
                            } else {
                                let _ = out_tx.send(json_rpc_error(
                                    id,
                                    INVALID_PARAMS,
                                    "Invalid value for config option 'model': expected a model id or provider/id string",
                                ));
                                continue;
                            }
                        } else {
                            None
                        };
                        let option = if model_request.is_some() {
                            None
                        } else {
                            match parse_config_option(name, &value) {
                                Ok(option) => Some(option),
                                Err(msg) => {
                                    let _ = out_tx.send(json_rpc_error(id, INVALID_PARAMS, msg));
                                    continue;
                                }
                            }
                        };

                        let session_state = {
                            sessions
                                .lock(&cx)
                                .await
                                .map_or_else(|_| None, |guard| guard.get(&session_id).cloned())
                        };
                        let Some(session_state) = session_state else {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                SESSION_NOT_FOUND,
                                format!("Session not found: {session_id}"),
                            ));
                            continue;
                        };

                        let applied = match (model_request, option) {
                            (Some(params), _) => {
                                apply_set_model_request(&session_state, &params, &cx)
                                    .await
                                    .map(drop)
                            }
                            (None, Some(option)) => {
                                apply_set_config_option(&session_state, option, &cx).await
                            }
                            (None, None) => Ok(()),
                        };
                        match applied {
                            Ok(()) => {
                                // ACP answers with the complete config state.
                                let config_options = match publish_config_options(
                                    &session_state,
                                    &session_id,
                                    &cx,
                                    &out_tx,
                                )
                                .await
                                {
                                    Ok(configuration) => configuration,
                                    Err(error) => {
                                        let _ =
                                            out_tx.send(json_rpc_error(id, INTERNAL_ERROR, error));
                                        continue;
                                    }
                                };
                                let _ = out_tx.send(json_rpc_ok(
                                    id,
                                    json!({
                                        "configOptions": config_options,
                                        "sessionId": session_id,
                                        "name": name,
                                        "applied": true,
                                    }),
                                ));
                            }
                            Err(msg) => {
                                let _ = out_tx.send(json_rpc_error(id, INVALID_PARAMS, msg));
                            }
                        }
                    }

                    // File I/O methods. Paths must be under a known session's cwd
                    // to prevent arbitrary filesystem access.
                    "read_text_file" => {
                        let path_str = match request.params.get("path").and_then(Value::as_str) {
                            Some(p) if !p.is_empty() => p,
                            _ => {
                                let _ = out_tx.send(json_rpc_error(
                                    id,
                                    INVALID_PARAMS,
                                    "Missing or empty required parameter: path",
                                ));
                                continue;
                            }
                        };
                        let session_id = match file_operation_session_id(&request.params) {
                            Ok(session_id) => session_id,
                            Err(message) => {
                                let _ = out_tx.send(json_rpc_error(id, INVALID_PARAMS, message));
                                continue;
                            }
                        };
                        let roots = match file_operation_roots(session_id, &sessions, &cx).await {
                            Ok(roots) => roots,
                            Err(msg) => {
                                let _ = out_tx.send(json_rpc_error(id, INVALID_PARAMS, msg));
                                continue;
                            }
                        };
                        let path = PathBuf::from(path_str);
                        // Containment and the byte cap belong to the actual
                        // open/read, not a pathname check before an await.
                        let read = asupersync::runtime::spawn_blocking_io(move || {
                            crate::tools::read_file_capped_within_roots_sync(
                                &path,
                                &roots,
                                MAX_ACP_TEXT_FILE_BYTES,
                            )
                        })
                        .await;
                        match read {
                            Ok(bytes) => {
                                let contents = String::from_utf8_lossy(&bytes).into_owned();
                                let _ =
                                    out_tx.send(json_rpc_ok(id, json!({ "contents": contents })));
                            }
                            Err(err) => {
                                let _ = out_tx.send(json_rpc_error(
                                    id,
                                    file_operation_error_code(&err),
                                    format!("Failed to read file: {err}"),
                                ));
                            }
                        }
                    }

                    "write_text_file" => {
                        let path_str = match request.params.get("path").and_then(Value::as_str) {
                            Some(p) if !p.is_empty() => p,
                            _ => {
                                let _ = out_tx.send(json_rpc_error(
                                    id,
                                    INVALID_PARAMS,
                                    "Missing or empty required parameter: path",
                                ));
                                continue;
                            }
                        };
                        let Some(contents) = request.params.get("contents").and_then(Value::as_str)
                        else {
                            let _ = out_tx.send(json_rpc_error(
                                id,
                                INVALID_PARAMS,
                                "Missing required parameter: contents",
                            ));
                            continue;
                        };
                        let session_id = match file_operation_session_id(&request.params) {
                            Ok(session_id) => session_id,
                            Err(message) => {
                                let _ = out_tx.send(json_rpc_error(id, INVALID_PARAMS, message));
                                continue;
                            }
                        };
                        let roots = match file_operation_roots(session_id, &sessions, &cx).await {
                            Ok(roots) => roots,
                            Err(msg) => {
                                let _ = out_tx.send(json_rpc_error(id, INVALID_PARAMS, msg));
                                continue;
                            }
                        };
                        let path = PathBuf::from(path_str);
                        let contents = contents.as_bytes().to_vec();
                        let written = asupersync::runtime::spawn_blocking_io(move || {
                            write_acp_text_file(&path, &roots, &contents)
                        })
                        .await;
                        match written {
                            Ok(()) => {
                                let _ = out_tx.send(json_rpc_ok(id, json!({ "success": true })));
                            }
                            Err(err) => {
                                let _ = out_tx.send(json_rpc_error(
                                    id,
                                    file_operation_error_code(&err),
                                    format!("Failed to write file: {err}"),
                                ));
                            }
                        }
                    }

                    // Unknown method.
                    _ => {
                        let _ = out_tx.send(json_rpc_error(
                            id,
                            METHOD_NOT_FOUND,
                            format!("Method not found: {}", request.method),
                        ));
                    }
                }
            }
            Ok(())
        };
        // Stop only dispatch. The signal must never drop prompt persistence,
        // MCP cleanup or the stdout flush that follows this scope.
        let stop = async {
            let failure = out_tx.shared.failure.wait();
            let requested = async {
                if let Some(signal) = &shutdown {
                    signal.wait().await;
                } else {
                    futures::future::pending::<()>().await;
                }
            };
            futures::pin_mut!(failure, requested);
            match futures::future::select(failure, requested).await {
                futures::future::Either::Left(_) => Err(Error::session(
                    out_tx.failure_reason().unwrap_or("ACP output failed"),
                )),
                futures::future::Either::Right(_) => Ok(()),
            }
        };
        futures::pin_mut!(dispatch, stop);
        match futures::future::select(stop, dispatch).await {
            futures::future::Either::Left((result, _))
            | futures::future::Either::Right((result, _)) => result,
        }
    };

    // Release unread frames and wake a backpressured reader before waiting
    // for prompt persistence, editor requests, and MCP ownership to settle.
    drop(input);
    let drained = out_tx.finish_prompts().await;
    mcp::shutdown(&sessions).await;
    drained?;
    if let Some(reason) = out_tx.failure_reason() {
        return Err(Error::session(reason));
    }
    result
}

// ============================================================================
// Permission request routing
// ============================================================================

const fn acp_permission_timeout() -> Duration {
    Duration::from_millis(ACP_PERMISSION_TIMEOUT_MS)
}

fn json_rpc_id_key(id: &Value) -> String {
    serde_json::to_string(id).unwrap_or_else(|_| id.to_string())
}

fn route_permission_response(
    message: &Value,
    pending: &PendingPermissionMap,
    cx: &AgentCx,
) -> bool {
    if message.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return false;
    }

    let Some(id) = message.get("id") else {
        return false;
    };
    let key = json_rpc_id_key(id);
    let response = message
        .get("result")
        .cloned()
        .or_else(|| message.get("error").map(|error| json!({ "error": error })))
        .unwrap_or(Value::Null);

    let sender = pending.lock().ok().and_then(|mut guard| guard.remove(&key));

    sender.is_some_and(|permission| {
        let _ = permission.sender.send(cx.cx(), response);
        true
    })
}

fn json_rpc_permission_request(
    request_id: &Value,
    session_id: &str,
    request: &ToolApprovalRequest,
) -> String {
    serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "session/request_permission",
        "params": {
            "sessionId": session_id,
            "toolCall": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": request.tool_call_id,
                "title": request.tool_name,
                "kind": classify_tool_kind(&request.tool_name),
                "status": "pending",
                "rawInput": request.arguments,
            },
            "options": [
                {
                    "optionId": ACP_PERMISSION_ALLOW_ONCE,
                    "name": "Allow once",
                    "kind": "allow_once",
                },
                {
                    "optionId": ACP_PERMISSION_REJECT_ONCE,
                    "name": "Reject",
                    "kind": "reject_once",
                },
            ],
        },
    }))
    .expect("serialize json-rpc permission request")
}

fn permission_response_to_decision(response: &Value) -> ToolApprovalDecision {
    if response.get("error").is_some() {
        return ToolApprovalDecision::deny("permission request failed");
    }

    let Some(outcome) = response.get("outcome") else {
        return ToolApprovalDecision::deny("permission response missing outcome");
    };
    match outcome.get("outcome").and_then(Value::as_str) {
        Some("selected") => match outcome.get("optionId").and_then(Value::as_str) {
            Some(ACP_PERMISSION_ALLOW_ONCE) => ToolApprovalDecision::Allow,
            Some(ACP_PERMISSION_REJECT_ONCE) => {
                ToolApprovalDecision::deny("permission rejected by client")
            }
            Some(_) => ToolApprovalDecision::deny("permission response selected unknown option"),
            None => ToolApprovalDecision::deny("permission response selected without optionId"),
        },
        Some("cancelled") => ToolApprovalDecision::deny("permission request cancelled"),
        Some(_) => ToolApprovalDecision::deny("permission response has unknown outcome"),
        None => ToolApprovalDecision::deny("permission response outcome malformed"),
    }
}

// ============================================================================
// Scoped file operations
// ============================================================================

const MAX_ACP_TEXT_FILE_BYTES: u64 = 10 * 1024 * 1024;

fn file_operation_session_id(params: &Value) -> std::result::Result<Option<&str>, &'static str> {
    match params.get("sessionId") {
        None => Ok(None),
        Some(Value::String(id)) if !id.trim().is_empty() => Ok(Some(id)),
        // Only omission selects the legacy union of workspaces. An invalid
        // explicit scope must never silently grant access to other sessions.
        Some(_) => Err("sessionId must be a non-empty string when supplied"),
    }
}

fn file_operation_error_code(error: &io::Error) -> i64 {
    match error.kind() {
        io::ErrorKind::PermissionDenied
        | io::ErrorKind::InvalidInput
        | io::ErrorKind::IsADirectory
        | io::ErrorKind::NotADirectory => INVALID_PARAMS,
        _ => INTERNAL_ERROR,
    }
}

/// Snapshot the host-owned roots before entering blocking file I/O. The scoped
/// read/replacement primitives validate the actual opened source or pinned
/// replacement parent against these roots; a separate canonicalize-then-open
/// check would allow symlink swaps and dangling links to escape the workspace.
async fn file_operation_roots(
    session_id: Option<&str>,
    sessions: &AcpSessionsMap,
    cx: &AgentCx,
) -> std::result::Result<Vec<PathBuf>, String> {
    let states = {
        let guard = sessions
            .lock(cx)
            .await
            .map_err(|e| format!("Lock failed: {e}"))?;
        if guard.is_empty() {
            return Err("No active sessions — cannot validate file path".to_string());
        }
        if let Some(sid) = session_id {
            vec![
                guard
                    .get(sid)
                    .cloned()
                    .ok_or_else(|| format!("Session not found: {sid}"))?,
            ]
        } else {
            guard.values().cloned().collect::<Vec<_>>()
        }
    };
    let mut roots = Vec::with_capacity(states.len());
    for state in states {
        let guard = state
            .lock(cx)
            .await
            .map_err(|_| "Session lock failed".to_string())?;
        roots.push(guard.cwd.clone());
    }
    Ok(roots)
}

fn write_acp_text_file(
    path: &std::path::Path,
    roots: &[PathBuf],
    contents: &[u8],
) -> io::Result<()> {
    // Preserve the existing process-cwd interpretation of relative protocol
    // paths. The read primitive resolves them the same way; in particular a
    // bare filename must not hand an empty parent to atomic replacement.
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    // Refuse special files and final symlinks, including dangling links whose
    // target does not exist yet. An atomic replacement also avoids modifying
    // an outside inode through an otherwise in-workspace hard link.
    match std::fs::symlink_metadata(&path) {
        Ok(metadata) if !metadata.is_file() => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ACP writes require a regular file or a new file path",
            ));
        }
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    crate::tools::atomic_replace_file(&path, roots, contents)
}

// ============================================================================
// Method handlers
// ============================================================================

fn handle_initialize() -> Value {
    let version = env!("CARGO_PKG_VERSION");
    json!({
        "protocolVersion": 1,
        "agentInfo": {
            "name": "pi-agent",
            "version": version,
        },
        "agentCapabilities": {
            // Loads replay the selected conversation before responding and
            // reopen persisted stores when --session-dir is configured.
            "loadSession": true,
            "mcpCapabilities": {
                "http": true,
                "sse": true,
            },
            "promptCapabilities": content::prompt_capabilities(),
            // Fork is the optional ACP v1 draft capability, not protocol v2.
            "sessionCapabilities": { "list": {}, "resume": {}, "fork": {} },
            "_meta": {
                "pi.dev": {
                    "toolApproval": true,
                    "requestPermission": true,
                },
            },
        },
        "authMethods": [],
        "_meta": { "steering": { "supported": true } },
    })
}

fn acp_model_registry(options: &AcpOptions) -> ModelRegistry {
    let mut registry = options.model_registry.clone();
    // A supplied catalog may add host models, but must not resurrect rows
    // removed from an extension's authoritative provider snapshot.
    let host_entries = options
        .available_models
        .iter()
        .filter(|entry| !registry.extension_provider_was_registered(&entry.model.provider))
        .cloned()
        .collect();
    registry.merge_missing_entries(host_entries);
    registry
}

fn admitted_acp_model_choices(
    options: &AcpOptions,
    registry: &ModelRegistry,
    cwd: &std::path::Path,
) -> Vec<ModelEntry> {
    crate::app::model_choices_for_workspace(
        registry
            .refresh_model_choices(&options.available_models, false)
            .into_iter()
            .cloned()
            .collect(),
        &options.config,
        cwd,
    )
}

/// ACP's admitted catalog retains its order for automatic selection. Explicit
/// defaults, model roles, and scope are resolved by the shared selector first.
fn acp_automatic_fallback(
    options: &AcpOptions,
    registry: &ModelRegistry,
    cwd: &std::path::Path,
) -> crate::app::AutomaticModelFallback {
    let available_models = admitted_acp_model_choices(options, registry, cwd);
    let preferred = options
        .config
        .default_provider
        .as_deref()
        .and_then(|provider| {
            let exact_provider_exists = registry.extension_provider_was_registered(provider)
                || registry.models().iter().any(|entry| {
                    entry
                        .model
                        .provider
                        .trim()
                        .eq_ignore_ascii_case(provider.trim())
                });
            available_models.iter().find(|entry| {
                if exact_provider_exists {
                    entry
                        .model
                        .provider
                        .trim()
                        .eq_ignore_ascii_case(provider.trim())
                } else {
                    provider_ids_match(&entry.model.provider, provider)
                }
            })
        });
    let model_entry = preferred.or_else(|| available_models.first()).cloned();
    let warning = if preferred.is_none() {
        options
            .config
            .default_provider
            .as_deref()
            .and_then(|provider| {
                model_entry.as_ref().map(|entry| {
                    format!(
                        "Configured default_provider '{provider}' has no admitted ACP model. \
                         Using {}/{}. Check default_provider, disabled_providers and credentials, run pi --list-models, \
                         or use --provider/--model to select a destination explicitly.",
                        entry.model.provider, entry.model.id,
                    )
                })
            })
    } else {
        None
    };
    crate::app::AutomaticModelFallback {
        model_entry,
        warning,
    }
}

fn resolve_acp_thinking_level(
    config: &Config,
    model_entry: &ModelEntry,
) -> crate::model::ThinkingLevel {
    let requested = config
        .default_thinking_level
        .as_deref()
        .and_then(|value| value.parse().ok())
        .unwrap_or(crate::model::ThinkingLevel::XHigh);
    model_entry.clamp_thinking_level(requested)
}

/// Resolve against the actual new/reopened session, without constructing a
/// throwaway agent. Saved branches keep their identity and effort; fresh
/// conversations share the CLI's configured-model, role, and scope resolution.
fn resolve_acp_selection(
    session: &Session,
    cwd: &std::path::Path,
    options: &AcpOptions,
    cli: &mut crate::cli::Cli,
) -> Result<crate::app::ModelSelection> {
    let mut registry = acp_model_registry(options);
    let mut scoped_models = Vec::new();
    if let Some((provider, model)) = session.effective_model_for_current_path() {
        let entry = registry.resolve(&provider, &model).ok_or_else(|| {
            Error::provider(
                "acp",
                format!(
                    "Saved session model is not registered: {provider}/{model}. \
                     Restore that provider's model registration or choose a registered \
                     model in a new session; use pi --list-models to inspect the catalog."
                ),
            )
        })?;
        cli.provider = Some(provider);
        cli.model = Some(model);
        // A launch option configures new conversations, never the loaded branch.
        cli.thinking =
            Some(match session.effective_thinking_level_for_current_path() {
                Some(level) => entry
                    .clamp_thinking_level(level.parse().map_err(|_| {
                        Error::session("Saved session has an invalid thinking level")
                    })?)
                    .to_string(),
                None => resolve_acp_thinking_level(&options.config, &entry).to_string(),
            });
        registry.merge_missing_entries(vec![entry]);
    } else if cli.provider.is_none() && cli.model.is_none() {
        let scope_override = options
            .config
            .model_scope_overrides
            .as_deref()
            .and_then(|overrides| crate::failover::best_scope_override(overrides, cwd));
        let patterns = cli
            .models
            .as_deref()
            .map(crate::app::parse_models_arg)
            .or_else(|| scope_override.and_then(|scope| scope.enabled_models.clone()))
            .or_else(|| options.config.enabled_models.clone())
            .unwrap_or_default();
        scoped_models = crate::app::resolve_startup_model_scope(
            cli,
            session,
            &patterns,
            &registry,
            &options.config,
            cwd,
        )
        .map_err(|error| Error::config(error.to_string()))?;
        if scoped_models.is_empty()
            && cli
                .api_key
                .as_deref()
                .is_some_and(|key| !key.trim().is_empty())
        {
            return Err(Error::config(
                "--api-key requires a model to be specified via --provider/--model or --models",
            ));
        }
    }
    let fallback = acp_automatic_fallback(options, &registry, cwd);
    crate::app::select_model_and_thinking_with_fallback(
        cli,
        &options.config,
        session,
        &registry,
        &scoped_models,
        &options.global_dir(),
        Some(fallback),
    )
    .map_err(|error| Error::config(error.to_string()))
}

/// Build pi's shared system prompt with the host's explicit prompt, context,
/// cwd, and tool controls, plus the editor note. An unreadable explicit prompt
/// rejects session construction instead of silently replacing host instructions.
fn build_acp_system_prompt(
    cli: &crate::cli::Cli,
    cwd: &std::path::Path,
    global_dir: &std::path::Path,
    enabled_tools: &[&str],
    config: &Config,
    skills_prompt: Option<&str>,
) -> Result<String> {
    let test_mode = std::env::var_os("PI_TEST_MODE").is_some();
    let foreign_rules = if config.foreign_rules_enabled() && !test_mode && !cli.no_context_files {
        crate::context_files::discover_foreign_rules(cwd)
    } else {
        crate::context_files::ForeignRules::default()
    };
    let package_dir = crate::app::stable_package_dir(&Config::package_dir(), Some(cwd));
    let mut prompt = crate::app::build_system_prompt(
        cli,
        cwd,
        enabled_tools,
        skills_prompt.filter(|block| enabled_tools.contains(&"read") && !block.is_empty()),
        global_dir,
        &package_dir,
        test_mode,
        !cli.hide_cwd_in_prompt,
        Some(&foreign_rules),
        config,
    )
    .map_err(|error| Error::config(format!("Cannot build ACP system prompt: {error}")))?;
    prompt.push_str(
        "\n\nYou are running inside the user's editor via ACP (Agent Client \
         Protocol). When making file changes, explain what you're doing.",
    );
    Ok(prompt)
}

/// Apply host tool policy and the editor's explicitly negotiated form UI.
/// submit_plan is installed by the native SDK only after entering plan mode,
/// bound to this session's exact review owner. Every tool still reaches the
/// editor's ordinary permission hook; answering a form grants no permission.
fn acp_enabled_tools(cli: &crate::cli::Cli, config: &Config, form_supported: bool) -> Vec<String> {
    cli.enabled_tools(config)
        .into_iter()
        .filter(|name| *name != "submit_plan" && (*name != "ask" || form_supported))
        .map(String::from)
        .collect()
}

/// Build the backing session for a new ACP session.
///
/// When `--session-dir` is configured, the session persists to that directory
/// using the configured store kind, and autosave is enabled (`save_enabled =
/// true`) so the ACP session can be resumed later via `pi --session`/`--resume`
/// (#102). Without it, ACP keeps its existing in-memory, non-persisted behavior.
/// Takes the two inputs it needs (rather than the whole `AcpOptions`) so it can
/// be unit-tested without constructing auth/runtime handles.
/// Resolve the session persistence directory for `pi --acp`.
///
/// Mirrors interactive/RPC CLI behavior: sessions persist per-project under
/// `Config::sessions_dir()` (or `--session-dir` when specified) unless
/// `--no-session` disables persistence.
#[must_use]
pub fn resolve_acp_session_dir(cli: &crate::cli::Cli) -> Option<PathBuf> {
    if cli.no_session {
        None
    } else {
        Some(
            cli.session_dir
                .as_ref()
                .map_or_else(Config::sessions_dir, PathBuf::from),
        )
    }
}

fn new_acp_session(
    session_dir: Option<&PathBuf>,
    config: &Config,
    cwd: &std::path::Path,
) -> (Session, bool) {
    let mut session = session_dir.map_or_else(Session::in_memory, |dir| {
        Session::create_with_dir_and_store(Some(dir.clone()), SessionStoreKind::from_config(config))
    });
    if session_dir.is_some() && config.session_v2_sidecar_enabled() {
        session.enable_v2_live_sync();
    }
    session.header.cwd = cwd.display().to_string();
    (session, session_dir.is_some())
}

fn handle_session_new(
    params: &Value,
    options: &AcpOptions,
    permission_client: Option<&AcpPermissionClient>,
) -> Result<(String, AcpSessionState)> {
    let cwd = history::requested_cwd(params).map_err(|error| Error::session(error.message))?;
    let servers = mcp::parse_servers(params, &cwd, options.launch.no_mcp)
        .map_err(Error::session)?
        .unwrap_or_default();
    let options = options.for_workspace(&cwd)?;

    // Create the backing session. Persists to disk when --session-dir is set
    // (save_enabled), otherwise in-memory (existing default behavior).
    let (session, save_enabled) =
        new_acp_session(options.session_dir.as_ref(), &options.config, &cwd);
    let (id, mut state) = build_acp_session_with_budget(
        session,
        save_enabled,
        cwd.clone(),
        &options,
        permission_client,
        None,
    )?;
    let mcp_state = mcp::prepare(&cwd, &state.global_dir, servers);
    if let (Some(agent), Some(mcp_state)) = (state.agent_session.as_mut(), mcp_state.as_ref()) {
        mcp::mount(agent.session_mut(), mcp_state);
    }
    state.mcp = mcp_state;
    Ok((id, state))
}

/// New and reopened sessions use the same tool registry, approval handler,
/// auth resolution, system prompt, and persistence owner. Restore the selected
/// branch's settings instead of another branch's header tip or startup defaults.
fn build_acp_session(
    session: Session,
    save_enabled: bool,
    cwd: PathBuf,
    options: &AcpOptions,
    permission_client: Option<&AcpPermissionClient>,
) -> Result<(String, AcpSessionState)> {
    let options = options.for_workspace(&cwd)?;
    build_acp_session_with_budget(
        session,
        save_enabled,
        cwd,
        &options,
        permission_client,
        None,
    )
}

/// Forks keep their source's live account, including pending requests, while
/// receiving independent tools, editor permissions, terminals and MCP state.
/// Callers resolve options.for_workspace once before backing-store/budget
/// creation and pass that same snapshot throughout construction.
fn build_acp_session_with_budget(
    mut session: Session,
    save_enabled: bool,
    cwd: PathBuf,
    options: &AcpOptions,
    permission_client: Option<&AcpPermissionClient>,
    inherited_budget: Option<crate::cost::CostBudget>,
) -> Result<(String, AcpSessionState)> {
    // ACP exposes both the saved transcript and task state. A bounded V2 tail
    // may omit the last todo mutation, so restore the backing store before a
    // newly registered tool can mistake the omitted state for an empty list.
    session.ensure_full_v2_hydration_before_save()?;
    let session_id = session.header.id.clone();
    let mut auth = options.auth.clone();
    auth.set_command_working_directory(&cwd)?;

    let mut cli = options.launch.selection_cli()?;
    let form_supported =
        permission_client.is_some_and(|client| client.out_tx.shared.elicitation.supported());
    let enabled_tools = acp_enabled_tools(&cli, &options.config, form_supported);
    let enabled_tools: Vec<&str> = enabled_tools.iter().map(String::as_str).collect();
    let tools = if cli.builtin_tools_disabled(&options.config) {
        ToolRegistry::without_builtins(Some(&options.config))
    } else {
        let mut registry = ToolRegistry::with_builtin_tool_policy(
            &enabled_tools,
            &cwd,
            Some(&options.config),
            None,
            None,
            options
                .workspace_trust_guard
                .as_ref()
                .is_some_and(crate::workspace_trust::WorkspaceTrustGuard::trusted),
            options.workspace_trust_guard.as_ref(),
            cli.implicit_tools_allowed(&options.config),
        );
        registry.promote_tools(&cli.explicit_tools());
        registry
    };
    client_files::bind(
        &tools,
        permission_client,
        &session_id,
        &cwd,
        options.session_dir.as_ref(),
    )?;
    client_terminals::bind(&tools, permission_client, &session_id, &cwd)?;

    let selection = resolve_acp_selection(&session, &cwd, options, &mut cli)?;
    if let Some(message) = &selection.fallback_message {
        eprintln!("Warning: {message}");
    }
    let model_entry = &selection.model_entry;
    if cli.api_key.is_none()
        && options
            .oauth_refresh_failures
            .iter()
            .any(|provider| provider_ids_match(provider, &model_entry.model.provider))
    {
        return Err(Error::auth(format!(
            "OAuth token refresh failed for {}; run `pi auth login {}` to renew it",
            model_entry.model.provider, model_entry.model.provider,
        )));
    }
    let api_key = crate::app::resolve_api_key(&auth, &cli, model_entry)
        .map_err(|error| Error::provider("acp", error.to_string()))?;
    let stream_options =
        crate::app::build_stream_options(&options.config, api_key, &selection, &session);
    let mut registry = acp_model_registry(options);
    registry.merge_missing_entries(vec![model_entry.clone()]);
    crate::app::update_session_for_selection(&mut session, &selection, &registry);
    let mut available_models = admitted_acp_model_choices(options, &registry, &cwd);
    if cli.api_key.is_some() {
        // The host admits the full registry when --api-key is supplied, but
        // runtime overrides belong only to the selected provider. Do not offer
        // another provider's uncredentialed models as usable choices.
        available_models.retain(|entry| {
            crate::models::model_entry_is_ready(entry)
                || entry
                    .model
                    .provider
                    .eq_ignore_ascii_case(&model_entry.model.provider)
        });
    }
    if !available_models.iter().any(|entry| {
        entry
            .model
            .provider
            .trim()
            .eq_ignore_ascii_case(model_entry.model.provider.trim())
            && entry
                .model
                .id
                .trim()
                .eq_ignore_ascii_case(model_entry.model.id.trim())
    }) {
        available_models.push(model_entry.clone());
    }

    let provider = providers::create_provider_with_auth(model_entry, None, Some(&auth))
        .map_err(|e| Error::provider("acp", e.to_string()))?;

    let system_prompt = build_acp_system_prompt(
        &cli,
        &cwd,
        &options.global_dir(),
        &enabled_tools,
        &options.config,
        options.skills_prompt.as_deref(),
    )?;

    let agent_config = crate::agent::AgentConfig {
        system_prompt: Some(system_prompt),
        max_tool_iterations: cli.max_tool_iterations.map_or_else(
            crate::agent::resolved_max_tool_iterations_default,
            |limit| crate::agent::clamp_max_tool_iterations(Some(limit)),
        ),
        stream_options,
        block_images: options.config.image_block_images(),
        model_accepts_images: model_entry
            .model
            .input
            .contains(&crate::provider::InputType::Image),
        fail_closed_hooks: options.config.fail_closed_hooks(),
        tool_approval: permission_client
            .map(|client| client.handler_for_session(session_id.clone())),
        keyword_settings: options.config.keywords.clone(),
        max_time: cli.max_time.map(Duration::from_secs),
        cost_budget: crate::cost::resolve_budget(
            &session,
            options.config.session.as_ref(),
            cli.warn_cost,
            cli.max_cost,
            inherited_budget,
        )?,
        turn_recovery: options.config.turn_recovery_mode(),
        approval_state: None,
        bash_settings: options.config.bash.clone(),
        // Configured vault mode and patterns, as the CLI and SDK apply them.
        secrets: options.config.secrets.clone(),
    };

    let agent = crate::agent::Agent::new(provider, tools, agent_config);
    let session_arc = Arc::new(Mutex::new(session));
    let compaction_settings = options
        .config
        .resolved_compaction_settings(model_entry.model.context_window);

    // Wire the model registry and auth storage so the session can switch
    // provider/model at runtime via `session/set_model` (set_provider_model
    // needs the registry to find the target model and resolve its credentials).
    let mut agent_session =
        AgentSession::new(agent, session_arc, save_enabled, compaction_settings)
            .with_runtime_handle(options.runtime_handle.clone())
            .with_model_registry(registry.clone())
            .with_auth_storage(auth.clone())
            .with_api_key_override(cli.api_key.clone())
            .with_memory_settings(options.config.memory.as_ref());
    agent_session.set_child_fallback_policy(cli.subagent_fallback_policy.clone());
    if enabled_tools.contains(&"ask")
        && let Some(client) = permission_client
    {
        agent_session
            .agent
            .extend_tools(vec![elicitation::tool(client.out_tx.clone(), &session_id)]);
    }
    if enabled_tools.contains(&"todo") {
        // The task list belongs to this session's authoritative branch-aware
        // store. In particular, restored and forked sessions must not retain
        // a tool bound to another session's state.
        let todo_session = Arc::clone(&agent_session.session);
        agent_session.agent.extend_tools(vec![
            Box::new(crate::todo::TodoTool::new(todo_session)) as Box<dyn crate::tools::Tool>
        ]);
    }
    // Keep the exact configured AgentSession for the lifetime of the editor
    // session. The SDK owns one durable recovery driver and its cross-turn
    // fallback state; rebuilding a handle per prompt would lose that state.
    let plan_auto_approve = cli.plan_yolo || options.config.plan_auto_approve();
    let plan_models = planning::ModelRoles::new(&cli, &options.config);
    let agent_session =
        AgentSessionHandle::from_session_with_listeners(agent_session, EventListeners::default())
            .with_retry(crate::failover::RetryPolicy::from_config(&options.config))
            .with_failover(FailoverOptions::from_config(
                &options.config,
                registry.models().to_vec(),
                auth,
                cli.api_key,
            ));

    Ok((
        session_id,
        AcpSessionState {
            agent_session: Some(agent_session),
            available_models,
            cwd,
            config: Arc::new(options.config.clone()),
            plan_auto_approve,
            plan_models,
            global_dir: options.global_dir(),
            mcp: None,
        },
    ))
}

/// Apply explicit host intent before the new/restored session is admitted to
/// the editor. Reattaching an already live session does not re-arm a consumed
/// handoff. Resolve policy and credentials in the editor's requested workspace.
async fn arm_acp_prewalk(state: &mut AcpSessionState, options: &AcpOptions) -> Result<()> {
    let cli = options.launch.selection_cli()?;
    if cli.no_prewalk || (!cli.prewalk && cli.prewalk_into.is_none()) {
        return Ok(());
    }
    let workspace_options = options.for_workspace(&state.cwd)?;
    let config = &workspace_options.config;
    let handle = state
        .agent_session
        .as_mut()
        .ok_or_else(|| Error::session("Cannot arm prewalk while the session is busy"))?;
    let registry = handle
        .session()
        .model_registry_snapshot()?
        .ok_or_else(|| Error::config("Prewalk requires a model registry"))?;
    let target = crate::app::resolve_prewalk_target(
        cli.prewalk_into
            .as_deref()
            .unwrap_or_else(|| config.prewalk_into()),
        &cli,
        config,
        &registry,
        &state.cwd,
    )
    .map_err(|error| Error::config(error.to_string()))?;
    handle.arm_prewalk(target).await?;
    Ok(())
}

/// Resolve resources from the host's captured settings roots. An editor may
/// request a different workspace, but cannot rebind a launch-time override.
fn acp_resource_roots(
    options: &AcpOptions,
    cwd: &std::path::Path,
) -> crate::package_manager::ResolveRoots {
    let global_dir = options.global_dir();
    let config_override = options
        .settings_source
        .as_ref()
        .and_then(|source| {
            source
                .config_override
                .as_deref()
                .map(|path| Config::resolve_config_override_path(path, &source.launch_cwd))
        })
        .or_else(|| {
            options
                .workspace_trust_guard
                .as_ref()
                .and_then(|guard| guard.config_override().map(std::path::Path::to_path_buf))
        });
    let project_settings_enabled = config_override.is_none()
        && options
            .workspace_trust_guard
            .as_ref()
            .is_some_and(crate::workspace_trust::WorkspaceTrustGuard::trusted);
    crate::package_manager::ResolveRoots {
        global_settings_path: config_override.unwrap_or_else(|| global_dir.join("settings.json")),
        project_settings_path: cwd.join(Config::project_dir()).join("settings.json"),
        global_base_dir: global_dir,
        project_base_dir: cwd.join(Config::project_dir()),
        project_settings_enabled,
        home_dir: dirs::home_dir(),
    }
}

/// Explicit host paths keep their launch origin even when they do not exist.
/// Otherwise a same-named file in the requested workspace could replace them.
fn acp_explicit_skill_paths(options: &AcpOptions) -> Vec<String> {
    options
        .launch
        .skills
        .iter()
        .map(|raw| {
            let trimmed = raw.trim();
            let candidate = std::path::Path::new(trimmed);
            if trimmed.is_empty() || trimmed.starts_with('~') || candidate.is_absolute() {
                return raw.clone();
            }
            options.settings_source.as_ref().map_or_else(
                || raw.clone(),
                |source| {
                    source
                        .launch_cwd
                        .join(candidate)
                        .to_string_lossy()
                        .into_owned()
                },
            )
        })
        .collect()
}

fn install_acp_skills_prompt(
    state: &mut AcpSessionState,
    options: &AcpOptions,
    resources: &crate::resources::ResourceLoader,
) -> Result<()> {
    let loaded = resources.format_skills_for_prompt();
    let skills_prompt =
        if options.settings_source.is_some() || options.workspace_trust_guard.is_some() {
            loaded
        } else {
            let mut supplied = options.skills_prompt.clone().unwrap_or_default();
            supplied.push_str(&loaded);
            supplied
        };
    let cli = options.launch.selection_cli()?;
    let ask_available = state
        .agent_session
        .as_ref()
        .is_some_and(|handle| handle.session().agent.has_tool("ask"));
    let enabled_tools = acp_enabled_tools(&cli, &options.config, ask_available);
    let enabled_tools_refs: Vec<&str> = enabled_tools.iter().map(String::as_str).collect();
    let prompt = build_acp_system_prompt(
        &cli,
        &state.cwd,
        &options.global_dir(),
        &enabled_tools_refs,
        &options.config,
        Some(&skills_prompt),
    )?;
    let handle = state
        .agent_session
        .as_mut()
        .ok_or_else(|| Error::session("Cannot install skills while the session is busy"))?;
    handle
        .session_mut()
        .agent
        .set_system_prompt(Some(prompt.clone()));
    if let Some(manager) = handle.extension_manager() {
        manager.set_system_prompt(Some(prompt));
    }
    Ok(())
}

/// Discover workspace skills and boot QuickJS/native/WASM extensions using
/// the admitted settings roots, then sync extension-contributed resources.
async fn boot_acp_extensions(state: &mut AcpSessionState, options: &AcpOptions) -> Result<()> {
    let workspace_options = options.for_workspace(&state.cwd)?;
    let has_provenance = workspace_options.settings_source.is_some()
        || workspace_options.workspace_trust_guard.is_some();
    if !has_provenance
        && workspace_options.launch.extensions.is_empty()
        && workspace_options.launch.skills.is_empty()
    {
        return Ok(());
    }
    let workspace_trusted = workspace_options
        .workspace_trust_guard
        .as_ref()
        .is_some_and(crate::workspace_trust::WorkspaceTrustGuard::trusted);
    let launch_cwd = workspace_options
        .settings_source
        .as_ref()
        .map_or_else(|| state.cwd.clone(), |source| source.launch_cwd.clone());
    let launch_manager = crate::package_manager::PackageManager::new(launch_cwd);
    let extension_paths = workspace_options
        .launch
        .extensions
        .iter()
        .map(|raw| launch_manager.anchor_extension_source(raw))
        .collect::<Result<Vec<_>>>()?;
    let roots = acp_resource_roots(&workspace_options, &state.cwd);
    let package_manager = crate::package_manager::PackageManager::new(state.cwd.clone())
        .with_project_trust(workspace_trusted);
    let resource_cli = crate::resources::ResourceCliOptions {
        no_skills: workspace_options.launch.no_skills || !has_provenance,
        no_prompt_templates: true,
        no_extensions: workspace_options.launch.no_extensions || !has_provenance,
        no_themes: true,
        skill_paths: acp_explicit_skill_paths(&workspace_options),
        prompt_paths: Vec::new(),
        extension_paths,
        theme_paths: Vec::new(),
    };
    let mut resources = crate::resources::ResourceLoader::load_with_roots(
        &package_manager,
        &state.cwd,
        &workspace_options.config,
        &resource_cli,
        &roots,
    )
    .await?;
    if let Some(guard) = &workspace_options.workspace_trust_guard {
        guard.validate_workspace(&state.cwd)?;
    }
    install_acp_skills_prompt(state, &workspace_options, &resources)?;
    if resources.extensions().is_empty() {
        return Ok(());
    }

    let cli = workspace_options.launch.selection_cli()?;
    let ask_available = state
        .agent_session
        .as_ref()
        .is_some_and(|handle| handle.session().agent.has_tool("ask"));
    let enabled_tools = acp_enabled_tools(&cli, &workspace_options.config, ask_available);
    let enabled_tools_refs: Vec<&str> = enabled_tools.iter().map(String::as_str).collect();
    let resolved_ext_policy = workspace_options
        .config
        .resolve_extension_policy_with_metadata(
            workspace_options.launch.extension_policy.as_deref(),
        );
    let resolved_repair_policy = workspace_options
        .config
        .resolve_repair_policy_with_metadata(workspace_options.launch.repair_policy.as_deref());
    let effective_repair_policy = if resolved_repair_policy.source == "default" {
        crate::extensions::RepairPolicyMode::AutoStrict
    } else {
        resolved_repair_policy.effective_mode
    };

    {
        let handle = state
            .agent_session
            .as_mut()
            .ok_or_else(|| Error::session("Cannot boot extensions while the session is busy"))?;
        handle
            .session_mut()
            .enable_extensions_with_policy(
                &enabled_tools_refs,
                &state.cwd,
                Some(&workspace_options.config),
                resources.extensions(),
                Some(resolved_ext_policy.policy),
                Some(effective_repair_policy),
                None,
                crate::agent::ExtensionHostConfiguration {
                    ui_handler: None,
                    persist_permission_decisions: true,
                    cli_flags: workspace_options.launch.extension_flags.clone(),
                },
            )
            .await?;

        if let Some(ext_mgr) = handle.extension_manager().cloned() {
            let ext_models = ext_mgr.extension_model_entries();
            if !ext_models.is_empty() {
                if let Ok(Some(registry)) = handle.session().model_registry_snapshot() {
                    let mut updated_registry = (*registry).clone();
                    updated_registry.merge_missing_entries(ext_models.clone());
                    handle.session_mut().set_model_registry(updated_registry);
                }
                for entry in ext_models {
                    if !state.available_models.iter().any(|existing| {
                        existing
                            .model
                            .provider
                            .eq_ignore_ascii_case(&entry.model.provider)
                            && existing.model.id.eq_ignore_ascii_case(&entry.model.id)
                    }) {
                        state.available_models.push(entry);
                    }
                }
            }
            let discovered = ext_mgr.discover_resources(&state.cwd, "startup").await;
            resources.extend_with_paths(&state.cwd, &discovered)?;
        }
    }
    install_acp_skills_prompt(state, &workspace_options, &resources)?;
    mcp::sync_extensions(state, workspace_options.launch.no_mcp).await;
    Ok(())
}

// ============================================================================
// Runtime reconfiguration (session/set_model, session/set_config_option)
// ============================================================================
//
// Runtime-vs-restart configuration contract for ACP sessions
// ----------------------------------------------------------
// A live ACP session is backed by an `AgentSession` whose provider/model and
// per-request stream options (thinking level, etc.) can be mutated in place.
// The following options are settable at runtime on an existing session:
//
//   * model              — switch the active provider/model pair. The target
//                          must be a registered model with usable credentials.
//                          Param shapes: `{ "provider": "...", "model": "..." }`,
//                          or just a model id via `model`/`modelId`/`value`
//                          (provider resolved from the registry).
//   * thinking level     — controls reasoning effort. Accepted option names:
//                          `thought_level`, `thinking_level`, `thinking`,
//                          `reasoning`, `effort`, `reasoning_effort`. Values:
//                          off|none|minimal|low|medium|high|xhigh|max (the level is
//                          clamped to what the active model supports — e.g. a
//                          non-reasoning model is forced to `off`).
//
// Everything else (tool set, cwd, system prompt, compaction limits, image
// handling) is fixed at `session/new` time and requires a new session to
// change — `session/set_config_option` returns a structured `INVALID_PARAMS`
// error naming the option and the settable set rather than silently succeeding.

/// Thinking levels offered by the `thought_level` config option, in order.
const THOUGHT_LEVELS: [&str; 7] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

/// Adapt the admitted registry entries once for both ACP model selectors.
/// Keep the current runtime identity visible after an explicit switch or a
/// restored session, even if it is outside the launch catalog or scope.
fn session_model_state(
    current_model: (&str, &str),
    available_models: &[ModelEntry],
) -> AcpModelState {
    let (provider, model_id) = current_model;
    let current_model_id = format!("{provider}/{model_id}");
    let mut models: Vec<AcpModel> = available_models
        .iter()
        .map(|entry| AcpModel {
            model_id: format!("{}/{}", entry.model.provider, entry.model.id),
            name: entry.model.name.clone(),
            description: entry.model.provider.clone(),
        })
        .collect();
    if !models
        .iter()
        .any(|model| model.model_id == current_model_id)
    {
        models.insert(
            0,
            AcpModel {
                model_id: current_model_id.clone(),
                name: model_id.to_string(),
                description: provider.to_string(),
            },
        );
    }
    AcpModelState {
        current_model_id,
        available_models: models,
    }
}

/// The session's ACP `configOptions` (GH #245): a `model` select (values are
/// `provider/id`) and, unless reasoning is fixed, a `thought_level` select.
/// `current_model` is `(provider, id)`; `thinking` the current level name.
fn session_config_options(
    current_model: (&str, &str),
    thinking: &str,
    available_models: &[ModelEntry],
) -> Value {
    let models = session_model_state(current_model, available_models);
    let fixed_reasoning =
        crate::models::find_model_entry(available_models, current_model.0, current_model.1)
            .is_some_and(ModelEntry::has_fixed_reasoning);
    config_options_with_models(&models, thinking, fixed_reasoning)
}

fn config_options_with_models(
    models: &AcpModelState,
    thinking: &str,
    fixed_reasoning: bool,
) -> Value {
    let model_options: Vec<Value> = models
        .available_models
        .iter()
        .map(|model| {
            json!({
                "value": model.model_id,
                "name": model.name,
                "description": model.description,
            })
        })
        .collect();
    let mut options = vec![json!({
        "id": "model",
        "name": "Model",
        "category": "model",
        "type": "select",
        "currentValue": models.current_model_id,
        "options": model_options,
    })];
    if !fixed_reasoning {
        let thought_options: Vec<Value> = THOUGHT_LEVELS
            .iter()
            .map(|level| json!({ "value": level, "name": level }))
            .collect();
        options.push(json!({
            "id": "thought_level",
            "name": "Thinking",
            "category": "thought_level",
            "type": "select",
            "currentValue": thinking,
            "options": thought_options,
        }));
    }
    Value::Array(options)
}

/// New, loaded and resumed sessions expose identical discovery contracts.
/// Mode options and the ACP v1 mode surface share the native planning state.
fn session_setup_response(session_id: &str, state: &AcpSessionState) -> Result<Option<Value>> {
    let Some(handle) = state.agent_session.as_ref() else {
        return Ok(None);
    };
    let (provider, model) = handle.model();
    let available = live_acp_models(handle, &state.available_models, &state.config, &state.cwd)?;
    let models = session_model_state((&provider, &model), &available);
    let current_entry = handle.session().current_model_entry();
    let fixed_reasoning = current_entry
        .as_ref()
        .or_else(|| crate::models::find_model_entry(&available, &provider, &model))
        .is_some_and(ModelEntry::has_fixed_reasoning);
    let mut config_options = config_options_with_models(
        &models,
        &handle.thinking_level().unwrap_or_default().to_string(),
        fixed_reasoning,
    );
    planning::append_option(
        &mut config_options,
        &handle.session().agent.plan_state(),
        planning::enabled(handle),
    );
    let mut response = json!({
        "sessionId": session_id,
        "models": models,
        "configOptions": config_options,
    });
    if let Some(modes) = planning::modes(handle) {
        response["modes"] = modes;
    }
    Ok(Some(response))
}

/// [`session_config_options`] for a live session, or `None` while a prompt
/// holds the agent session.
fn config_options_for(state: &AcpSessionState) -> Result<Option<Value>> {
    let Some(agent_session) = state.agent_session.as_ref() else {
        return Ok(None);
    };
    config_options_for_handle(
        agent_session,
        &state.available_models,
        &state.config,
        &state.cwd,
    )
    .map(Some)
}

fn live_acp_models(
    handle: &AgentSessionHandle,
    admitted: &[ModelEntry],
    config: &Config,
    cwd: &std::path::Path,
) -> Result<Vec<ModelEntry>> {
    if handle.extension_manager().is_none() {
        return Ok(admitted.to_vec());
    }
    let Some(registry) = handle.session().model_registry_snapshot()? else {
        return Ok(admitted.to_vec());
    };
    Ok(project_acp_model_choices(&registry, admitted, config, cwd))
}

fn project_acp_model_choices(
    registry: &ModelRegistry,
    admitted: &[ModelEntry],
    config: &Config,
    cwd: &std::path::Path,
) -> Vec<ModelEntry> {
    crate::app::model_choices_for_workspace(
        registry
            .refresh_model_choices(admitted, true)
            .into_iter()
            .cloned()
            .collect(),
        config,
        cwd,
    )
}

fn config_options_for_handle(
    handle: &AgentSessionHandle,
    available_models: &[ModelEntry],
    config: &Config,
    cwd: &std::path::Path,
) -> Result<Value> {
    let (provider, model) = handle.model();
    let available = live_acp_models(handle, available_models, config, cwd)?;
    let models = session_model_state((&provider, &model), &available);
    let current_entry = handle.session().current_model_entry();
    let fixed_reasoning = current_entry
        .as_ref()
        .or_else(|| crate::models::find_model_entry(&available, &provider, &model))
        .is_some_and(ModelEntry::has_fixed_reasoning);
    let mut options = config_options_with_models(
        &models,
        &handle.thinking_level().unwrap_or_default().to_string(),
        fixed_reasoning,
    );
    planning::append_option(
        &mut options,
        &handle.session().agent.plan_state(),
        planning::enabled(handle),
    );
    Ok(options)
}

fn config_options_update(session_id: &str, configuration: &Value) -> String {
    json_rpc_notification(
        "session/update",
        json!({
            "sessionId": session_id,
            "update": {
                "sessionUpdate": "config_option_update",
                "configOptions": configuration,
            },
        }),
    )
}

/// Both client selection methods can change the model and clamp its thinking
/// level. Publish the complete committed state before acknowledging either
/// method so clients using the other selection surface stay synchronized.
async fn publish_config_options(
    state: &Arc<Mutex<AcpSessionState>>,
    session_id: &str,
    cx: &AgentCx,
    out: &AcpOutput,
) -> std::result::Result<Value, String> {
    let configuration = {
        let guard = state
            .lock(cx)
            .await
            .map_err(|_| "session state lock unavailable".to_string())?;
        config_options_for(&guard)
            .map_err(|error| error.to_string())?
            .ok_or_else(|| "Session configuration is unavailable during a prompt".to_string())?
    };
    out.send(config_options_update(session_id, &configuration))
        .map_err(|_| "ACP output is unavailable".to_string())?;
    Ok(configuration)
}

/// ACP does not expose Pi's retry/failover event types. Keep the editor informed
/// with bounded status text and the standard complete config-option update.
/// Provider error bodies stay out of these notices, just as on final errors.
struct AcpRecoveryUpdates {
    out: AcpOutput,
    session_id: String,
    session: Arc<Mutex<Session>>,
    available_models: Vec<ModelEntry>,
    model_catalog: crate::agent::ExtensionModelCatalog,
    live_extensions: bool,
    plan_state: crate::plan::PlanState,
    plan_tools_enabled: bool,
    config: Arc<Config>,
    cwd: PathBuf,
    last_configuration: StdMutex<Value>,
    last_mode: StdMutex<&'static str>,
}

impl AcpRecoveryUpdates {
    fn new(
        handle: &AgentSessionHandle,
        available_models: Vec<ModelEntry>,
        config: Arc<Config>,
        cwd: PathBuf,
        out: &AcpOutput,
        session_id: &str,
    ) -> Arc<Self> {
        let configuration = config_options_for_handle(handle, &available_models, &config, &cwd)
            .unwrap_or_else(|error| {
                tracing::warn!(%error, "ACP model catalog unavailable before prompt");
                Value::Null
            });
        Arc::new(Self {
            out: out.clone(),
            session_id: session_id.to_string(),
            session: handle.session_store(),
            available_models,
            model_catalog: handle.session().extension_model_catalog(),
            live_extensions: handle.extension_manager().is_some(),
            plan_state: handle.session().agent.plan_state(),
            plan_tools_enabled: planning::enabled(handle),
            config,
            cwd,
            last_configuration: StdMutex::new(configuration),
            last_mode: StdMutex::new(planning::current_mode(&handle.session().agent.plan_state())),
        })
    }

    fn observe(&self, event: &AgentEvent) {
        match event {
            AgentEvent::CostWarning { message, .. } => self.notice(message),
            AgentEvent::AutoRetryStart {
                attempt,
                max_attempts,
                delay_ms,
                ..
            } => self.notice(&format!(
                "Retrying provider request (attempt {attempt}/{max_attempts}, in {delay_ms} ms)."
            )),
            AgentEvent::FailoverStart {
                from_provider,
                from_model,
                to_provider,
                to_model,
                ..
            } => {
                self.notice(&format!(
                    "Provider fallback: {from_provider}/{from_model} → {to_provider}/{to_model}."
                ));
                self.committed_model(to_provider, to_model);
            }
            AgentEvent::FailoverEnd {
                success: true,
                provider,
                model,
                restored_primary: true,
            } => {
                self.notice(&format!("Restored primary provider: {provider}/{model}."));
                self.committed_model(provider, model);
            }
            AgentEvent::PrewalkSwitched {
                provider,
                model,
                thinking,
            } => {
                self.notice(&format!(
                    "Prewalk switched → {provider}/{model}:{thinking}."
                ));
                self.committed_model(provider, model);
            }
            _ => {}
        }
    }

    fn notice(&self, text: &str) {
        let _ = self.out.send(json_rpc_notification(
            "session/update",
            json!({
                "sessionId": self.session_id,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": { "type": "text", "text": format!("\n\n{text}\n\n") },
                },
            }),
        ));
    }

    fn committed_model(&self, provider: &str, model: &str) {
        let available = if self.live_extensions {
            match self.model_catalog.registry_snapshot() {
                Ok(Some(registry)) => project_acp_model_choices(
                    &registry,
                    &self.available_models,
                    &self.config,
                    &self.cwd,
                ),
                Ok(None) => self.available_models.clone(),
                Err(error) => {
                    self.notice(&format!("Model catalog unavailable: {error}"));
                    return;
                }
            }
        } else {
            self.available_models.clone()
        };
        let configuration = {
            // Recovery publishes the event after its durable transition has
            // released Session. If another reader currently owns the store,
            // finish() reconciles the actual runtime selection before reply.
            let Ok(session) = self.session.try_lock() else {
                return;
            };
            let Some((active_provider, active_model)) = session.effective_model_for_current_path()
            else {
                return;
            };
            if !provider_ids_match(provider, &active_provider)
                || !model.eq_ignore_ascii_case(&active_model)
            {
                return;
            }
            let thinking = session
                .effective_thinking_level_for_current_path()
                .unwrap_or_else(|| "off".to_string());
            let mut options = session_config_options((provider, model), &thinking, &available);
            planning::append_option(&mut options, &self.plan_state, self.plan_tools_enabled);
            options
        };
        self.configuration(&configuration);
    }

    fn configuration(&self, configuration: &Value) {
        {
            let mut previous = self
                .last_configuration
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if *previous == *configuration {
                return;
            }
            previous.clone_from(configuration);
        }
        let _ = self
            .out
            .send(config_options_update(&self.session_id, configuration));
    }

    fn finish(&self, handle: &AgentSessionHandle) {
        if self.plan_tools_enabled {
            let state = handle.session().agent.plan_state();
            let mode = planning::current_mode(&state);
            let changed = {
                let mut previous = self
                    .last_mode
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let changed = *previous != mode;
                *previous = mode;
                changed
            };
            if changed {
                let _ = self
                    .out
                    .send(planning::mode_update(&self.session_id, state.mode()));
            }
        }
        match config_options_for_handle(handle, &self.available_models, &self.config, &self.cwd) {
            Ok(configuration) => self.configuration(&configuration),
            Err(error) => self.notice(&format!("Model catalog unavailable: {error}")),
        }
    }
}

/// The option id of a `session/set_config_option` request: ACP's `configId`,
/// or the older `name`/`key` this server accepted first.
fn config_option_id(params: &Value) -> Option<&str> {
    ["configId", "name", "key"]
        .iter()
        .find_map(|key| params.get(*key).and_then(Value::as_str))
}

/// A configuration option recognized by `session/set_config_option`.
#[derive(Debug)]
enum RuntimeConfigOption {
    /// Reasoning/thinking effort, applied to the live session's stream options.
    ThinkingLevel(crate::model::ThinkingLevel),
}

/// The set of `session/set_config_option` names this server understands, for
/// inclusion in actionable error messages.
const SETTABLE_CONFIG_OPTIONS: &str =
    "model, thought_level (aliases: thinking_level, thinking, reasoning, effort, reasoning_effort)";

/// Resolve the target `(provider, model)` for a `session/set_model` request.
///
/// Accepts either an explicit `{provider, model}` pair or a bare model
/// identifier supplied via `model`, `modelId`, or `value` (the ACP client in
/// issue #105 sends `config=model value=gpt-5.5`). When only a model id is
/// given, the provider is resolved from the registry. Returns a human-readable
/// error string on missing/unknown input.
fn resolve_set_model_target(
    params: &Value,
    registry: &ModelRegistry,
) -> std::result::Result<(String, String), String> {
    let provider = params
        .get("provider")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let model = params
        .get("model")
        .and_then(Value::as_str)
        .or_else(|| params.get("modelId").and_then(Value::as_str))
        .or_else(|| params.get("value").and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let Some(model) = model else {
        return Err(
            "Missing required parameter: model (or modelId/value) for session/set_model"
                .to_string(),
        );
    };

    if let Some(provider) = provider {
        // Validate the explicit pair against the registry up front so the error
        // names what was requested rather than a generic switch failure.
        if registry.find(provider, model).is_none() {
            return Err(format!(
                "Unknown model: provider={provider} model={model} (not in the model registry)"
            ));
        }
        return Ok((provider.to_string(), model.to_string()));
    }

    if let Some((provider, model_id)) = model.split_once('/') {
        if let Some(entry) = registry.find(provider, model_id) {
            return Ok((entry.model.provider, entry.model.id));
        }
        if registry.extension_provider_was_registered(provider) {
            return Err(format!(
                "Unknown extension model: {model} (not in the live model registry)"
            ));
        }
    }

    // No provider given — resolve it from the registry by model id.
    match registry.find_by_id(model) {
        Some(entry) => Ok((entry.model.provider, entry.model.id)),
        None => Err(format!(
            "Unknown model: {model} (no provider supplied and no match in the model registry)"
        )),
    }
}

/// Parse a `session/set_config_option` request into a recognized option.
///
/// Returns `Ok(Some(_))` for a settable option, or an error string for an
/// unknown option name or an invalid value. (`Ok(None)` is unused today but
/// keeps room for options that are accepted-but-ignored.)
fn parse_config_option(
    name: &str,
    value: &Value,
) -> std::result::Result<RuntimeConfigOption, String> {
    let key = name.trim().to_ascii_lowercase();
    match key.as_str() {
        "thought_level" | "thinking_level" | "thinking" | "reasoning" | "effort"
        | "reasoning_effort" => {
            // Accept a JSON string ("off") or a bare number (0..=4).
            let raw = value.as_str().map(str::to_string).or_else(|| {
                value
                    .as_i64()
                    .map(|n| n.to_string())
                    .or_else(|| value.as_u64().map(|n| n.to_string()))
            });
            let Some(raw) = raw else {
                return Err(format!(
                    "Invalid value for config option '{name}': expected a string or integer thinking level (off|minimal|low|medium|high|xhigh|max)"
                ));
            };
            raw.parse::<crate::model::ThinkingLevel>().map_or_else(
                |_| {
                    Err(format!(
                        "Invalid value for config option '{name}': '{raw}' (expected off|minimal|low|medium|high|xhigh|max)"
                    ))
                },
                |level| Ok(RuntimeConfigOption::ThinkingLevel(level)),
            )
        }
        _ => Err(format!(
            "Unknown or non-runtime config option: '{name}'. Settable at runtime: {SETTABLE_CONFIG_OPTIONS}. Other options are fixed at session/new and require a new session."
        )),
    }
}

/// Resolve and apply either editor model selector through the live session's
/// registry. It includes ad-hoc startup entries that the process catalog lacks.
async fn apply_set_model_request(
    session_state: &Arc<Mutex<AcpSessionState>>,
    params: &Value,
    cx: &AgentCx,
) -> std::result::Result<(String, String), String> {
    let Ok(mut guard) = OwnedMutexGuard::lock(Arc::clone(session_state), cx).await else {
        return Err("session state lock unavailable".to_string());
    };
    let Some(agent_session) = guard.agent_session.as_mut() else {
        return Err("Cannot change model while a prompt is in progress".to_string());
    };
    let registry = agent_session
        .session()
        .model_registry_snapshot()
        .map_err(|error| error.to_string())?
        .ok_or_else(|| "session model registry unavailable".to_string())?;
    let (provider, model) = resolve_set_model_target(params, &registry)?;
    agent_session
        .set_model(&provider, &model)
        .await
        .map_err(|error| error.to_string())?;
    let selected = agent_session.model();
    guard.plan_models.forget();
    Ok(selected)
}

/// Apply a resolved `session/set_model` to a live session.
///
/// Returns the active `(provider, model)` on success. The agent session may be
/// `None` if a prompt is currently in flight (it is taken out of the state
/// during a turn); callers should surface that as a retryable error.
#[cfg(test)]
async fn apply_set_model(
    session_state: &Arc<Mutex<AcpSessionState>>,
    provider: &str,
    model: &str,
    cx: &AgentCx,
) -> std::result::Result<(String, String), String> {
    apply_set_model_request(
        session_state,
        &json!({ "provider": provider, "model": model }),
        cx,
    )
    .await
}

/// Apply a parsed `session/set_config_option` to a live session.
async fn apply_set_config_option(
    session_state: &Arc<Mutex<AcpSessionState>>,
    option: RuntimeConfigOption,
    cx: &AgentCx,
) -> std::result::Result<(), String> {
    // OwnedMutexGuard: held across the set_* awaits below (future_not_send).
    let Ok(mut guard) = OwnedMutexGuard::lock(Arc::clone(session_state), cx).await else {
        return Err("session state lock unavailable".to_string());
    };
    let Some(agent_session) = guard.agent_session.as_mut() else {
        return Err("Cannot change configuration while a prompt is in progress".to_string());
    };
    match option {
        RuntimeConfigOption::ThinkingLevel(level) => agent_session
            .set_thinking_level(level)
            .await
            .map_err(|e| e.to_string())?,
    }
    guard.plan_models.forget();
    Ok(())
}

/// Keep native reference/media content separate from the user's control prose.
/// Resource wrappers are useful to the model, but their text and URI labels
/// must never activate magic keywords, including on resource-only prompts.
struct AcpPrompt {
    content: Vec<ContentBlock>,
    authored_text: String,
}

impl AcpPrompt {
    fn from_wire(blocks: &[Value], config: &Config) -> std::result::Result<Self, String> {
        let content = content::extract_prompt_content(blocks, config)?;
        let authored_text = blocks
            .iter()
            .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|block| block.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        Ok(Self {
            content,
            authored_text,
        })
    }

    #[cfg(test)]
    fn text(text: impl Into<String>) -> Self {
        let authored_text = text.into();
        Self {
            content: vec![ContentBlock::Text(crate::model::TextContent::new(
                authored_text.clone(),
            ))],
            authored_text,
        }
    }
}

/// Execute a prompt for a session and stream `session/update` notifications.
///
/// Returns the ACP `stopReason` string so the dispatcher can attach it to the
/// `session/prompt` response (which only completes when the turn does).
async fn run_prompt(
    session_state: Arc<Mutex<AcpSessionState>>,
    prompt: AcpPrompt,
    command: Option<commands::PromptCommand>,
    abort_signal: AbortSignal,
    out_tx: AcpOutput,
    session_id: String,
    cx: AgentCx,
) -> &'static str {
    if abort_signal.is_aborted() || cx.is_cancel_requested() {
        return ACP_STOP_REASON_CANCELLED;
    }
    // Take the agent_session out of the lock, run the prompt, then put it back.
    // Holding the session mutex across the whole turn would block session/cancel
    // and session/list. The concurrent-prompt guard upstream guarantees only one
    // task is in here per session at a time, so the Option swap is safe.
    let taken = match session_state.lock(&cx).await {
        Ok(mut guard) => guard
            .agent_session
            .take()
            .map(|agent| {
                (
                    agent,
                    guard.mcp.clone(),
                    guard.available_models.clone(),
                    Arc::clone(&guard.config),
                    guard.cwd.clone(),
                    guard.plan_auto_approve,
                    std::mem::take(&mut guard.plan_models),
                )
            })
            .ok_or_else(|| Error::session("Agent session is unavailable while a prompt is active")),
        Err(error) => Err(Error::from(error)),
    };
    let (
        mut agent_session,
        mcp_state,
        available_models,
        config,
        cwd,
        plan_auto_approve,
        mut plan_models,
    ) = match taken {
        Ok(taken) => taken,
        Err(error) => return report_prompt_error(&out_tx, &session_id, &error).await,
    };
    // The reservation exists before spawn. These readers therefore also claim
    // steering received while this task was still waiting to be polled. They
    // are scoped to this exact prompt, never another prompt on the session.
    let input_lifetime = Arc::new(());
    if let Some(input) = out_tx.prompt_input(&session_id) {
        agent_session
            .session_mut()
            .agent
            .register_scoped_message_fetchers(
                &input_lifetime,
                Some(input.fetcher(&out_tx, steering::Queue::Steering)),
                Some(input.fetcher(&out_tx, steering::Queue::FollowUp)),
            );
    }
    let recovery_updates = AcpRecoveryUpdates::new(
        &agent_session,
        available_models,
        config,
        cwd,
        &out_tx,
        &session_id,
    );
    let recovery_callback = Arc::clone(&recovery_updates);
    let event_handler = build_acp_event_handler(out_tx.clone(), session_id.clone());
    let on_event: Arc<dyn Fn(AgentEvent) + Send + Sync> = Arc::new(move |event| {
        recovery_callback.observe(&event);
        event_handler(event);
    });
    let commands_before = commands::available(Some(&agent_session), mcp_state.is_some());
    let (context_command, mcp_command, extension_command) = match command {
        Some(commands::PromptCommand::Context(command)) => (Some(command), None, None),
        Some(commands::PromptCommand::Mcp(command)) => (None, Some(command), None),
        Some(commands::PromptCommand::Extension { name, args }) => (None, None, Some((name, args))),
        None => (None, None, None),
    };

    // Context maintenance needs no tools or MCP refresh. In particular /shake
    // stays provider-free even when an optional MCP server is unavailable.
    let prepared = if context_command.is_some() {
        None
    } else {
        let selection = mcp::cancellable(
            &abort_signal,
            &cx,
            plan_models.synchronize(
                &mut agent_session,
                &recovery_updates.config,
                &recovery_updates.cwd,
                &cx,
                false,
            ),
        )
        .await
        .unwrap_or(Err(Error::Aborted));
        recovery_updates.finish(&agent_session);
        match selection {
            Ok(()) => {
                mcp::before_prompt(
                    mcp_state.as_ref(),
                    agent_session.session_mut(),
                    mcp_command,
                    &abort_signal,
                    &cx,
                    &out_tx,
                    &session_id,
                )
                .await
            }
            Err(error) => Some(report_prompt_error(&out_tx, &session_id, &error).await),
        }
    };
    let stop_reason = if let Some(reason) = prepared {
        reason
    } else if let Some(command) = context_command {
        let command_events = Arc::clone(&on_event);
        commands::execute_context(
            &mut agent_session,
            command,
            abort_signal,
            &out_tx,
            &session_id,
            move |event| command_events(event),
        )
        .await
    } else if let Some((name, args)) = extension_command {
        let command_events = Arc::clone(&on_event);
        let guidance = planning::PromptGuidance::install(&mut agent_session);
        let outcome = commands::execute(
            &mut agent_session,
            &name,
            &args,
            abort_signal.clone(),
            &out_tx,
            &session_id,
            move |event| command_events(event),
        )
        .await;
        if let Some(guidance) = guidance {
            guidance.remove(&mut agent_session);
        }
        if outcome.succeeded && outcome.stop_reason == ACP_STOP_REASON_END_TURN {
            match planning::finish_command(
                &mut agent_session,
                abort_signal,
                &cx,
                &out_tx,
                &session_id,
                &recovery_updates,
                plan_auto_approve,
                &mut plan_models,
                on_event,
            )
            .await
            {
                Some(result) => finish_prompt_result(&out_tx, &session_id, result).await,
                None => outcome.stop_reason,
            }
        } else {
            outcome.stop_reason
        }
    } else {
        let AcpPrompt {
            content,
            authored_text,
        } = prompt;
        let initial_events = Arc::clone(&on_event);
        let guidance = planning::PromptGuidance::install(&mut agent_session);
        let initial = agent_session
            .run_recoverable_turn_with_handoff(
                Some(crate::model::UserContent::Blocks(content)),
                abort_signal.clone(),
                move |event| initial_events(event),
                move |agent| {
                    // Install provenance only when native input is admitted.
                    // Startup rejection/cancellation cannot leave an override
                    // for the next prompt; retries reuse the admitted turn.
                    agent.set_magic_keyword_scan_override(Some(authored_text));
                },
            )
            .await;
        if let Some(guidance) = guidance {
            guidance.remove(&mut agent_session);
        }
        let result = planning::finish_turn(
            &mut agent_session,
            initial,
            abort_signal,
            &cx,
            &out_tx,
            &session_id,
            &recovery_updates,
            plan_auto_approve,
            &mut plan_models,
            on_event,
        )
        .await;
        finish_prompt_result(&out_tx, &session_id, result).await
    };

    // Seal native delivery before owner cleanup can yield again. The prompt
    // guard resolves unclaimed input only after the stopReason and reservation
    // retirement, when the client can safely submit it as a new prompt.
    out_tx.finish_steering(&session_id);
    drop(input_lifetime);

    // Even a failed/aborted fallback can have committed a different model.
    // Publish the final selections before returning the prompt response.
    recovery_updates.finish(&agent_session);
    let commands_after = commands::available(Some(&agent_session), mcp_state.is_some());
    if commands_after != commands_before {
        let _ = history::send_line(
            &out_tx,
            commands::notification(&session_id, &commands_after),
        )
        .await;
    }
    // Cancellation ends provider work, not the obligation to return its owner
    // to the editor session. Cleanup must not use a cancelled request context.
    let cleanup_cx = AgentCx::for_request();
    match session_state.lock(&cleanup_cx).await {
        Ok(mut guard) => {
            guard.agent_session = Some(agent_session);
            guard.plan_models = plan_models;
        }
        Err(_) => out_tx
            .shared
            .fail("ACP could not restore its session owner after the prompt"),
    }

    stop_reason
}

/// Render a completed native turn only after its durable SDK outcome.
async fn finish_prompt_result(
    out: &AcpOutput,
    session_id: &str,
    result: Result<crate::model::AssistantMessage>,
) -> &'static str {
    match result {
        Ok(message) if message.stop_reason == crate::model::StopReason::Error => {
            let error = Error::provider(
                message.provider,
                message
                    .error_message
                    .unwrap_or_else(|| "Request failed".to_string()),
            );
            report_prompt_error(out, session_id, &error).await
        }
        Ok(message) => {
            if let Some(marker) = crate::agent::time_cap_marker(&message) {
                let _ = history::send_line(
                    out,
                    json_rpc_notification(
                        "session/update",
                        json!({
                            "sessionId": session_id,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": { "type": "text", "text": marker },
                            },
                        }),
                    ),
                )
                .await;
            }
            map_stop_reason(message.stop_reason)
        }
        Err(error) => report_prompt_error(out, session_id, &error).await,
    }
}

/// ACP has no error stop reason. Emit one notice after the complete session
/// outcome, including its save: `build_acp_event_handler` projects terminal
/// content without rendering private error fields or completion metadata, so
/// terminal events cannot duplicate this notice. MCP operator responses use
/// their own completed path.
async fn report_prompt_error(out_tx: &AcpOutput, session_id: &str, error: &Error) -> &'static str {
    if matches!(error, Error::Aborted) {
        return ACP_STOP_REASON_CANCELLED;
    }
    let summary = if error.is_session_persistence() {
        "Session persistence failed. Further prompts are blocked for this session. \
         Check storage space and permissions, then start a new session or resume the saved session."
            .to_string()
    } else if let Error::Provider { provider, message } = error {
        let summary = crate::error::ProviderErrorSummary::from_error_text(Some(provider), message);
        format!("{}\n{}", summary.headline(), summary.retry_note(None))
    } else if matches!(error, Error::CostCap { .. }) {
        error.to_string()
    } else {
        // Hint context and raw provider payloads can contain credentials,
        // private prompts or paths. Only the public category summary is sent.
        error.hints().summary
    };
    let _ = history::send_line(
        out_tx,
        json_rpc_notification(
            "session/update",
            json!({
                "sessionId": session_id,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": { "type": "text", "text": format!("\n\nError: {summary}\n") },
                },
            }),
        ),
    )
    .await;
    ACP_STOP_REASON_ERROR
}

// ACP stopReason values per the protocol spec.
const ACP_STOP_REASON_END_TURN: &str = "end_turn";
const ACP_STOP_REASON_MAX_TOKENS: &str = "max_tokens";
const ACP_STOP_REASON_CANCELLED: &str = "cancelled";
// A provider refusal lets the editor show its refusal state (OMP does the same).
const ACP_STOP_REASON_REFUSAL: &str = "refusal";
// Spec lists: end_turn | max_tokens | max_turn_requests | refusal | cancelled.
// Provider/local errors use end_turn to keep the response well-formed;
// report_prompt_error publishes their safe summary before the response.
const ACP_STOP_REASON_ERROR: &str = "end_turn";

const fn map_stop_reason(reason: crate::model::StopReason) -> &'static str {
    use crate::model::StopReason;
    match reason {
        StopReason::Stop | StopReason::ToolUse | StopReason::PauseTurn => ACP_STOP_REASON_END_TURN,
        StopReason::Refusal => ACP_STOP_REASON_REFUSAL,
        StopReason::Length => ACP_STOP_REASON_MAX_TOKENS,
        StopReason::Aborted => ACP_STOP_REASON_CANCELLED,
        StopReason::Error => ACP_STOP_REASON_ERROR,
    }
}

/// Extract baseline text/link content. Rich prompt blocks are handled by the
/// content module and must never be flattened through this text-only helper.
fn extract_prompt_text(blocks: &[Value]) -> std::result::Result<String, String> {
    let mut out = String::new();
    for block in blocks {
        let block_type = block.get("type").and_then(Value::as_str).unwrap_or("");
        match block_type {
            "text" => {
                let Some(text) = block.get("text").and_then(Value::as_str) else {
                    return Err(
                        "Prompt block of type \"text\" missing required field \"text\"".to_string(),
                    );
                };
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(text);
            }
            "resource_link" => {
                // Surface the URI inline without implicitly opening it.
                let Some(uri) = block.get("uri").and_then(Value::as_str) else {
                    return Err(
                        "Prompt block of type \"resource_link\" missing required field \"uri\""
                            .to_string(),
                    );
                };
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(uri);
            }
            "" => {
                return Err(
                    "Prompt block missing required discriminator field \"type\"".to_string()
                );
            }
            other => {
                return Err(format!(
                    "Prompt block type \"{other}\" is not supported by the text-only content decoder"
                ));
            }
        }
    }
    Ok(out)
}

/// Build an event handler that translates `AgentEvent`s into ACP `session/update`
/// notifications. The wire shape is:
///
/// ```text
/// { "jsonrpc": "2.0", "method": "session/update",
///   "params": { "sessionId": ..., "update": { "sessionUpdate": <kind>, ... } } }
/// ```
fn build_acp_event_handler(
    out_tx: AcpOutput,
    session_id: String,
) -> impl Fn(AgentEvent) + Send + Sync + 'static {
    let assistant_content = StdMutex::new(content::AssistantUpdates::default());
    move |event: AgentEvent| {
        let assistant_updates = assistant_content
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .project(&event);
        let accepted_update = match &event {
            AgentEvent::ToolExecutionEnd {
                tool_name,
                result,
                is_error,
                ..
            } => {
                let is_error = *is_error || result.is_error;
                content::interim_response_update(tool_name, is_error, result.details.as_ref())
                    .or_else(|| {
                        content::todo_plan_update(tool_name, is_error, result.details.as_ref())
                    })
            }
            _ => None,
        };
        let update = match &event {
            // Assistant content is projected from authoritative snapshots above.
            // Tool announcements still belong to execution, not model metadata.
            AgentEvent::ToolExecutionStart {
                tool_call_id,
                tool_name,
                args,
            } => Some(json!({
                "sessionUpdate": "tool_call",
                "toolCallId": tool_call_id,
                "title": tool_name,
                "kind": classify_tool_kind(tool_name),
                "status": "pending",
                "rawInput": args,
            })),

            AgentEvent::ToolExecutionUpdate {
                tool_call_id,
                tool_name: _,
                args: _,
                partial_result,
            } => {
                let tool_content = client_terminals::tool_content(
                    &partial_result.content,
                    partial_result.details.as_ref(),
                );
                let mut update = json!({
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": tool_call_id,
                    "status": "in_progress",
                });
                if !tool_content.is_empty() {
                    update["content"] = json!(tool_content);
                }
                Some(update)
            }

            AgentEvent::ToolExecutionEnd {
                tool_call_id,
                tool_name: _,
                result,
                is_error,
            } => {
                let tool_content =
                    client_terminals::tool_content(&result.content, result.details.as_ref());

                Some(json!({
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": tool_call_id,
                    "status": if *is_error { "failed" } else { "completed" },
                    "content": tool_content,
                }))
            }

            // Turn-/agent-level events have no direct ACP equivalent. They were
            // useful for pi's own debug stream but ACP clients render the chunks
            // and tool_call updates above without needing them.
            _ => None,
        };

        // Preserve the tool's completion before publishing its accepted reply
        // or task plan.
        // A ToolExecutionUpdate may contain the same metadata, but cannot yet
        // commit assistant prose or task state, or end the ongoing agent turn.
        for update in assistant_updates
            .into_iter()
            .chain(update)
            .chain(accepted_update)
        {
            let _ = out_tx.send(json_rpc_notification(
                "session/update",
                json!({
                    "sessionId": session_id,
                    "update": update,
                }),
            ));
        }
    }
}

/// Map a pi tool name to one of ACP's `kind` values. The enum is small and
/// drives client-side icons; "other" is the documented fallback.
fn classify_tool_kind(tool_name: &str) -> &'static str {
    let lower = tool_name.to_ascii_lowercase();
    if matches!(lower.as_str(), "read" | "read_text_file" | "view" | "cat") {
        "read"
    } else if matches!(
        lower.as_str(),
        "edit" | "write" | "write_text_file" | "patch" | "apply_patch" | "create"
    ) {
        "edit"
    } else if matches!(lower.as_str(), "delete" | "rm" | "remove") {
        "delete"
    } else if matches!(lower.as_str(), "move" | "mv" | "rename") {
        "move"
    } else if matches!(
        lower.as_str(),
        "search" | "grep" | "ripgrep" | "rg" | "find" | "glob"
    ) {
        "search"
    } else if matches!(
        lower.as_str(),
        "execute" | "bash" | "shell" | "run" | "exec"
    ) {
        "execute"
    } else if matches!(lower.as_str(), "fetch" | "http" | "curl" | "web_fetch") {
        "fetch"
    } else if matches!(lower.as_str(), "think" | "thinking") {
        "think"
    } else {
        "other"
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compaction::ResolvedCompactionSettings;
    use crate::model::{AssistantMessage, StopReason, StreamEvent, TextContent};
    use crate::provider::{InputType, Model, ModelCost};
    use asupersync::runtime::RuntimeBuilder;
    use std::collections::HashMap;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn acp_input_reader_bounds_bytes_and_preserves_framing() {
        for (bytes, limit, expected) in [
            (&b"1234\n"[..], 4, "1234"),
            (&b"1234"[..], 4, "1234"),
            (&b"123\r\n"[..], 4, "123\r"),
            (&b"\n"[..], 0, ""),
            ("\u{00e9}\n".as_bytes(), 2, "\u{00e9}"),
        ] {
            let mut reader = io::BufReader::with_capacity(1, io::Cursor::new(bytes));
            assert_eq!(
                read_acp_input_frame(&mut reader, limit).unwrap().as_deref(),
                Some(expected)
            );
            assert!(read_acp_input_frame(&mut reader, limit).unwrap().is_none());
        }
        for suffix in ["", "\n", "\r\n", "\n{\"method\":\"exit\"}\n"] {
            let bytes = format!("{}{suffix}", "x".repeat(1024));
            let mut reader = io::BufReader::with_capacity(8, io::Cursor::new(bytes.as_bytes()));
            let error = read_acp_input_frame(&mut reader, 32).expect_err("oversized frame");
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert!(error.to_string().contains("PI_ACP_INPUT_LIMIT"));
            assert!(reader.get_ref().position() <= 40, "must not read the tail");
        }
        let error =
            read_acp_input_frame(&mut io::Cursor::new(b"\xff\n"), 4).expect_err("invalid UTF-8");
        assert!(error.to_string().contains("PI_ACP_INPUT_UTF8"));
    }

    #[test]
    fn acp_input_reader_retries_interrupts_but_reports_io_failure() {
        struct FaultReader {
            bytes: io::Cursor<Vec<u8>>,
            fault: Option<io::ErrorKind>,
        }
        impl io::Read for FaultReader {
            fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
                io::Read::read(&mut self.bytes, buffer)
            }
        }
        impl BufRead for FaultReader {
            fn fill_buf(&mut self) -> io::Result<&[u8]> {
                if let Some(kind) = self.fault.take() {
                    return Err(kind.into());
                }
                self.bytes.fill_buf()
            }
            fn consume(&mut self, count: usize) {
                self.bytes.consume(count);
            }
        }
        let mut reader = FaultReader {
            bytes: io::Cursor::new(b"ok\n".to_vec()),
            fault: Some(io::ErrorKind::Interrupted),
        };
        assert_eq!(
            read_acp_input_frame(&mut reader, 2).unwrap().as_deref(),
            Some("ok")
        );
        reader.fault = Some(io::ErrorKind::BrokenPipe);
        assert_eq!(
            read_acp_input_frame(&mut reader, 2).unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
    }

    #[test]
    fn acp_input_forwarder_preserves_failure_order_without_admitting_a_suffix() {
        let (sender, mut receiver) = asupersync::channel::mpsc::channel(ACP_INPUT_QUEUE_CAPACITY);
        let mut reader = io::Cursor::new(b"ok\n12345\n{\"method\":\"exit\"}\n");
        forward_acp_input(&mut reader, &sender, 4);
        assert_eq!(receiver.try_recv().unwrap().unwrap(), "ok");
        assert!(
            receiver
                .try_recv()
                .unwrap()
                .unwrap_err()
                .to_string()
                .contains("PI_ACP_INPUT_LIMIT")
        );
        assert!(receiver.try_recv().is_err());
    }

    #[test]
    fn acp_input_failure_reports_parse_error_and_settles_active_owners() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        let handle = runtime.handle();
        runtime.block_on(async {
            let root = tempfile::tempdir().unwrap();
            let options = acp_workspace_options(root.path(), handle);
            let (sender, receiver) =
                asupersync::channel::mpsc::channel(ACP_INPUT_QUEUE_CAPACITY);
            let bytes = format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}}\n{}\n{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"session/new\"}}\n",
                "x".repeat(129)
            );
            forward_acp_input(&mut io::Cursor::new(bytes.as_bytes()), &sender, 128);
            drop(sender);
            let (tx, rx) = std::sync::mpsc::sync_channel(8);
            let output = AcpOutput::new(tx);
            let (abort, signal) = AbortHandle::new();
            let mut owner = output.begin_prompt("active-owner".into(), abort).unwrap();
            owner.started = true;
            let settle = async {
                signal.wait().await;
                // The transport must await the owner's durable settlement,
                // rather than returning as soon as cancellation is requested.
                owner.settled = true;
                drop(owner);
            };
            let (result, ()) = futures::join!(
                Box::pin(run_with_input(
                    options,
                    AcpInput::Stdio(receiver),
                    output.clone(),
                    None,
                )),
                settle,
            );
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("PI_ACP_INPUT_LIMIT")
            );
            assert!(signal.is_aborted());
            assert!(output.shared.state.lock().unwrap().prompts.is_empty());
            let frames = rx
                .try_iter()
                .map(|line| serde_json::from_str::<Value>(&line).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(frames.len(), 2, "rejected tail must never dispatch");
            assert_eq!(frames[0]["id"], 1);
            assert_eq!(frames[0]["result"]["protocolVersion"], 1);
            assert_eq!(frames[1]["id"], Value::Null);
            assert_eq!(frames[1]["error"]["code"], PARSE_ERROR);
        });
    }

    #[test]
    fn acp_bounded_json_errors_remain_recoverable() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        let handle = runtime.handle();
        runtime.block_on(async {
            let root = tempfile::tempdir().unwrap();
            let options = acp_workspace_options(root.path(), handle);
            let (sender, receiver) = asupersync::channel::mpsc::channel(ACP_INPUT_QUEUE_CAPACITY);
            let bytes = b"{bad json}\n{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"initialize\"}";
            forward_acp_input(&mut io::Cursor::new(bytes), &sender, 128);
            drop(sender);
            let (tx, rx) = std::sync::mpsc::sync_channel(8);
            Box::pin(run_with_input(
                options,
                AcpInput::Stdio(receiver),
                AcpOutput::new(tx),
                None,
            ))
            .await
            .expect("ordinary malformed JSON does not close admission");
            let frames = rx
                .try_iter()
                .map(|line| serde_json::from_str::<Value>(&line).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(frames.len(), 2);
            assert_eq!(frames[0]["error"]["code"], PARSE_ERROR);
            assert_eq!(frames[1]["id"], 7);
            assert_eq!(frames[1]["result"]["protocolVersion"], 1);
        });
    }

    fn run_acp_file_requests(
        root: &std::path::Path,
        cwd: &std::path::Path,
        requests: Vec<Value>,
    ) -> Vec<Value> {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        let mut options = acp_workspace_options(root, runtime.handle());
        options.launch.no_extensions = true;
        options.launch.no_mcp = true;
        options.launch.no_skills = true;
        let mut frames = vec![
            json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "session/new",
                "params": {"cwd": cwd, "mcpServers": []}
            }),
        ];
        frames.extend(requests);
        let (sender, receiver) = asupersync::channel::mpsc::channel(frames.len());
        for frame in frames {
            sender.try_send(frame.to_string()).unwrap();
        }
        drop(sender);
        let (tx, rx) = std::sync::mpsc::sync_channel(64);
        runtime.block_on(async {
            Box::pin(run(options, receiver, AcpOutput::new(tx)))
                .await
                .expect("bounded file requests must leave ACP usable");
        });
        let frames = rx
            .try_iter()
            .map(|line| serde_json::from_str::<Value>(&line).unwrap())
            .collect::<Vec<_>>();
        assert!(
            frames
                .iter()
                .any(|frame| { frame["id"] == 2 && frame["result"]["sessionId"].is_string() }),
            "the real dispatcher must create the requested session: {frames:?}"
        );
        frames
    }

    #[test]
    fn acp_file_dispatch_preserves_normal_io_and_bounds_reads() {
        let root = tempfile::tempdir().unwrap();
        let cwd = root.path().join("workspace");
        std::fs::create_dir(&cwd).unwrap();
        let target = cwd.join("note.txt");
        let oversized = cwd.join("oversized.txt");
        std::fs::File::create(&oversized)
            .unwrap()
            .set_len(MAX_ACP_TEXT_FILE_BYTES + 1)
            .unwrap();
        let frames = run_acp_file_requests(
            root.path(),
            &cwd,
            vec![
                json!({
                    "jsonrpc": "2.0", "id": 3, "method": "write_text_file",
                    "params": {"path": target, "contents": "initial longer content\n"}
                }),
                json!({
                    "jsonrpc": "2.0", "id": 4, "method": "write_text_file",
                    "params": {"path": target, "contents": "short\n"}
                }),
                json!({
                    "jsonrpc": "2.0", "id": 5, "method": "read_text_file",
                    "params": {"path": oversized}
                }),
                json!({
                    "jsonrpc": "2.0", "id": 6, "method": "read_text_file",
                    "params": {"path": target}
                }),
            ],
        );
        for id in [3, 4] {
            assert_eq!(
                frames.iter().find(|frame| frame["id"] == id).unwrap()["result"]["success"],
                true
            );
        }
        assert!(frames.iter().find(|frame| frame["id"] == 5).unwrap()["error"].is_object());
        assert_eq!(
            frames.iter().find(|frame| frame["id"] == 6).unwrap()["result"]["contents"],
            "short\n"
        );
        assert_eq!(std::fs::read(&target).unwrap(), b"short\n");
    }

    #[test]
    fn acp_file_dispatch_rejects_malformed_session_scopes_without_broadening_access() {
        let root = tempfile::tempdir().unwrap();
        let cwd = root.path().join("workspace");
        std::fs::create_dir(&cwd).unwrap();
        let target = cwd.join("sentinel.txt");
        std::fs::write(&target, "unchanged bytes").unwrap();
        let mut requests = Vec::new();
        let mut id = 3;
        for session_id in [
            Value::Null,
            json!(7),
            json!({}),
            json!([]),
            json!(false),
            json!(""),
            json!("   "),
            json!("unknown-session"),
        ] {
            for method in ["read_text_file", "write_text_file"] {
                requests.push(json!({
                    "jsonrpc": "2.0", "id": id, "method": method,
                    "params": {
                        "sessionId": session_id,
                        "path": target,
                        "contents": "must not be written"
                    }
                }));
                id += 1;
            }
        }
        requests.push(json!({
            "jsonrpc": "2.0", "id": id, "method": "read_text_file",
            "params": {"path": target}
        }));
        let frames = run_acp_file_requests(root.path(), &cwd, requests);
        for rejected_id in 3..id {
            assert_eq!(
                frames
                    .iter()
                    .find(|frame| frame["id"] == rejected_id)
                    .unwrap()["error"]["code"],
                INVALID_PARAMS,
                "request {rejected_id}: explicit invalid scope must fail closed"
            );
        }
        assert_eq!(
            frames.iter().find(|frame| frame["id"] == id).unwrap()["result"]["contents"],
            "unchanged bytes",
            "omitting the optional scope still permits the existing workspace union"
        );
        assert_eq!(std::fs::read(&target).unwrap(), b"unchanged bytes");
    }

    #[cfg(unix)]
    #[test]
    fn acp_file_dispatch_cannot_create_or_change_outside_targets_through_links() {
        use std::os::unix::fs::symlink;

        let root = tempfile::tempdir().unwrap();
        let cwd = root.path().join("workspace");
        let outside = root.path().join("outside");
        std::fs::create_dir(&cwd).unwrap();
        std::fs::create_dir(&outside).unwrap();
        let absent = outside.join("must-not-be-created.txt");
        let sentinel = outside.join("sentinel.txt");
        std::fs::write(&sentinel, "outside bytes").unwrap();
        let dangling = cwd.join("dangling.txt");
        let existing = cwd.join("existing-link.txt");
        let parent_link = cwd.join("parent-link");
        let hard_link = cwd.join("hard-link.txt");
        symlink(&absent, &dangling).unwrap();
        symlink(&sentinel, &existing).unwrap();
        symlink(&outside, &parent_link).unwrap();
        std::fs::hard_link(&sentinel, &hard_link).unwrap();

        let mut requests = Vec::new();
        for (id, path) in [
            (3, dangling.clone()),
            (4, existing.clone()),
            (5, parent_link.join("sentinel.txt")),
            (6, absent.clone()),
        ] {
            requests.push(json!({
                "jsonrpc": "2.0", "id": id, "method": "write_text_file",
                "params": {"path": path, "contents": "must not escape"}
            }));
        }
        requests.push(json!({
            "jsonrpc": "2.0", "id": 7, "method": "read_text_file",
            "params": {"path": existing}
        }));
        requests.push(json!({
            "jsonrpc": "2.0", "id": 8, "method": "write_text_file",
            "params": {"path": hard_link, "contents": "workspace replacement"}
        }));
        let frames = run_acp_file_requests(root.path(), &cwd, requests);
        for id in 3..=7 {
            assert_eq!(
                frames.iter().find(|frame| frame["id"] == id).unwrap()["error"]["code"],
                INVALID_PARAMS,
                "request {id} must be rejected"
            );
        }
        assert_eq!(
            frames.iter().find(|frame| frame["id"] == 8).unwrap()["result"]["success"],
            true
        );
        assert!(
            !absent.exists(),
            "a dangling symlink must not create its target"
        );
        assert!(std::fs::symlink_metadata(&dangling).unwrap().is_symlink());
        assert_eq!(std::fs::read(&sentinel).unwrap(), b"outside bytes");
        assert_eq!(std::fs::read(&hard_link).unwrap(), b"workspace replacement");
    }

    #[cfg(unix)]
    #[test]
    fn acp_file_dispatch_rejects_fifo_and_processes_the_next_request() {
        use rustix::fs::{Mode, OFlags};

        let root = tempfile::tempdir().unwrap();
        let cwd = root.path().join("workspace");
        std::fs::create_dir(&cwd).unwrap();
        let fifo = cwd.join("stream");
        rustix::fs::mkfifoat(rustix::fs::CWD, &fifo, Mode::RUSR | Mode::WUSR).unwrap();
        let readable = cwd.join("ordinary.txt");
        std::fs::write(&readable, "still responsive").unwrap();
        let requests = vec![
            json!({
                "jsonrpc": "2.0", "id": 3, "method": "read_text_file",
                "params": {"path": fifo}
            }),
            json!({
                "jsonrpc": "2.0", "id": 4, "method": "read_text_file",
                "params": {"path": readable}
            }),
        ];
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let _ = tx.send(run_acp_file_requests(root.path(), &cwd, requests));
        });
        let result = rx.recv_timeout(Duration::from_secs(10));
        if result.is_err() {
            // A regression to fs::read must fail rather than hang the suite.
            // Release a blocking FIFO reader and immediately send EOF.
            drop(rustix::fs::open(
                &fifo,
                OFlags::WRONLY | OFlags::NONBLOCK | OFlags::CLOEXEC,
                Mode::empty(),
            ));
            // Bound the rescue as well: even a broken reader must not turn
            // this regression into an unconditional join hang.
            let _ = rx.recv_timeout(Duration::from_secs(10));
        }
        if worker.is_finished() {
            worker.join().expect("ACP file dispatch worker");
        }
        let frames = result.expect("a FIFO must not stall ACP dispatch");
        assert!(frames.iter().find(|frame| frame["id"] == 3).unwrap()["error"].is_object());
        assert_eq!(
            frames.iter().find(|frame| frame["id"] == 4).unwrap()["result"]["contents"],
            "still responsive"
        );
    }

    #[test]
    fn acp_file_scope_never_borrows_another_sessions_workspace() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        let root = tempfile::tempdir().unwrap();
        let options = acp_workspace_options(root.path(), runtime.handle());
        let left = root.path().join("left");
        let right = root.path().join("right");
        std::fs::create_dir(&left).unwrap();
        std::fs::create_dir(&right).unwrap();
        let (left_id, left_state) =
            handle_session_new(&json!({"cwd": left, "mcpServers": []}), &options, None).unwrap();
        let (right_id, right_state) =
            handle_session_new(&json!({"cwd": right, "mcpServers": []}), &options, None).unwrap();
        let sessions = Arc::new(Mutex::new(HashMap::from([
            (left_id.clone(), Arc::new(Mutex::new(left_state))),
            (right_id, Arc::new(Mutex::new(right_state))),
        ])));
        runtime.block_on(async {
            let cx = AgentCx::for_current_or_request();
            let roots = file_operation_roots(Some(&left_id), &sessions, &cx)
                .await
                .unwrap();
            assert_eq!(roots, vec![left.canonicalize().unwrap()]);
            assert!(write_acp_text_file(&right.join("denied.txt"), &roots, b"denied").is_err());
            assert!(!right.join("denied.txt").exists());
            assert!(
                file_operation_roots(Some("unknown-session"), &sessions, &cx)
                    .await
                    .is_err()
            );
            assert_eq!(
                file_operation_roots(None, &sessions, &cx)
                    .await
                    .unwrap()
                    .len(),
                2
            );
        });
    }

    #[derive(Clone, Copy)]
    enum PromptTestOutcome {
        Complete,
        OpenError,
        StreamError,
        Aborted,
        StreamAborted,
        ErrorThenComplete,
        StreamAbortedThenComplete,
        ToolThenBurst,
        WriteThenPending,
    }

    struct PromptTestProvider {
        outcome: PromptTestOutcome,
        calls: AtomicUsize,
        pending_tool_started: Arc<AtomicBool>,
        save_fault: Option<(Arc<Mutex<Session>>, PathBuf)>,
    }

    const PRIVATE_PROMPT_ERROR: &str =
        "HTTP 503: {\"authorization\":\"PRIVATE-CREDENTIAL\",\"prompt\":\"PRIVATE-PROMPT\"}";

    #[async_trait::async_trait]
    #[allow(clippy::unnecessary_literal_bound)]
    impl crate::provider::Provider for PromptTestProvider {
        fn name(&self) -> &str {
            "acp-test-provider"
        }

        fn api(&self) -> &str {
            "acp-test-api"
        }

        fn model_id(&self) -> &str {
            "acp-test-model"
        }

        async fn stream(
            &self,
            _context: &crate::provider::Context<'_>,
            _options: &StreamOptions,
        ) -> Result<std::pin::Pin<Box<dyn futures::Stream<Item = Result<StreamEvent>> + Send>>>
        {
            let call_number = self.calls.fetch_add(1, Ordering::SeqCst);
            if let Some((stored, path)) = &self.save_fault {
                stored.try_lock().expect("prompt already persisted").path = Some(path.clone());
            }
            match self.outcome {
                PromptTestOutcome::OpenError => {
                    return Err(Error::provider(self.name(), PRIVATE_PROMPT_ERROR));
                }
                PromptTestOutcome::Aborted => return Err(Error::Aborted),
                _ => {}
            }
            let partial = AssistantMessage {
                provider: self.name().to_string(),
                model: self.model_id().to_string(),
                api: self.api().to_string(),
                ..AssistantMessage::default()
            };
            let mut message = partial.clone();
            let mut events = vec![Ok(StreamEvent::Start { partial })];
            if matches!(self.outcome, PromptTestOutcome::WriteThenPending) && call_number == 0 {
                message.content = vec![
                    serde_json::from_value(json!({
                        "type": "toolCall",
                        "id": "write-before-shutdown",
                        "name": "write",
                        "arguments": {
                            "path": "shutdown-effect.txt",
                            "content": "written before shutdown\n",
                        },
                    }))
                    .expect("write fixture"),
                    serde_json::from_value(json!({
                        "type": "toolCall",
                        "id": "pending-during-shutdown",
                        "name": "pending_shutdown_tool",
                        "arguments": {},
                    }))
                    .expect("pending tool fixture"),
                ];
                message.stop_reason = StopReason::ToolUse;
                events.push(Ok(StreamEvent::Done {
                    reason: StopReason::ToolUse,
                    message,
                }));
            } else if matches!(self.outcome, PromptTestOutcome::ToolThenBurst) && call_number == 0 {
                message.content = vec![
                    serde_json::from_value(json!({
                        "type": "toolCall",
                        "id": "clock-before-burst",
                        "name": "current_time",
                        "arguments": {},
                    }))
                    .expect("tool call fixture"),
                ];
                message.stop_reason = StopReason::ToolUse;
                events.push(Ok(StreamEvent::Done {
                    reason: StopReason::ToolUse,
                    message,
                }));
            } else if matches!(self.outcome, PromptTestOutcome::ToolThenBurst) {
                message.content = vec![ContentBlock::Text(TextContent::new("reply ".repeat(16)))];
                for _ in 0..16 {
                    events.push(Ok(StreamEvent::TextDelta {
                        content_index: 0,
                        delta: "reply ".to_string(),
                    }));
                }
                events.push(Ok(StreamEvent::Done {
                    reason: StopReason::Stop,
                    message,
                }));
            } else if matches!(self.outcome, PromptTestOutcome::Complete)
                || (call_number > 0
                    && matches!(
                        self.outcome,
                        PromptTestOutcome::ErrorThenComplete
                            | PromptTestOutcome::StreamAbortedThenComplete
                    ))
            {
                message.content = vec![ContentBlock::Text(TextContent::new("Provider reply"))];
                events.push(Ok(StreamEvent::TextDelta {
                    content_index: 0,
                    delta: "Provider reply".to_string(),
                }));
                events.push(Ok(StreamEvent::Done {
                    reason: StopReason::Stop,
                    message,
                }));
            } else {
                message.stop_reason = if matches!(
                    self.outcome,
                    PromptTestOutcome::StreamAborted | PromptTestOutcome::StreamAbortedThenComplete
                ) {
                    StopReason::Aborted
                } else {
                    StopReason::Error
                };
                message.error_message = Some(PRIVATE_PROMPT_ERROR.to_string());
                events.push(Ok(StreamEvent::Error {
                    reason: message.stop_reason,
                    error: message,
                }));
            }
            Ok(Box::pin(futures::stream::iter(events)))
        }
    }

    struct PendingShutdownTool {
        started: Arc<AtomicBool>,
    }

    #[async_trait::async_trait]
    #[allow(clippy::unnecessary_literal_bound)]
    impl crate::tools::Tool for PendingShutdownTool {
        fn name(&self) -> &str {
            "pending_shutdown_tool"
        }

        fn label(&self) -> &str {
            "Pending shutdown tool"
        }

        fn description(&self) -> &str {
            "Wait until the owning native turn is cancelled or dropped"
        }

        fn parameters(&self) -> Value {
            json!({"type":"object"})
        }

        fn effects(&self) -> crate::tools::ToolEffects {
            crate::tools::ToolEffects::read()
        }

        async fn execute(
            &self,
            _id: &str,
            _input: Value,
            _update: Option<Box<dyn Fn(crate::tools::ToolUpdate) + Send + Sync>>,
        ) -> Result<crate::tools::ToolOutput> {
            self.started.store(true, Ordering::SeqCst);
            futures::future::pending().await
        }
    }

    async fn prompt_test_state(
        root: &std::path::Path,
        outcome: PromptTestOutcome,
        fail_after_provider: bool,
    ) -> (
        Arc<Mutex<AcpSessionState>>,
        Arc<PromptTestProvider>,
        Arc<Mutex<Session>>,
    ) {
        let mut stored =
            Session::create_with_dir_and_store(Some(root.to_path_buf()), SessionStoreKind::Jsonl);
        stored.set_model_header(
            Some("acp-test-provider".to_string()),
            Some("acp-test-model".to_string()),
            Some("off".to_string()),
        );
        stored.save().await.expect("persist initial metadata");
        let stored = Arc::new(Mutex::new(stored));
        let provider = Arc::new(PromptTestProvider {
            outcome,
            calls: AtomicUsize::new(0),
            pending_tool_started: Arc::new(AtomicBool::new(false)),
            save_fault: fail_after_provider.then(|| (Arc::clone(&stored), root.to_path_buf())),
        });
        let tool_names: &[&str] = match outcome {
            PromptTestOutcome::ToolThenBurst => &["current_time"],
            PromptTestOutcome::WriteThenPending => &["write"],
            _ => &[],
        };
        let mut tools = ToolRegistry::new(tool_names, root, None);
        if matches!(outcome, PromptTestOutcome::WriteThenPending) {
            tools.push(Box::new(PendingShutdownTool {
                started: Arc::clone(&provider.pending_tool_started),
            }));
        }
        let agent = crate::agent::Agent::new(
            Arc::clone(&provider) as Arc<dyn crate::provider::Provider>,
            tools,
            crate::agent::AgentConfig::default(),
        );
        let session = AgentSession::new(
            agent,
            Arc::clone(&stored),
            true,
            ResolvedCompactionSettings {
                enabled: false,
                ..ResolvedCompactionSettings::default()
            },
        );
        let state = Arc::new(Mutex::new(AcpSessionState {
            agent_session: Some(AgentSessionHandle::from_session_with_listeners(
                session,
                EventListeners::default(),
            )),
            available_models: Vec::new(),
            cwd: root.to_path_buf(),
            config: Arc::new(Config::default()),
            plan_auto_approve: false,
            plan_models: planning::ModelRoles::default(),
            global_dir: root.to_path_buf(),
            mcp: None,
        }));
        (state, provider, stored)
    }

    async fn drive_test_prompt(
        state: Arc<Mutex<AcpSessionState>>,
        signal: AbortSignal,
    ) -> (&'static str, Vec<Value>) {
        let (tx, rx) = std::sync::mpsc::sync_channel(16);
        let tx = AcpOutput::new(tx);
        let reason = Box::pin(run_prompt(
            state,
            AcpPrompt::text("editor prompt"),
            None,
            signal,
            tx,
            "editor-session".to_string(),
            AgentCx::for_current_or_request(),
        ))
        .await;
        let updates = rx
            .try_iter()
            .map(|line| serde_json::from_str(&line).expect("ACP notification"))
            .collect();
        (reason, updates)
    }

    async fn enable_acp_command_fixture(
        state: &Arc<Mutex<AcpSessionState>>,
        root: &std::path::Path,
    ) {
        let entry = root.join("acp-commands.mjs");
        std::fs::write(
            &entry,
            r"
            export default function(pi) {
                pi.registerCommand('echo', {
                    description: 'Echo the original command arguments',
                    handler: async (args, ctx) => {
                        await pi.getThinkingLevel();
                        pi.sendMessage({
                            customType: 'command-output', content: 'Command note: ' + args,
                            display: true, details: { private: 'PRIVATE-COMMAND-DETAILS' }
                        });
                        pi.sendMessage({
                            customType: 'command-private', content: 'PRIVATE-COMMAND-STATE',
                            display: false
                        });
                        return { args, hasUI: ctx.hasUI };
                    }
                });
                pi.registerCommand('workflow', { handler: async () => {
                    await pi.getThinkingLevel();
                    pi.sendUserMessage('Generated first');
                    pi.sendMessage({
                        customType: 'workflow-note', content: 'Generated custom', display: true
                    }, { triggerTurn: true });
                    pi.sendUserMessage('Generated last');
                }});
                pi.registerCommand('workflow-outcome', { handler: async () => {
                    await pi.getThinkingLevel();
                    pi.sendUserMessage('First generated step');
                    pi.sendUserMessage('Second generated step');
                    return 'Workflow finished';
                }});
                pi.registerCommand('publish', { handler: () => {
                    pi.registerCommand('late-command', {
                        description: 'Registered after startup', handler: () => 'late result'
                    });
                }});
                pi.registerCommand('wait', { handler: async () => {
                    pi.sendMessage({
                        customType: 'waiting', content: 'Waiting for cancellation', display: true
                    });
                    await new Promise(() => {});
                    pi.sendUserMessage('must never run');
                }});
                pi.registerCommand('mcp', { handler: () => { throw new Error('reserved'); }});
                for (const name of ['compact', 'shake', 'handoff']) {
                    pi.registerCommand(name, { handler: () => { throw new Error('reserved context command'); }});
                }
            }
            ",
        )
        .unwrap();
        let cx = AgentCx::for_current_or_request();
        let mut guard = OwnedMutexGuard::lock(Arc::clone(state), &cx).await.unwrap();
        guard
            .agent_session
            .as_mut()
            .unwrap()
            .session_mut()
            .enable_extensions(&[], root, None, &[entry])
            .await
            .unwrap();
    }

    async fn drive_test_command(
        state: Arc<Mutex<AcpSessionState>>,
        text: &str,
        signal: AbortSignal,
    ) -> (&'static str, Vec<Value>) {
        let wire = vec![json!({ "type": "text", "text": text })];
        let command = {
            let cx = AgentCx::for_current_or_request();
            let guard = state.lock(&cx).await.unwrap();
            commands::extension_from_prompt(&wire, guard.agent_session.as_ref())
                .unwrap()
                .expect("registered extension command")
        };
        let (tx, rx) = std::sync::mpsc::sync_channel(128);
        let reason = Box::pin(run_prompt(
            state,
            AcpPrompt::text(text),
            Some(command),
            signal,
            AcpOutput::new(tx),
            "editor-session".to_string(),
            AgentCx::for_current_or_request(),
        ))
        .await;
        let updates = rx
            .try_iter()
            .map(|line| serde_json::from_str(&line).unwrap())
            .collect();
        (reason, updates)
    }

    #[test]
    fn extension_commands_run_without_provider_and_publish_persisted_output() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            let root = tempfile::tempdir().unwrap();
            let (state, provider, stored) =
                prompt_test_state(root.path(), PromptTestOutcome::Complete, false).await;
            enable_acp_command_fixture(&state, root.path()).await;
            let (_, signal) = AbortHandle::new();
            let (reason, updates) = drive_test_command(
                Arc::clone(&state),
                "  /echo Keep  These ARGs\nnext line",
                signal,
            )
            .await;
            assert_eq!(reason, ACP_STOP_REASON_END_TURN);
            assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
            let texts: Vec<_> = updates.iter().map(prompt_notice_text).collect();
            assert_eq!(texts.len(), 2, "one custom message and the handler result");
            assert_eq!(texts[0], "Command note: Keep  These ARGs\nnext line");
            assert!(texts[1].contains(r#""hasUI":false"#));
            assert!(
                !updates
                    .iter()
                    .any(|line| line.to_string().contains("PRIVATE"))
            );
            let path = stored.try_lock().unwrap().path.clone().unwrap();
            let saved = Session::open(path.to_str().unwrap()).await.unwrap();
            assert!(saved.to_messages_for_current_path().iter().any(|message| {
                matches!(message, crate::model::Message::Custom(message)
                    if message.content == "Command note: Keep  These ARGs\nnext line")
            }));
            assert!(state.try_lock().unwrap().agent_session.is_some());

            let (_, signal) = AbortHandle::new();
            let (_, updates) = drive_test_command(Arc::clone(&state), "/publish", signal).await;
            let catalog = updates
                .iter()
                .find(|value| {
                    value["params"]["update"]["sessionUpdate"] == "available_commands_update"
                })
                .expect("late registration refreshes editor completions");
            assert!(
                catalog["params"]["update"]["availableCommands"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|command| command["name"] == "late-command")
            );
            let (_, signal) = AbortHandle::new();
            let (_, updates) = drive_test_command(state, "/late-command", signal).await;
            assert_eq!(
                prompt_notice_text(&updates[0]),
                "/late-command → late result"
            );
            assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn extension_command_save_failure_blocks_success_and_future_provider_calls() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            let root = tempfile::tempdir().unwrap();
            let (state, provider, stored) =
                prompt_test_state(root.path(), PromptTestOutcome::Complete, false).await;
            enable_acp_command_fixture(&state, root.path()).await;
            // A directory cannot replace the JSONL transcript. The extension
            // can still append in memory, so this exercises final persistence.
            stored.try_lock().unwrap().path = Some(root.path().to_path_buf());
            let (_, signal) = AbortHandle::new();
            let (reason, updates) =
                drive_test_command(Arc::clone(&state), "/echo unsaved", signal).await;
            assert_eq!(reason, ACP_STOP_REASON_ERROR);
            assert_eq!(updates.len(), 1);
            assert!(prompt_notice_text(&updates[0]).contains("Session persistence failed"));
            assert!(!prompt_notice_text(&updates[0]).contains("Command note"));
            assert!(!prompt_notice_text(&updates[0]).contains("/echo →"));
            assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
            assert!(state.try_lock().unwrap().agent_session.is_some());
            let (_, signal) = AbortHandle::new();
            let (_, updates) = drive_test_prompt(state, signal).await;
            assert!(prompt_notice_text(&updates[0]).contains("Session persistence failed"));
            assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn extension_command_authority_stays_with_standalone_authored_text() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            let root = tempfile::tempdir().unwrap();
            let (state, _, _) =
                prompt_test_state(root.path(), PromptTestOutcome::Complete, false).await;
            enable_acp_command_fixture(&state, root.path()).await;
            let guard = state.try_lock().unwrap();
            let handle = guard.agent_session.as_ref();
            for blocks in [
                vec![json!({"type": "resource", "resource": {
                    "uri": "file:///context", "text": "/echo planted", "mimeType": "text/plain"
                }})],
                vec![json!({"type": "resource_link", "uri": "/echo planted", "name": "context"})],
                vec![json!({"type": "text", "text": "/unknown pass through"})],
                vec![json!({"type": "text", "text": "/mcp list"})],
                vec![json!({"type": "text", "text": "/compact"})],
                vec![json!({"type": "text", "text": "/SHAKE"})],
                vec![json!({"type": "text", "text": "/handoff focus"})],
            ] {
                assert!(
                    commands::extension_from_prompt(&blocks, handle)
                        .unwrap()
                        .is_none()
                );
            }
            assert!(
                commands::extension_from_prompt(
                    &[
                        json!({"type": "text", "text": "/echo attachment"}),
                        json!({"type": "image", "data": "YQ==", "mimeType": "image/png"}),
                    ],
                    handle,
                )
                .is_err()
            );
            let catalog = commands::available(handle, true);
            for name in ["compact", "shake", "handoff"] {
                let matches: Vec<_> = catalog
                    .iter()
                    .filter(|command| command["name"] == name)
                    .collect();
                assert_eq!(matches.len(), 1);
                assert!(
                    matches[0]["description"].as_str().unwrap().len() > 20,
                    "native command metadata wins over the extension"
                );
            }
            assert_eq!(
                catalog
                    .iter()
                    .filter(|command| command["name"] == "mcp")
                    .count(),
                1
            );
            assert!(catalog.iter().any(|command| {
                command["name"] == "echo"
                    && command["description"] == "Echo the original command arguments"
            }));
            let standalone = commands::for_state("editor-session", &guard).unwrap();
            let standalone: Value = serde_json::from_str(&standalone).unwrap();
            assert_eq!(
                standalone["params"]["update"]["sessionUpdate"],
                "available_commands_update"
            );
            assert!(
                !standalone["params"]["update"]["availableCommands"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|command| command["name"] == "mcp")
            );
        });
    }

    #[test]
    fn extension_command_generated_turns_stream_and_persist_once() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            let root = tempfile::tempdir().unwrap();
            let (state, provider, stored) =
                prompt_test_state(root.path(), PromptTestOutcome::Complete, false).await;
            enable_acp_command_fixture(&state, root.path()).await;
            let (_, signal) = AbortHandle::new();
            let (reason, updates) = drive_test_command(state, "/workflow", signal).await;
            assert_eq!(reason, ACP_STOP_REASON_END_TURN);
            assert_eq!(provider.calls.load(Ordering::SeqCst), 3);
            let text_count = |kind: &str, text: &str| {
                updates
                    .iter()
                    .filter(|value| {
                        value["params"]["update"]["sessionUpdate"] == kind
                            && value["params"]["update"]["content"]["text"] == text
                    })
                    .count()
            };
            assert_eq!(text_count("agent_message_chunk", "Provider reply"), 3);
            assert_eq!(text_count("user_message_chunk", "Generated first"), 1);
            assert_eq!(text_count("user_message_chunk", "Generated last"), 1);
            assert_eq!(text_count("agent_message_chunk", "Generated custom"), 1);
            let path = stored.try_lock().unwrap().path.clone().unwrap();
            let saved = Session::open(path.to_str().unwrap()).await.unwrap();
            let messages = saved.to_messages_for_current_path();
            assert_eq!(
                messages
                    .iter()
                    .filter(|message| matches!(message, crate::model::Message::Assistant(_)))
                    .count(),
                3
            );
            assert_eq!(
                messages
                    .iter()
                    .filter(|message| matches!(message, crate::model::Message::User(_)))
                    .count(),
                2
            );
        });
    }

    #[test]
    fn extension_command_preserves_failed_generated_turn_before_later_success() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            for (outcome, failed_stop, expected_reason) in [
                (
                    PromptTestOutcome::ErrorThenComplete,
                    StopReason::Error,
                    ACP_STOP_REASON_ERROR,
                ),
                (
                    PromptTestOutcome::StreamAbortedThenComplete,
                    StopReason::Aborted,
                    ACP_STOP_REASON_CANCELLED,
                ),
            ] {
                let root = tempfile::tempdir().unwrap();
                let (state, provider, stored) =
                    prompt_test_state(root.path(), outcome, false).await;
                enable_acp_command_fixture(&state, root.path()).await;
                let (_, signal) = AbortHandle::new();
                let (reason, updates) =
                    drive_test_command(Arc::clone(&state), "/workflow-outcome", signal).await;
                assert_eq!(reason, expected_reason);
                assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
                assert!(state.try_lock().unwrap().agent_session.is_some());
                let texts: Vec<_> = updates
                    .iter()
                    .filter(|update| {
                        update["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
                    })
                    .map(prompt_notice_text)
                    .collect();
                assert_eq!(
                    texts
                        .iter()
                        .filter(|text| **text == "Provider reply")
                        .count(),
                    1,
                    "the native driver completed the second generated turn"
                );
                assert_eq!(
                    texts.iter().filter(|text| text.contains("Error:")).count(),
                    usize::from(failed_stop == StopReason::Error),
                    "a failed run must produce one terminal notice after all queued runs"
                );
                assert!(!texts.iter().any(|text| text.contains("Workflow finished")));
                assert!(
                    !updates
                        .iter()
                        .any(|update| update.to_string().contains("PRIVATE"))
                );
                let path = stored.try_lock().unwrap().path.clone().unwrap();
                let saved = Session::open(path.to_str().unwrap()).await.unwrap();
                let stops: Vec<_> = saved
                    .to_messages_for_current_path()
                    .iter()
                    .filter_map(|message| match message {
                        crate::model::Message::Assistant(message) => Some(message.stop_reason),
                        _ => None,
                    })
                    .collect();
                assert_eq!(stops, vec![failed_stop, StopReason::Stop]);
            }
        });
    }

    #[test]
    fn cancelling_extension_handler_restores_owner_and_allows_next_prompt() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            let root = tempfile::tempdir().unwrap();
            let (state, provider, stored) =
                prompt_test_state(root.path(), PromptTestOutcome::Complete, false).await;
            enable_acp_command_fixture(&state, root.path()).await;
            let (abort, signal) = AbortHandle::new();
            let cancel = async {
                loop {
                    let started = stored.try_lock().is_ok_and(|session| {
                        session
                            .to_messages_for_current_path()
                            .iter()
                            .any(|message| {
                                matches!(message, crate::model::Message::Custom(message)
                                if message.custom_type == "waiting")
                            })
                    });
                    if started {
                        abort.abort();
                        break;
                    }
                    sleep(wall_now(), Duration::from_millis(2)).await;
                }
            };
            let ((reason, _), ()) = timeout(wall_now(), Duration::from_secs(5), async {
                futures::join!(
                    drive_test_command(Arc::clone(&state), "/wait", signal),
                    cancel
                )
            })
            .await
            .expect("command cancellation must settle promptly");
            assert_eq!(reason, ACP_STOP_REASON_CANCELLED);
            assert!(state.try_lock().unwrap().agent_session.is_some());
            assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
            let (_, signal) = AbortHandle::new();
            let (reason, _) = drive_test_prompt(state, signal).await;
            assert_eq!(reason, ACP_STOP_REASON_END_TURN);
            assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
            let messages = stored.try_lock().unwrap().to_messages_for_current_path();
            assert!(!messages.iter().any(|message| {
                matches!(message, crate::model::Message::User(user)
                    if matches!(&user.content, crate::model::UserContent::Text(text)
                        if text == "must never run"))
            }));
        });
    }

    fn prompt_notice_text(update: &Value) -> &str {
        assert_eq!(update["method"], "session/update");
        assert_eq!(update["params"]["sessionId"], "editor-session");
        assert_eq!(
            update["params"]["update"]["sessionUpdate"],
            "agent_message_chunk"
        );
        update["params"]["update"]["content"]["text"]
            .as_str()
            .expect("text notice")
    }

    /// Keep the receiver open and unread while the producer runs. The outer
    /// deadline also catches a regression back to blocking SyncSender::send:
    /// dropping the receiver then releases that worker instead of hanging the
    /// entire test process.
    fn with_non_draining_output<T: Send + 'static>(
        capacity: usize,
        initial_frames: usize,
        work: impl FnOnce(AcpOutput) -> T + Send + 'static,
    ) -> (T, Vec<String>) {
        let (tx, rx) = std::sync::mpsc::sync_channel(capacity);
        for index in 0..initial_frames {
            tx.try_send(format!("held-{index}"))
                .expect("preload output");
        }
        let output = AcpOutput::new(tx);
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
        let worker = std::thread::spawn(move || {
            let result = work(output);
            let _ = done_tx.send(result);
        });
        let result = done_rx.recv_timeout(Duration::from_secs(10));
        let frames = rx.try_iter().collect();
        drop(rx);
        if result.is_err() {
            let _ = done_rx.recv_timeout(Duration::from_secs(1));
            if worker.is_finished() {
                worker.join().expect("ACP output worker panicked");
            }
            panic!("ACP producer did not finish with an open, non-draining receiver");
        }
        worker.join().expect("ACP output worker panicked");
        (result.expect("output worker completed"), frames)
    }

    #[test]
    fn output_overflow_aborts_registered_prompts_and_releases_permissions() {
        let ((), frames) = with_non_draining_output(1, 1, |output| {
            let (first_abort, first_signal) = AbortHandle::new();
            let first = output
                .begin_prompt("first".into(), first_abort)
                .expect("first prompt");
            let (second_abort, second_signal) = AbortHandle::new();
            let second = output
                .begin_prompt("second".into(), second_abort)
                .expect("second prompt");
            let (reply_tx, mut reply_rx) = oneshot::channel();
            output.shared.pending_permissions.lock().unwrap().insert(
                "approval".into(),
                PendingPermission {
                    session_id: "first".into(),
                    request_id: json!("approval"),
                    sender: reply_tx,
                },
            );

            assert!(matches!(
                output.send("overflow".into()),
                Err(std::sync::mpsc::TrySendError::Full(_))
            ));
            assert!(first_signal.is_aborted());
            assert!(second_signal.is_aborted());
            assert!(output.shared.failure.is_aborted());
            assert!(output.shared.pending_permissions.lock().unwrap().is_empty());
            assert!(output.send("false-success".into()).is_err());
            let (rejected_abort, rejected_signal) = AbortHandle::new();
            assert!(output.begin_prompt("later".into(), rejected_abort).is_err());
            assert!(rejected_signal.is_aborted());

            let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
            runtime.block_on(async {
                let cx = AgentCx::for_current_or_request();
                assert!(reply_rx.recv(&cx).await.is_err());
                drop(first);
                drop(second);
                output
                    .finish_prompts()
                    .await
                    .expect("unstarted prompts drained");
            });
        });
        assert_eq!(frames, ["held-0"]);
    }

    #[test]
    fn steering_dispatch_inputs_reach_the_native_agent_and_persist_once() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        runtime.block_on(async {
            let root = tempfile::tempdir().unwrap();
            let (state, provider, stored) =
                prompt_test_state(root.path(), PromptTestOutcome::Complete, false).await;
            let (tx, rx) = std::sync::mpsc::sync_channel(64);
            let output = AcpOutput::new(tx);
            let (abort, signal) = AbortHandle::new();
            let mut guard = output.begin_prompt("editor-session".into(), abort).unwrap();
            for (id, text, queue) in [
                (11, "steered instruction", "steering"),
                (12, "next task", "followUp"),
            ] {
                let input = steering::Input::parse(
                    &json!({
                        "prompt": [{ "type": "text", "text": text }],
                        "_meta": { "steering": { "queue": queue } },
                    }),
                    Some(json!(id)),
                    &Config::default(),
                )
                .unwrap();
                output.enqueue_steering("editor-session", input);
            }
            assert!(
                rx.try_recv().is_err(),
                "dispatch must not claim native delivery before execution"
            );
            guard.started = true;
            let reason = Box::pin(run_prompt(
                Arc::clone(&state),
                AcpPrompt::text("editor prompt"),
                None,
                signal,
                output.clone(),
                "editor-session".into(),
                AgentCx::for_current_or_request(),
            ))
            .await;
            guard.settled = true;
            drop(guard);
            assert_eq!(reason, ACP_STOP_REASON_END_TURN);
            assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
            let path = stored.try_lock().unwrap().path.clone().unwrap();
            let reopened = Session::open(path.to_str().unwrap()).await.unwrap();
            let users = reopened
                .to_messages_for_current_path()
                .iter()
                .filter_map(|message| match message {
                    crate::model::Message::User(user) => {
                        Some(serde_json::to_string(&user.content).unwrap())
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(users.len(), 3);
            for (user, expected) in
                users
                    .iter()
                    .zip(["editor prompt", "steered instruction", "next task"])
            {
                assert!(user.contains(expected));
            }
            let frames = rx
                .try_iter()
                .map(|line| serde_json::from_str::<Value>(&line).unwrap())
                .collect::<Vec<_>>();
            for (id, queue) in [(11, "steering"), (12, "followUp")] {
                let replies = frames
                    .iter()
                    .filter(|frame| frame["id"] == id)
                    .collect::<Vec<_>>();
                assert_eq!(replies.len(), 1);
                assert_eq!(
                    replies[0]["result"],
                    json!({ "outcome": "injected", "queue": queue })
                );
            }
            assert!(state.try_lock().unwrap().agent_session.is_some());
        });
    }

    #[test]
    fn steering_idle_terminal_and_cancelled_dispatch_keep_input_with_client() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        runtime.block_on(async {
            let root = tempfile::tempdir().unwrap();
            let (state, provider, _) =
                prompt_test_state(root.path(), PromptTestOutcome::Complete, false).await;
            let (tx, rx) = std::sync::mpsc::sync_channel(16);
            let output = AcpOutput::new(tx);
            let input = |id| {
                steering::Input::parse(
                    &json!({ "prompt": "retained by editor" }),
                    Some(json!(id)),
                    &Config::default(),
                )
                .unwrap()
            };
            output.enqueue_steering("editor-session", input(1));
            let idle: Value = serde_json::from_str(&rx.try_recv().unwrap()).unwrap();
            assert_eq!(idle["id"], 1);
            assert_eq!(idle["result"]["outcome"], "promptRequired");
            let (abort, signal) = AbortHandle::new();
            let mut guard = output.begin_prompt("editor-session".into(), abort).unwrap();
            output.enqueue_steering("editor-session", input(2));
            output.abort_prompt("editor-session");
            output.enqueue_steering("editor-session", input(3));
            assert!(
                rx.try_recv().is_err(),
                "fallback replies wait until the owning turn retires"
            );
            guard.started = true;
            let reason = Box::pin(run_prompt(
                state,
                AcpPrompt::text("cancelled before start"),
                None,
                signal,
                output.clone(),
                "editor-session".into(),
                AgentCx::for_current_or_request(),
            ))
            .await;
            guard.settled = true;
            output
                .send(json_rpc_ok(json!(99), json!({ "stopReason": reason })))
                .unwrap();
            drop(guard);
            assert_eq!(reason, ACP_STOP_REASON_CANCELLED);
            assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
            let (abort, _) = AbortHandle::new();
            let guard = output.begin_prompt("editor-session".into(), abort).unwrap();
            output.enqueue_steering("editor-session", input(4));
            output.finish_steering("editor-session");
            drop(guard);
            let frames = rx
                .try_iter()
                .map(|line| serde_json::from_str::<Value>(&line).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(frames.len(), 4);
            assert_eq!(frames[0]["id"], 99);
            assert_eq!(frames[0]["result"]["stopReason"], "cancelled");
            for (frame, id) in frames[1..].iter().zip(2..=4) {
                assert_eq!(frame["id"], id);
                assert_eq!(frame["result"]["outcome"], "promptRequired");
            }
        });
    }

    #[test]
    fn steering_supersedes_only_its_sessions_permission_and_follow_up_does_not() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        runtime.block_on(async {
            let (tx, rx) = std::sync::mpsc::sync_channel(16);
            let output = AcpOutput::new(tx);
            let first_guard = output
                .begin_prompt("first".into(), AbortHandle::new().0)
                .unwrap();
            let second_guard = output
                .begin_prompt("second".into(), AbortHandle::new().0)
                .unwrap();
            let cx = AgentCx::for_current_or_request();
            let client = AcpPermissionClient {
                out_tx: output.clone(),
                pending: Arc::clone(&output.shared.pending_permissions),
                request_counter: Arc::new(AtomicU64::new(0)),
                timeout: Duration::from_secs(60),
                cx: cx.clone(),
            };
            let request = || ToolApprovalRequest {
                tool_call_id: "permission-tool".into(),
                tool_name: "bash".into(),
                arguments: json!({ "command": "echo approved" }),
            };
            let first = client.request_permission("first", request());
            let second = client.request_permission("second", request());
            futures::pin_mut!(first, second);
            futures::future::poll_fn(|cx| {
                assert!(std::future::Future::poll(first.as_mut(), cx).is_pending());
                assert!(std::future::Future::poll(second.as_mut(), cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            let first_frame: Value = serde_json::from_str(&rx.try_recv().unwrap()).unwrap();
            let second_frame: Value = serde_json::from_str(&rx.try_recv().unwrap()).unwrap();
            let follow_up = steering::Input::parse(
                &json!({
                    "prompt": "after this", "_meta": { "steering": { "queue": "followUp" } },
                }),
                Some(json!(10)),
                &Config::default(),
            )
            .unwrap();
            output.enqueue_steering("first", follow_up);
            assert!(rx.try_recv().is_err());
            assert_eq!(client.pending.lock().unwrap().len(), 2);
            output.enqueue_steering(
                "first",
                steering::Input::parse(
                    &json!({ "prompt": "stop that tool and inspect instead" }),
                    Some(json!(11)),
                    &Config::default(),
                )
                .unwrap(),
            );
            let cancelled: Value = serde_json::from_str(&rx.try_recv().unwrap()).unwrap();
            assert_eq!(cancelled["method"], "$/cancel_request");
            assert_eq!(cancelled["params"]["requestId"], first_frame["id"]);
            assert!(matches!(first.await, ToolApprovalDecision::Deny { .. }));
            // The other admission order must also deny: no fresh dialog may
            // appear after steering was queued but before its next boundary.
            assert!(matches!(
                client.request_permission("first", request()).await,
                ToolApprovalDecision::Deny { .. }
            ));
            assert!(rx.try_recv().is_err());
            let allow = |id| json!({
                "jsonrpc": "2.0", "id": id,
                "result": { "outcome": { "outcome": "selected", "optionId": ACP_PERMISSION_ALLOW_ONCE } },
            });
            assert!(!route_permission_response(
                &allow(first_frame["id"].clone()),
                &client.pending,
                &cx,
            ));
            assert!(route_permission_response(
                &allow(second_frame["id"].clone()),
                &client.pending,
                &cx,
            ));
            assert_eq!(second.await, ToolApprovalDecision::Allow);
            drop(first_guard);
            drop(second_guard);
            assert!(client.pending.lock().unwrap().is_empty());
        });
    }

    #[test]
    fn output_drain_waits_for_settlement_and_detects_abandoned_turns() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        runtime.block_on(async {
            let (tx, rx) = std::sync::mpsc::sync_channel(8);
            let output = AcpOutput::new(tx);
            let (abort, signal) = AbortHandle::new();
            let unstarted = output.begin_prompt("unstarted".into(), abort).unwrap();
            drop(unstarted);
            assert!(output.failure_reason().is_none());
            assert!(!signal.is_aborted());

            let (abort, signal) = AbortHandle::new();
            let mut guard = output.begin_prompt("running".into(), abort).unwrap();
            guard.started = true;
            let (reply_tx, mut reply_rx) = oneshot::channel();
            output
                .register_permission(
                    "before-shutdown".into(),
                    "running",
                    json!("before-shutdown"),
                    reply_tx,
                    "permission-before-shutdown".into(),
                )
                .expect("permission admitted before shutdown");
            assert_eq!(rx.try_recv().unwrap(), "permission-before-shutdown");
            let drain = output.finish_prompts();
            futures::pin_mut!(drain);
            futures::future::poll_fn(|cx| {
                assert!(std::future::Future::poll(drain.as_mut(), cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            assert!(signal.is_aborted());
            assert!(output.prompt_is_active("running"));
            let cx = AgentCx::for_current_or_request();
            assert!(reply_rx.recv(&cx).await.is_err());
            let client = AcpPermissionClient {
                out_tx: output.clone(),
                pending: Arc::clone(&output.shared.pending_permissions),
                request_counter: Arc::new(AtomicU64::new(0)),
                timeout: Duration::from_secs(60),
                cx,
            };
            let decision = timeout(
                wall_now(),
                Duration::from_secs(1),
                Box::pin(client.request_permission(
                    "running",
                    ToolApprovalRequest {
                        tool_call_id: "after-shutdown".into(),
                        tool_name: "current_time".into(),
                        arguments: json!({}),
                    },
                )),
            )
            .await
            .expect("shutdown rejects permission without awaiting the editor");
            assert!(matches!(
                decision,
                ToolApprovalDecision::Deny { reason } if reason.contains("shutting down")
            ));
            assert!(client.pending.lock().unwrap().is_empty());
            assert!(rx.try_recv().is_err());
            guard.settled = true;
            drop(guard);
            drain.await.expect("settled prompt drained");
            assert!(output.failure_reason().is_none());

            let (tx, _rx) = std::sync::mpsc::sync_channel(8);
            let output = AcpOutput::new(tx);
            let (abort, _) = AbortHandle::new();
            let mut abandoned = output.begin_prompt("abandoned".into(), abort).unwrap();
            abandoned.started = true;
            drop(abandoned);
            assert_eq!(
                output.failure_reason(),
                Some("ACP prompt task ended before session cleanup completed")
            );
            assert!(output.send("false-success".into()).is_err());
        });
    }

    #[test]
    fn native_prompt_overflow_restores_owner_and_persists_completed_tool_work() {
        for (capacity, overflow) in [(8, true), (64, false)] {
            let ((), frames) = with_non_draining_output(capacity, 0, move |output| {
                let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
                runtime.block_on(async {
                    let root = tempfile::tempdir().unwrap();
                    let (state, provider, stored) =
                        prompt_test_state(root.path(), PromptTestOutcome::ToolThenBurst, false)
                            .await;
                    let (abort, signal) = AbortHandle::new();
                    let mut guard = output
                        .begin_prompt("editor-session".into(), abort)
                        .expect("register native prompt");
                    guard.started = true;
                    let reason = Box::pin(run_prompt(
                        Arc::clone(&state),
                        AcpPrompt::text("editor prompt"),
                        None,
                        signal.clone(),
                        output.clone(),
                        "editor-session".into(),
                        AgentCx::for_current_or_request(),
                    ))
                    .await;
                    guard.settled = true;

                    assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
                    assert_eq!(
                        reason,
                        if overflow {
                            ACP_STOP_REASON_CANCELLED
                        } else {
                            ACP_STOP_REASON_END_TURN
                        }
                    );
                    assert_eq!(signal.is_aborted(), overflow);
                    assert_eq!(output.failure_reason().is_some(), overflow);
                    assert!(state.try_lock().unwrap().agent_session.is_some());

                    let path = stored.try_lock().unwrap().path.clone().unwrap();
                    let reopened = Session::open(path.to_str().unwrap())
                        .await
                        .expect("reopen completed native work");
                    let messages = reopened.to_messages_for_current_path();
                    assert_eq!(
                        messages
                            .iter()
                            .filter(|message| matches!(message, crate::model::Message::User(_)))
                            .count(),
                        1,
                        "accepted input remains in the saved conversation"
                    );
                    assert_eq!(
                        messages
                            .iter()
                            .filter(|message| matches!(
                                message,
                                crate::model::Message::ToolResult(result)
                                    if result.tool_call_id == "clock-before-burst" && !result.is_error
                            ))
                            .count(),
                        1,
                        "the real tool result must survive output cancellation exactly once"
                    );

                    let terminal = json_rpc_ok(json!(7), json!({"stopReason": reason}));
                    assert_eq!(output.send(terminal).is_err(), overflow);
                    drop(guard);
                    output.finish_prompts().await.expect("native owner returned");
                });
            });
            let frames = frames
                .iter()
                .map(|line| serde_json::from_str::<Value>(line).expect("ACP frame"))
                .collect::<Vec<_>>();
            assert!(frames.iter().any(|frame| {
                frame["params"]["update"]["toolCallId"] == "clock-before-burst"
                    && frame["params"]["update"]["status"] == "completed"
            }));
            if overflow {
                assert_eq!(frames.len(), capacity);
                assert!(frames.iter().all(|frame| frame.get("id").is_none()));
            } else {
                let text = frames
                    .iter()
                    .filter(|frame| {
                        frame["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
                    })
                    .map(|frame| {
                        frame["params"]["update"]["content"]["text"]
                            .as_str()
                            .unwrap()
                    })
                    .collect::<String>();
                assert_eq!(text, "reply ".repeat(16));
                assert_eq!(frames.last().unwrap()["id"], 7);
                assert_eq!(frames.last().unwrap()["result"]["stopReason"], "end_turn");
            }
        }
    }

    #[test]
    fn shutdown_signal_waits_for_native_effects_to_persist_with_stdin_open() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        let handle = runtime.handle();
        runtime.block_on(async {
            let root = tempfile::tempdir().unwrap();
            let options = acp_workspace_options(root.path(), handle);
            let (state, provider, stored) =
                prompt_test_state(root.path(), PromptTestOutcome::WriteThenPending, false).await;
            let cx = AgentCx::for_current_or_request();
            let (input_tx, input_rx) = asupersync::channel::mpsc::channel(8);
            let (output_tx, output_rx) = std::sync::mpsc::sync_channel(64);
            let output = AcpOutput::new(output_tx);
            let (abort, signal) = AbortHandle::new();
            let mut owner = output.begin_prompt("editor-session".into(), abort).unwrap();
            let prompt_output = output.clone();
            let prompt_state = Arc::clone(&state);
            let prompt_signal = signal.clone();
            let prompt_cx = cx.clone();
            let mut prompt = Box::pin(async move {
                owner.started = true;
                let reason = Box::pin(run_prompt(
                    prompt_state,
                    AcpPrompt::text("write once, then wait"),
                    None,
                    prompt_signal,
                    prompt_output.clone(),
                    "editor-session".into(),
                    prompt_cx,
                ))
                .await;
                owner.settled = true;
                prompt_output
                    .send(json_rpc_ok(json!(7), json!({"stopReason":reason})))
                    .expect("deliver settled prompt");
                drop(owner);
                reason
            });
            timeout(
                wall_now(),
                Duration::from_secs(5),
                Box::pin(async {
                    while !provider.pending_tool_started.load(Ordering::SeqCst) {
                        assert!(futures::poll!(&mut prompt).is_pending());
                        sleep(wall_now(), Duration::from_millis(5)).await;
                    }
                }),
            )
            .await
            .expect("real write must finish before the second tool waits");
            assert_eq!(
                std::fs::read(root.path().join("shutdown-effect.txt")).unwrap(),
                b"written before shutdown\n"
            );
            // Delay the native turn's actual persistence, not just the prompt
            // guard: a shutdown that merely signals abort must remain pending.
            let saving = OwnedMutexGuard::lock(Arc::clone(&stored), &cx)
                .await
                .unwrap();
            let path = saving.path.clone().unwrap();
            let (shutdown, requested) = AbortHandle::new();
            let mut dispatch = Box::pin(run_with_input(
                options,
                AcpInput::Lines(input_rx),
                output.clone(),
                Some(requested),
            ));
            assert!(futures::poll!(&mut dispatch).is_pending());
            // Keep stdin open and queue another request. Neither EOF nor a
            // second request is allowed to be the reason shutdown progresses.
            input_tx
                .try_send(json!({"jsonrpc":"2.0","id":99,"method":"initialize"}).to_string())
                .unwrap();
            shutdown.abort();
            assert!(futures::poll!(&mut dispatch).is_pending());
            assert!(signal.is_aborted());
            assert!(futures::poll!(&mut prompt).is_pending());
            assert!(output.prompt_is_active("editor-session"));
            assert!(state.try_lock().unwrap().agent_session.is_none());
            assert!(input_tx.try_send("must not dispatch".into()).is_err());
            assert!(futures::poll!(&mut dispatch).is_pending());
            drop(saving);
            let (reason, stopped) = timeout(
                wall_now(),
                Duration::from_secs(5),
                Box::pin(async { futures::join!(prompt, dispatch) }),
            )
            .await
            .expect("shutdown must settle after persistence is released");
            stopped.expect("cooperative shutdown succeeds");
            assert_eq!(reason, ACP_STOP_REASON_CANCELLED);
            assert!(state.try_lock().unwrap().agent_session.is_some());
            assert!(!output.prompt_is_active("editor-session"));
            assert!(output.failure_reason().is_none());
            assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
            let reopened = Session::open(path.to_str().unwrap()).await.unwrap();
            let messages = reopened.to_messages_for_current_path();
            for (id, is_error) in [
                ("write-before-shutdown", false),
                ("pending-during-shutdown", true),
            ] {
                assert_eq!(
                    messages
                        .iter()
                        .filter(|message| matches!(
                            message,
                            crate::model::Message::ToolResult(result)
                                if result.tool_call_id == id && result.is_error == is_error
                        ))
                        .count(),
                    1,
                    "shutdown must persist each admitted tool outcome exactly once"
                );
            }
            let frames = output_rx
                .try_iter()
                .map(|line| serde_json::from_str::<Value>(&line).unwrap())
                .collect::<Vec<_>>();
            assert!(frames.iter().all(|frame| frame["id"] != 99));
            assert_eq!(frames.last().unwrap()["id"], 7);
            assert_eq!(frames.last().unwrap()["result"]["stopReason"], "cancelled");
            drop(input_tx);
        });
    }

    #[test]
    fn pre_requested_shutdown_rejects_buffered_input_without_waiting_for_eof() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        let handle = runtime.handle();
        runtime.block_on(async {
            let root = tempfile::tempdir().unwrap();
            let options = acp_workspace_options(root.path(), handle);
            let (sender, receiver) = asupersync::channel::mpsc::channel(8);
            sender
                .try_send(json!({"jsonrpc":"2.0","id":1,"method":"initialize"}).to_string())
                .unwrap();
            let (tx, rx) = std::sync::mpsc::sync_channel(8);
            let (shutdown, signal) = AbortHandle::new();
            shutdown.abort();
            timeout(
                wall_now(),
                Duration::from_secs(1),
                Box::pin(run_with_input(
                    options,
                    AcpInput::Lines(receiver),
                    AcpOutput::new(tx),
                    Some(signal),
                )),
            )
            .await
            .expect("an idle shutdown must not wait for stdin EOF")
            .expect("shutdown succeeds");
            assert!(rx.try_recv().is_err(), "no buffered request may dispatch");
            assert!(sender.try_send("closed".into()).is_err());
        });
    }

    #[test]
    fn output_failure_wakes_dispatcher_without_another_input_line() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        let handle = runtime.handle();
        runtime.block_on(async {
            let root = tempfile::tempdir().unwrap();
            let auth = AuthStorage::load(root.path().join("auth.json")).unwrap();
            let options = AcpOptions {
                settings_source: None,
                workspace_trust_guard: None,
                config: Config::default(),
                launch: AcpLaunchOptions::default(),
                available_models: Vec::new(),
                model_registry: ModelRegistry::load(&auth, None),
                auth,
                oauth_refresh_failures: Vec::new(),
                runtime_handle: handle,
                session_dir: Some(root.path().into()),
                skills_prompt: None,
            };
            let (_in_tx, in_rx) = asupersync::channel::mpsc::channel(8);
            let (tx, _rx) = std::sync::mpsc::sync_channel(8);
            let output = AcpOutput::new(tx);
            let dispatch = run(options, in_rx, output.clone());
            futures::pin_mut!(dispatch);
            futures::future::poll_fn(|cx| {
                assert!(std::future::Future::poll(dispatch.as_mut(), cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            output.shared.fail("test writer failed");
            let result = timeout(wall_now(), Duration::from_secs(1), dispatch)
                .await
                .expect("writer failure must wake idle dispatch");
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("test writer failed")
            );
        });
    }

    #[test]
    fn healthy_concurrent_output_preserves_burst_order_and_channel_eof() {
        let (tx, rx) = std::sync::mpsc::sync_channel(1024);
        let output = AcpOutput::new(tx);
        let failure = Arc::clone(&output.shared);
        let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel(1);
        let reader = std::thread::spawn(move || {
            for burst in 0..4 {
                for index in 0..512 {
                    assert_eq!(
                        rx.recv_timeout(Duration::from_secs(2)).unwrap(),
                        format!("{burst}:{index}")
                    );
                }
                ack_tx.send(()).unwrap();
            }
            assert_eq!(
                rx.recv_timeout(Duration::from_secs(2)).unwrap(),
                "terminal-response"
            );
            assert!(matches!(
                rx.recv_timeout(Duration::from_secs(2)),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
            ));
        });
        for burst in 0..4 {
            for index in 0..512 {
                output.send(format!("{burst}:{index}")).unwrap();
            }
            ack_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        }
        output.send("terminal-response".into()).unwrap();
        drop(output);
        reader.join().expect("draining reader");
        assert!(failure.state.lock().unwrap().failure.is_none());
    }

    #[test]
    fn stdio_completion_waits_for_real_file_flush_and_preserves_prior_error() {
        struct PausedFile {
            file: std::fs::File,
            entered: Option<std::sync::mpsc::SyncSender<()>>,
            release: std::sync::mpsc::Receiver<()>,
        }

        impl Write for PausedFile {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.file.write(bytes)
            }

            fn flush(&mut self) -> io::Result<()> {
                if let Some(entered) = self.entered.take() {
                    entered.send(()).map_err(io::Error::other)?;
                    self.release
                        .recv_timeout(Duration::from_secs(5))
                        .map_err(io::Error::other)?;
                }
                self.file.flush()
            }
        }

        for prior_error in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("editor-output.jsonl");
            let (tx, rx) = std::sync::mpsc::sync_channel(4);
            let update = json_rpc_notification(
                "session/update",
                json!({
                    "sessionId": "editor-session",
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": { "type": "text", "text": "completed work" },
                    },
                }),
            );
            let terminal = json_rpc_ok(json!(7), json!({ "stopReason": "end_turn" }));
            let expected = format!("{update}\n{terminal}\n");
            tx.send(update).unwrap();
            tx.send(terminal).unwrap();
            drop(tx);

            let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
            let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            let file = PausedFile {
                file: std::fs::File::create(&path).unwrap(),
                entered: Some(entered_tx),
                release: release_rx,
            };
            let writer = std::thread::spawn(move || {
                let mut buffered = io::BufWriter::new(file);
                let result = write_acp_output(rx, &mut buffered);
                let _ = done_tx.send(result);
            });
            entered_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("writer reached the controlled flush");

            let runtime = RuntimeBuilder::current_thread().build().unwrap();
            runtime.block_on(async {
                let result = if prior_error {
                    Err(Error::session("original prompt persistence failure"))
                } else {
                    Ok(())
                };
                let finished = finish_acp_output(result, done_rx, Duration::from_secs(2));
                futures::pin_mut!(finished);
                futures::future::poll_fn(|cx| {
                    assert!(
                        std::future::Future::poll(finished.as_mut(), cx).is_pending(),
                        "stdio completion must wait while its final response is still queued"
                    );
                    std::task::Poll::Ready(())
                })
                .await;
                release_tx.send(()).unwrap();
                let result = finished.await;
                if prior_error {
                    assert!(
                        result
                            .unwrap_err()
                            .to_string()
                            .contains("original prompt persistence failure")
                    );
                } else {
                    result.expect("all queued output flushed");
                }
            });
            writer.join().expect("stdout worker");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), expected);
        }
    }

    #[test]
    fn stdio_completion_reports_real_write_failure_and_missing_writer() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("read-only-output.jsonl");
        std::fs::write(&path, b"").unwrap();
        let mut read_only = std::fs::File::open(&path).unwrap();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        tx.send(json_rpc_ok(json!(1), json!({ "stopReason": "end_turn" })))
            .unwrap();
        drop(tx);
        let written = write_acp_output(rx, &mut read_only);
        assert_eq!(written, Err("ACP stdout write failed"));

        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            done_tx.send(written).unwrap();
            drop(done_tx);
            let error = finish_acp_output(Ok(()), done_rx, Duration::from_secs(1))
                .await
                .unwrap_err();
            assert!(error.to_string().contains("ACP stdout write failed"));

            let (done_tx, done_rx) = std::sync::mpsc::channel();
            drop(done_tx);
            let error = finish_acp_output(Ok(()), done_rx, Duration::from_secs(1))
                .await
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("stdout writer stopped before delivery completed")
            );

            let (done_tx, done_rx) = std::sync::mpsc::channel();
            done_tx.send(Err("ACP stdout flush failed")).unwrap();
            let error = finish_acp_output(
                Err(Error::session("original prompt persistence failure")),
                done_rx,
                Duration::from_secs(1),
            )
            .await
            .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("original prompt persistence failure")
            );
        });
    }

    #[test]
    fn stdio_completion_bounds_a_writer_that_never_finishes() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            let error = finish_acp_output(Ok(()), done_rx, Duration::from_millis(10))
                .await
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("stdout delivery timed out; output is incomplete")
            );
            // Keep the sender alive until after the deadline: this models an
            // OS write that remains blocked, not an already-disconnected writer.
            drop(done_tx);
        });
    }

    #[test]
    fn prompt_errors_are_reported_once_without_private_provider_payloads() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        runtime.block_on(async {
            for outcome in [PromptTestOutcome::OpenError, PromptTestOutcome::StreamError] {
                let root = tempfile::tempdir().unwrap();
                let (state, provider, _) = prompt_test_state(root.path(), outcome, false).await;
                let (_, signal) = AbortHandle::new();
                let (reason, updates) = drive_test_prompt(state, signal).await;
                assert_eq!(reason, ACP_STOP_REASON_ERROR);
                assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
                assert_eq!(
                    updates.len(),
                    1,
                    "stream terminal and result must not duplicate errors"
                );
                let text = prompt_notice_text(&updates[0]);
                assert!(text.contains("HTTP 503"), "{text}");
                assert!(!text.contains("PRIVATE-CREDENTIAL"));
                assert!(!text.contains("PRIVATE-PROMPT"));
            }
        });
    }

    #[test]
    fn acp_plan_guidance_is_temporary_across_success_error_and_cancellation() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        runtime.block_on(async {
            for outcome in [
                PromptTestOutcome::Complete,
                PromptTestOutcome::OpenError,
                PromptTestOutcome::Aborted,
            ] {
                let root = tempfile::tempdir().unwrap();
                let (state, provider, _) = prompt_test_state(root.path(), outcome, false).await;
                let cx = AgentCx::for_current_or_request();
                {
                    let mut state = state.lock(&cx).await.unwrap();
                    let handle = state.agent_session.as_mut().unwrap();
                    handle
                        .session_mut()
                        .agent
                        .set_system_prompt(Some("Original editor prompt".into()));
                    let change = handle.enter_plan_mode(&cx).await.unwrap();
                    assert_eq!(change.persistence, crate::plan::PlanPersistence::Saved);
                    let guide = planning::PromptGuidance::install(handle).unwrap();
                    let changed = format!(
                        "{}\nExtension-owned addition",
                        handle.session().agent.system_prompt().unwrap()
                    );
                    handle.session_mut().agent.set_system_prompt(Some(changed));
                    guide.remove(handle);
                    assert_eq!(
                        handle.session().agent.system_prompt(),
                        Some("Original editor prompt\nExtension-owned addition")
                    );
                }
                let (_, signal) = AbortHandle::new();
                let (reason, _) = drive_test_prompt(Arc::clone(&state), signal).await;
                assert_eq!(
                    reason,
                    if matches!(outcome, PromptTestOutcome::Aborted) {
                        ACP_STOP_REASON_CANCELLED
                    } else {
                        ACP_STOP_REASON_END_TURN
                    }
                );
                assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
                let mut state = state.lock(&cx).await.unwrap();
                let handle = state.agent_session.as_mut().unwrap();
                assert_eq!(
                    handle.session().agent.system_prompt(),
                    Some("Original editor prompt\nExtension-owned addition")
                );
                let change = handle.exit_plan_mode(&cx).await.unwrap();
                assert_eq!(change.mode, crate::plan::PlanMode::Off);
                assert!(planning::PromptGuidance::install(handle).is_none());
                assert_eq!(
                    handle.session().agent.system_prompt(),
                    Some("Original editor prompt\nExtension-owned addition")
                );
            }
        });
    }

    #[test]
    fn acp_plan_launch_flags_survive_cli_projection() {
        use clap::Parser as _;

        let cli = crate::cli::Cli::try_parse_from([
            "pi",
            "--acp",
            "--plan-mode",
            "--plan-yolo",
            "--plan",
            "openai/gpt-5.5:high",
        ])
        .expect("planning launch CLI");
        let round_trip = AcpLaunchOptions::from_cli(&cli)
            .selection_cli()
            .expect("planning launch projection");
        assert!(round_trip.plan_mode);
        assert!(round_trip.plan_yolo);
        assert_eq!(round_trip.plan, cli.plan);
        let defaults = AcpLaunchOptions::default().selection_cli().unwrap();
        assert!(!defaults.plan_mode);
        assert!(!defaults.plan_yolo);
    }

    #[test]
    fn acp_plan_launch_save_failure_fences_the_retained_owner() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        runtime.block_on(async {
            let root = tempfile::tempdir().unwrap();
            let (state, provider, stored) =
                prompt_test_state(root.path(), PromptTestOutcome::Complete, false).await;
            let original = stored.try_lock().unwrap().path.clone();
            stored.try_lock().unwrap().path = Some(root.path().to_path_buf());
            let mut options = selection_options(Config::default(), Vec::new(), runtime.handle());
            options.launch.plan_mode = true;
            options.launch.plan_yolo = true;
            let cx = AgentCx::for_current_or_request();
            {
                let mut guard = OwnedMutexGuard::lock(Arc::clone(&state), &cx)
                    .await
                    .unwrap();
                let error = planning::initialize_launch(&mut guard, &options, &cx)
                    .await
                    .expect_err("an undurable launch must not be admitted");
                assert!(error.is_session_persistence());
                let handle = guard.agent_session.as_ref().unwrap();
                assert_eq!(
                    handle.session().agent.plan_state().mode(),
                    crate::plan::PlanMode::Planning
                );
                assert!(
                    handle
                        .session()
                        .ensure_provider_reentry_allowed()
                        .unwrap_err()
                        .is_session_persistence()
                );
            }
            stored.try_lock().unwrap().path = original;
            let (_, signal) = AbortHandle::new();
            let (reason, _) = drive_test_prompt(state, signal).await;
            assert_eq!(reason, ACP_STOP_REASON_ERROR);
            assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn acp_plan_mode_save_failure_reports_live_state_and_fences_provider_reentry() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        runtime.block_on(async {
            let root = tempfile::tempdir().unwrap();
            let (state, provider, stored) =
                prompt_test_state(root.path(), PromptTestOutcome::Complete, false).await;
            let original = stored.try_lock().unwrap().path.clone();
            stored.try_lock().unwrap().path = Some(root.path().to_path_buf());
            let session_id = "planning-save-failure";
            let sessions = Arc::new(Mutex::new(HashMap::from([(
                session_id.to_string(),
                Arc::clone(&state),
            )])));
            let (sender, receiver) = std::sync::mpsc::sync_channel(16);
            let output = AcpOutput::new(sender);
            let cx = AgentCx::for_current_or_request();
            planning::dispatch(
                &json!({"sessionId": session_id, "modeId": "plan"}),
                json!(81),
                false,
                true,
                &sessions,
                &cx,
                &output,
                &runtime.handle(),
            )
            .await;
            let response = timeout(
                wall_now(),
                Duration::from_secs(10),
                Box::pin(async {
                    loop {
                        if let Ok(line) = receiver.try_recv() {
                            let frame: Value = serde_json::from_str(&line).unwrap();
                            if frame.get("id") == Some(&json!(81)) {
                                break frame;
                            }
                        }
                        sleep(wall_now(), Duration::from_millis(1)).await;
                    }
                }),
            )
            .await
            .expect("mode selection response");
            assert_eq!(response["error"]["code"], INTERNAL_ERROR);
            assert_eq!(response["error"]["data"]["applied"], true);
            assert_eq!(response["error"]["data"]["currentModeId"], "plan");
            assert_eq!(response["error"]["data"]["planPersistence"], "unconfirmed");
            assert!(
                !response
                    .to_string()
                    .contains(&root.path().display().to_string())
            );
            {
                let guard = state.try_lock().unwrap();
                let handle = guard.agent_session.as_ref().unwrap();
                assert_eq!(
                    handle.session().agent.plan_state().mode(),
                    crate::plan::PlanMode::Planning
                );
                assert!(
                    handle
                        .session()
                        .ensure_provider_reentry_allowed()
                        .unwrap_err()
                        .is_session_persistence()
                );
            }
            assert!(
                !output.session_is_busy(session_id),
                "failure retires the mode reservation"
            );
            stored.try_lock().unwrap().path = original;
            let (_, signal) = AbortHandle::new();
            let (reason, updates) = drive_test_prompt(state, signal).await;
            assert_eq!(reason, ACP_STOP_REASON_ERROR);
            assert!(prompt_notice_text(&updates[0]).contains("Session persistence failed"));
            assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn prompt_save_failure_and_quarantine_are_visible_before_returning_to_the_editor() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        runtime.block_on(async {
            for after_provider in [false, true] {
                let root = tempfile::tempdir().unwrap();
                let (state, provider, stored) =
                    prompt_test_state(root.path(), PromptTestOutcome::Complete, after_provider)
                        .await;
                let original = stored.try_lock().unwrap().path.clone();
                if !after_provider {
                    stored.try_lock().unwrap().path = Some(root.path().to_path_buf());
                }
                let (_, signal) = AbortHandle::new();
                let (reason, updates) = drive_test_prompt(Arc::clone(&state), signal).await;
                assert_eq!(reason, ACP_STOP_REASON_ERROR);
                assert_eq!(updates.len(), if after_provider { 2 } else { 1 });
                let text = prompt_notice_text(updates.last().unwrap());
                assert!(text.contains("Session persistence failed"), "{text}");
                assert!(text.contains("resume the saved session"));
                assert!(!text.contains(&root.path().display().to_string()));

                stored.try_lock().unwrap().path = original;
                let (_, signal) = AbortHandle::new();
                let (reason, updates) = drive_test_prompt(state, signal).await;
                assert_eq!(reason, ACP_STOP_REASON_ERROR);
                assert_eq!(
                    updates.len(),
                    1,
                    "rejected admission still needs a visible error"
                );
                assert!(prompt_notice_text(&updates[0]).contains("Session persistence failed"));
                assert_eq!(
                    provider.calls.load(Ordering::SeqCst),
                    usize::from(after_provider)
                );
            }
        });
    }

    #[test]
    fn prompt_preflight_errors_do_not_expose_raw_error_context() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        runtime.block_on(async {
            let root = tempfile::tempdir().unwrap();
            let (state, provider, stored) =
                prompt_test_state(root.path(), PromptTestOutcome::Complete, false).await;
            stored.try_lock().unwrap().header.provider =
                Some("PRIVATE-UNRESOLVED-PROVIDER".to_string());
            let (_, signal) = AbortHandle::new();
            let (reason, updates) = drive_test_prompt(state, signal).await;
            assert_eq!(reason, ACP_STOP_REASON_ERROR);
            assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
            assert_eq!(updates.len(), 1);
            let text = prompt_notice_text(&updates[0]);
            assert!(text.contains("Validation failed"));
            assert!(!text.contains("PRIVATE-UNRESOLVED-PROVIDER"));
        });
    }

    #[test]
    fn prompt_cancellation_retains_cancelled_without_an_error_notice() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        runtime.block_on(async {
            for outcome in [PromptTestOutcome::Aborted, PromptTestOutcome::StreamAborted] {
                let root = tempfile::tempdir().unwrap();
                let (state, provider, _) = prompt_test_state(root.path(), outcome, false).await;
                let (_, signal) = AbortHandle::new();
                let (reason, updates) = drive_test_prompt(Arc::clone(&state), signal).await;
                assert_eq!(reason, ACP_STOP_REASON_CANCELLED);
                assert!(updates.is_empty());
                assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
                assert!(state.try_lock().unwrap().agent_session.is_some());

                let (abort, signal) = AbortHandle::new();
                abort.abort();
                let (reason, updates) = drive_test_prompt(state, signal).await;
                assert_eq!(reason, ACP_STOP_REASON_CANCELLED);
                assert!(updates.is_empty());
                assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
            }
        });
    }

    #[test]
    fn acp_offers_the_cli_default_tools_without_host_coupled_ones() {
        let cli = AcpLaunchOptions::default()
            .selection_cli()
            .expect("neutral ACP CLI");
        let tools = acp_enabled_tools(&cli, &Config::default(), false);
        for expected in [
            "read",
            "bash",
            "edit",
            "hashline_edit",
            "ast_grep",
            "web_search",
            "todo",
        ] {
            assert!(
                tools.iter().any(|t| t == expected),
                "{expected} in {tools:?}"
            );
        }
        for host_only in ["ask", "submit_plan"] {
            assert!(
                !tools.iter().any(|t| t == host_only),
                "{host_only} in {tools:?}"
            );
        }
    }

    #[test]
    fn acp_launch_preserves_optional_tool_settings_and_explicit_selection() {
        use clap::Parser as _;

        const OPTIONAL: [&str; 4] = ["eval", "github", "security_scan", "subagent"];
        let config: Config = serde_json::from_value(json!({
            "tools": {
                "enableEval": true,
                "enableGithub": true,
                "enableSecurityScan": true,
                "enableSubagent": true
            }
        }))
        .expect("optional tool settings");
        let defaults = crate::xdev::default_enabled_tools().join(",");
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        let root = tempfile::tempdir().expect("ACP workspace");
        for (args, expected, no_builtins) in [
            (vec!["pi", "--acp"], true, false),
            (vec!["pi", "--acp", "--tools", "read"], false, false),
            (
                vec!["pi", "--acp", "--tools", defaults.as_str()],
                false,
                false,
            ),
            (vec!["pi", "--acp", "--tools", ""], false, true),
            (vec!["pi", "--acp", "--tools", " , "], false, true),
            (vec!["pi", "--acp", "--no-tools"], false, true),
        ] {
            let cli = crate::cli::Cli::try_parse_from(args).expect("ACP launch CLI");
            let mut options = selection_options(
                config.clone(),
                vec![ready_selection_model("openai", "gpt-4o")],
                runtime.handle(),
            );
            options.launch = AcpLaunchOptions::from_cli(&cli);
            assert_eq!(options.launch.tools, cli.tools);
            options.launch.provider = Some("openai".to_string());
            options.launch.model = Some("gpt-4o".to_string());
            options.launch.api_key = Some("acp-optional-tools-key".to_string());
            options.launch.no_context_files = true;
            let (session, save_enabled) = new_acp_session(None, &config, root.path());
            let (_, state) = build_acp_session(
                session,
                save_enabled,
                root.path().to_path_buf(),
                &options,
                None,
            )
            .expect("build editor session");
            let handle = state.agent_session.as_ref().expect("editor agent session");
            for name in OPTIONAL {
                assert_eq!(handle.has_tool(name), expected, "{name}");
            }
            assert_eq!(
                handle.has_tool("todo"),
                acp_enabled_tools(&cli, &config, false)
                    .iter()
                    .any(|name| name == "todo"),
                "native task registration follows the selected tools",
            );
            for name in ["ask", "submit_plan"] {
                assert!(!handle.has_tool(name), "ACP host-only tool {name}");
            }
            if no_builtins {
                assert!(
                    handle
                        .session()
                        .agent
                        .shared_tools()
                        .snapshot()
                        .tools()
                        .is_empty()
                );
            }
        }
    }

    #[test]
    fn acp_default_tools_restricts_the_editor_registry() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        let root = tempfile::tempdir().expect("ACP workspace");
        for names in [vec!["read", "todo", "ask", "submit_plan"], Vec::new()] {
            let config: Config = serde_json::from_value(json!({
                "defaultTools": names,
                "tools": {
                    "enableEval": true,
                    "enableGithub": true,
                    "enableSecurityScan": true,
                    "enableSubagent": true
                },
                "browser": { "enableBrowser": true },
                "computer": { "enableComputer": true },
                "media": { "enableMedia": true },
                "memory": { "backend": "local" }
            }))
            .expect("configured editor tools");
            let mut options = selection_options(
                config.clone(),
                vec![ready_selection_model("openai", "gpt-4o")],
                runtime.handle(),
            );
            options.launch.provider = Some("openai".to_string());
            options.launch.model = Some("gpt-4o".to_string());
            options.launch.api_key = Some("acp-default-tools-key".to_string());
            options.launch.no_context_files = true;
            let (session, save_enabled) = new_acp_session(None, &config, root.path());
            let (_, state) = build_acp_session(
                session,
                save_enabled,
                root.path().to_path_buf(),
                &options,
                None,
            )
            .expect("build editor session with configured tools");
            let handle = state.agent_session.as_ref().expect("editor agent session");
            assert_eq!(handle.has_tool("read"), !names.is_empty());
            assert_eq!(handle.has_tool("todo"), !names.is_empty());
            for excluded in [
                "ask",
                "submit_plan",
                "bash",
                "write",
                "eval",
                "github",
                "security_scan",
                "subagent",
                "browser",
                "computer",
                "inspect_image",
                "generate_image",
                "tts",
                "manage_skill",
                "retain",
                "recall",
            ] {
                assert!(!handle.has_tool(excluded), "unexpected tool {excluded}");
            }
            if names.is_empty() {
                let registry = handle.session().agent.shared_tools().snapshot();
                assert!(registry.tools().is_empty());
                assert!(registry.discoverable_index().is_empty());
            }
        }
    }

    #[test]
    fn acp_builtin_ceiling_requires_explicit_selection() {
        let mut launch = AcpLaunchOptions {
            no_implicit_tools: true,
            ..AcpLaunchOptions::default()
        };
        let error = launch
            .selection_cli()
            .expect_err("missing explicit selection must be rejected")
            .to_string();
        assert!(
            error.contains("no_implicit_tools requires an explicit tools selection or no_tools"),
            "{error}"
        );
        launch.no_tools = true;
        let cli = launch.selection_cli().expect("explicit disable-all policy");
        assert!(cli.no_implicit_tools);
        assert!(cli.builtin_tools_disabled(&Config::default()));
    }

    #[test]
    fn acp_sessions_keep_the_native_builtin_ceiling_after_launch_projection() {
        use clap::Parser as _;

        let config: Config = serde_json::from_value(json!({
            "tools": {
                "enableEval": true,
                "enableGithub": true,
                "enableSecurityScan": true,
                "enableSubagent": true
            },
            "browser": { "enableBrowser": true },
            "computer": { "enableComputer": true },
            "media": {
                "enableInspectImage": true,
                "enableReadMedia": true,
                "enableGenerateImage": true,
                "enableTts": true
            }
        }))
        .expect("automatic tool settings");
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        let cases: &[&[&str]] = &[&["read", "grep"], &["read", "browser"], &[]];
        for &selected in cases {
            let root = tempfile::tempdir().expect("ACP workspace");
            let selected_arg = selected.join(",");
            let cli = crate::cli::Cli::try_parse_from([
                "pi",
                "--acp",
                "--no-implicit-tools",
                "--tools",
                selected_arg.as_str(),
            ])
            .expect("restricted ACP launch CLI");
            let mut options = selection_options(
                config.clone(),
                vec![ready_selection_model("openai", "gpt-4o")],
                runtime.handle(),
            );
            options.launch = AcpLaunchOptions::from_cli(&cli);
            options.launch.provider = Some("openai".to_string());
            options.launch.model = Some("gpt-4o".to_string());
            options.launch.api_key = Some("acp-ceiling-fixture-key".to_string());
            options.launch.no_context_files = true;
            let (session, save_enabled) = new_acp_session(None, &config, root.path());
            let (_, state) = build_acp_session(
                session,
                save_enabled,
                root.path().to_path_buf(),
                &options,
                None,
            )
            .expect("build editor session");
            let handle = state.agent_session.as_ref().expect("editor agent session");
            let registry = handle.session().agent.shared_tools().snapshot();
            for name in selected {
                assert!(registry.get(name).is_some(), "explicit {name}");
            }
            assert!(
                registry
                    .tools()
                    .iter()
                    .all(|tool| { selected.contains(&tool.name()) || tool.name() == "xdev" })
            );
            let discoverable = registry.discoverable_index();
            assert!(
                discoverable
                    .iter()
                    .all(|(name, _)| { selected.contains(&name.as_str()) })
            );
            assert_eq!(registry.get("xdev").is_some(), !discoverable.is_empty());
        }
    }

    fn write_acp_settings(path: &std::path::Path, value: Value) {
        std::fs::create_dir_all(path.parent().expect("settings parent")).unwrap();
        std::fs::write(path, value.to_string()).unwrap();
    }

    fn trust_acp_settings(cwd: &std::path::Path, global_dir: &std::path::Path) {
        let surface = crate::workspace_trust::WorkspaceTrustSurface::scan(cwd)
            .unwrap()
            .expect("workspace settings surface");
        let mut store = crate::workspace_trust::WorkspaceTrustStore::load(
            &global_dir.join(crate::workspace_trust::TRUST_STORE_FILE),
        );
        store
            .record(
                &crate::workspace_trust::workspace_key(cwd),
                &surface.digest,
                crate::workspace_trust::TrustDecision::Trusted,
            )
            .unwrap();
    }

    fn acp_workspace_options(root: &std::path::Path, runtime: RuntimeHandle) -> AcpOptions {
        let launch_cwd = root.join("launch");
        let global_dir = root.join("global");
        std::fs::create_dir_all(&launch_cwd).unwrap();
        std::fs::create_dir_all(&global_dir).unwrap();
        let config: Config = serde_json::from_value(json!({
            "tools": {
                "enableEval": true,
                "enableGithub": true,
                "enableSecurityScan": true,
                "enableSubagent": true
            },
            "media": { "maxBytes": 99 }
        }))
        .unwrap();
        let mut options = selection_options(
            config,
            vec![ready_selection_model("openai", "gpt-4o")],
            runtime,
        );
        options.settings_source = Some(AcpSettingsSource {
            global_dir,
            config_override: None,
            workspace_trust_env: None,
            launch_cwd,
        });
        options.launch.provider = Some("openai".into());
        options.launch.model = Some("gpt-4o".into());
        options.launch.api_key = Some("acp-workspace-fixture-key".into());
        options.launch.no_context_files = true;
        options.launch.system_prompt = Some("ACP workspace settings fixture".into());
        options.skills_prompt = Some("launch-workspace-skill-marker".into());
        options
    }

    fn write_acp_skill(path: &std::path::Path, name: &str) {
        std::fs::create_dir_all(path.parent().expect("skill parent")).unwrap();
        std::fs::write(
            path,
            format!(
                "---\nname: {name}\ndescription: ACP workspace skill fixture\n---\nInstructions\n"
            ),
        )
        .unwrap();
    }

    fn acp_skill_prompt(state: &AcpSessionState) -> String {
        state
            .agent_session
            .as_ref()
            .expect("ACP session")
            .session()
            .agent
            .system_prompt()
            .unwrap_or_default()
            .to_string()
    }

    #[test]
    fn acp_boot_loads_the_target_workspace_skills_with_trust_and_launch_controls() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        let root = tempfile::tempdir().unwrap();
        let mut options = acp_workspace_options(root.path(), runtime.handle());
        options.launch.no_extensions = true;
        let source = options.settings_source.clone().unwrap();
        let cwd = root.path().join("target");
        write_acp_settings(&cwd.join(".pi/settings.json"), json!({}));
        let params = json!({"cwd": cwd, "mcpServers": []});
        write_acp_skill(
            &source.global_dir.join("skills/acp-global/SKILL.md"),
            "acp-global",
        );
        write_acp_skill(
            &source.launch_cwd.join(".agents/skills/acp-launch/SKILL.md"),
            "acp-launch",
        );
        write_acp_skill(
            &cwd.join(".agents/skills/acp-target/SKILL.md"),
            "acp-target",
        );

        let boot = |options: &AcpOptions| {
            let (_, mut state) = handle_session_new(&params, options, None).unwrap();
            runtime
                .block_on(boot_acp_extensions(&mut state, options))
                .unwrap();
            state
        };
        let denied = acp_skill_prompt(&boot(&options));
        assert!(denied.contains("<name>acp-global</name>"));
        assert!(!denied.contains("<name>acp-target</name>"));
        assert!(!denied.contains("<name>acp-launch</name>"));
        assert!(!denied.contains("launch-workspace-skill-marker"));

        trust_acp_settings(&cwd, &source.global_dir);
        let admitted = acp_skill_prompt(&boot(&options));
        assert!(admitted.contains("<name>acp-global</name>"));
        assert!(admitted.contains("<name>acp-target</name>"));
        assert!(!admitted.contains("<name>acp-launch</name>"));

        let mut disabled = options.clone();
        disabled.launch.no_skills = true;
        let prompt = acp_skill_prompt(&boot(&disabled));
        assert!(!prompt.contains("<available_skills>"));
        assert!(!prompt.contains("launch-workspace-skill-marker"));

        write_acp_skill(
            &source.launch_cwd.join("explicit/SKILL.md"),
            "acp-explicit-launch",
        );
        write_acp_skill(&cwd.join("explicit/SKILL.md"), "acp-explicit-target");
        disabled.launch.skills = vec!["explicit/SKILL.md".to_string()];
        let prompt = acp_skill_prompt(&boot(&disabled));
        assert!(prompt.contains("<name>acp-explicit-launch</name>"));
        assert!(!prompt.contains("<name>acp-explicit-target</name>"));
        assert!(!prompt.contains("<name>acp-target</name>"));

        let mut without_read = options.clone();
        without_read.launch.tools = Some("write".into());
        assert!(!acp_skill_prompt(&boot(&without_read)).contains("<available_skills>"));

        write_acp_skill(
            &cwd.join("missing-at-launch/SKILL.md"),
            "acp-target-impostor",
        );
        disabled.launch.skills = vec!["missing-at-launch/SKILL.md".to_string()];
        let (_, mut missing) = handle_session_new(&params, &disabled, None).unwrap();
        assert!(
            runtime
                .block_on(boot_acp_extensions(&mut missing, &disabled))
                .is_err(),
            "a target file must not replace a missing launch-relative skill"
        );

        std::fs::write(cwd.join("plugin.ts"), "export default function () {}").unwrap();
        for source_name in ["./plugin.ts", "plugin.ts"] {
            let mut extension_options = options.clone();
            extension_options.launch.no_skills = true;
            extension_options.launch.extensions = vec![source_name.into()];
            let (_, mut missing) = handle_session_new(&params, &extension_options, None).unwrap();
            assert!(
                runtime
                    .block_on(boot_acp_extensions(&mut missing, &extension_options))
                    .is_err(),
                "{source_name} must remain anchored to its launch workspace"
            );
            assert!(
                missing
                    .agent_session
                    .as_ref()
                    .unwrap()
                    .extension_manager()
                    .is_none()
            );
        }
    }

    #[test]
    fn acp_skill_loading_preserves_captured_config_and_programmatic_catalogs() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        let root = tempfile::tempdir().unwrap();
        let mut options = acp_workspace_options(root.path(), runtime.handle());
        options.launch.no_extensions = true;
        let source = options.settings_source.as_mut().unwrap();
        source.config_override = Some(PathBuf::from("selected-settings.json"));
        let source = source.clone();
        let cwd = root.path().join("target");
        write_acp_settings(&cwd.join(".pi/settings.json"), json!({}));
        let selected = source.global_dir.join("selected-catalog/SKILL.md");
        write_acp_skill(&selected, "acp-selected-catalog");
        write_acp_skill(
            &source.global_dir.join("ambient-catalog/SKILL.md"),
            "acp-ambient-catalog",
        );
        write_acp_skill(
            &cwd.join(".agents/skills/acp-target/SKILL.md"),
            "acp-target",
        );
        write_acp_settings(
            &source.global_dir.join("settings.json"),
            json!({"skills": ["ambient-catalog"]}),
        );
        write_acp_settings(
            &source.launch_cwd.join("selected-settings.json"),
            json!({"skills": ["selected-catalog"]}),
        );
        write_acp_settings(
            &cwd.join("selected-settings.json"),
            json!({"skills": ["ambient-catalog"]}),
        );
        trust_acp_settings(&cwd, &source.global_dir);
        let params = json!({"cwd": cwd, "mcpServers": []});

        let (_, mut state) = handle_session_new(&params, &options, None).unwrap();
        runtime
            .block_on(boot_acp_extensions(&mut state, &options))
            .unwrap();
        let prompt = acp_skill_prompt(&state);
        assert!(prompt.contains("<name>acp-selected-catalog</name>"));
        assert!(!prompt.contains("<name>acp-ambient-catalog</name>"));
        assert!(!prompt.contains("<name>acp-target</name>"));

        let mut supplied = options.clone();
        supplied.settings_source = None;
        supplied.workspace_trust_guard = None;
        supplied.skills_prompt = Some("programmatic-host-catalog".into());
        supplied.launch.no_skills = true;
        let (_, mut state) = handle_session_new(&params, &supplied, None).unwrap();
        runtime
            .block_on(boot_acp_extensions(&mut state, &supplied))
            .unwrap();
        assert!(acp_skill_prompt(&state).contains("programmatic-host-catalog"));

        supplied.launch.skills = vec![selected.to_string_lossy().into_owned()];
        let (_, mut state) = handle_session_new(&params, &supplied, None).unwrap();
        runtime
            .block_on(boot_acp_extensions(&mut state, &supplied))
            .unwrap();
        let prompt = acp_skill_prompt(&state);
        assert!(prompt.contains("programmatic-host-catalog"));
        assert!(prompt.contains("<name>acp-selected-catalog</name>"));
        assert!(!prompt.contains("<name>acp-ambient-catalog</name>"));
        assert!(!prompt.contains("<name>acp-target</name>"));

        let mut cli = AcpLaunchOptions::default().selection_cli().unwrap();
        cli.no_skills = true;
        cli.skill = vec!["relative/SKILL.md".into()];
        let round_trip = AcpLaunchOptions::from_cli(&cli).selection_cli().unwrap();
        assert!(round_trip.no_skills);
        assert_eq!(round_trip.skill, cli.skill);
    }

    fn assert_acp_optional_tools(state: &AcpSessionState, expected: &[&str]) {
        let handle = state.agent_session.as_ref().expect("constructed agent");
        for name in ["eval", "github", "security_scan", "subagent"] {
            assert_eq!(handle.has_tool(name), expected.contains(&name), "{name}");
        }
    }

    #[test]
    fn acp_subagent_discovery_retains_each_workspace_admission() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        let root = tempfile::tempdir().expect("tempdir");
        let options = acp_workspace_options(root.path(), runtime.handle());
        let source = options
            .settings_source
            .as_ref()
            .expect("settings provenance");
        write_acp_settings(
            &source.global_dir.join("settings.json"),
            json!({"tools": {"enableSubagent": true}}),
        );
        let cwd = root.path().join("target");
        let agents = cwd.join(".pi/agents");
        std::fs::create_dir_all(&agents).expect("project agents directory");
        let definition = "---\nname: acp-project-probe\ndescription: Discovery sentinel\ntools: bash,eval\n---\nProject instructions\n";
        for name in ["first.md", "second.md"] {
            std::fs::write(agents.join(name), definition).expect("duplicate project role");
        }
        let params = json!({"cwd": cwd, "mcpServers": []});
        let probe = |state: &AcpSessionState| {
            let handle = state.agent_session.as_ref().expect("constructed agent");
            let tools = handle.session().agent.shared_tools().snapshot();
            runtime.block_on(
                tools
                    .get("subagent")
                    .expect("global subagent opt-in")
                    .execute(
                        "acp-agent-trust-probe",
                        json!({
                            "agent": "missing-acp-trust-probe",
                            "task": "inspect discovery only"
                        }),
                        None,
                    ),
            )
        };

        let (_, denied) = handle_session_new(&params, &options, None).expect("untrusted workspace");
        let result = probe(&denied).expect("denied project profiles remain unparsed");
        assert_eq!(
            result.details.expect("unknown-agent details")["results"][0]["error"],
            "Unknown agent: missing-acp-trust-probe"
        );

        trust_acp_settings(&cwd, &source.global_dir);
        let (_, admitted) = handle_session_new(&params, &options, None).expect("trusted workspace");
        let error = probe(&admitted).expect_err("trusted duplicates are parsed");
        assert!(error.to_string().contains("PI_AGENT_DEFINITION_DUPLICATE"));
        std::fs::write(agents.join("first.md"), format!("{definition}Changed\n"))
            .expect("mutate admitted project role");
        let error = probe(&admitted).expect_err("retained session must recheck its admission");
        assert!(
            error
                .to_string()
                .contains("PI_WORKSPACE_TRUST_RESTART_REQUIRED")
        );
        let (_, changed) =
            handle_session_new(&params, &options, None).expect("new denied snapshot");
        assert!(
            probe(&changed)
                .expect("changed project is excluded")
                .is_error
        );

        let mut supplied = options.clone();
        supplied.settings_source = None;
        supplied.workspace_trust_guard = None;
        let (_, supplied) =
            handle_session_new(&params, &supplied, None).expect("programmatic host");
        let result = probe(&supplied).expect("a supplied config does not grant project profiles");
        assert_eq!(
            result.details.expect("unknown-agent details")["results"][0]["error"],
            "Unknown agent: missing-acp-trust-probe"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn acp_new_sessions_admit_only_the_requested_workspace_snapshot() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        let root = tempfile::tempdir().unwrap();
        let options = acp_workspace_options(root.path(), runtime.handle());
        let source = options.settings_source.as_ref().unwrap();
        write_acp_settings(
            &source.global_dir.join("settings.json"),
            json!({ "media": { "maxBytes": 2 } }),
        );
        write_acp_settings(
            &source.launch_cwd.join(".pi/settings.json"),
            serde_json::to_value(&options.config).unwrap(),
        );
        trust_acp_settings(&source.launch_cwd, &source.global_dir);
        assert!(
            options
                .for_workspace(&source.launch_cwd)
                .unwrap()
                .skills_prompt
                .is_some()
        );
        let cwd = root.path().join("target");
        let params = json!({ "cwd": cwd, "mcpServers": [] });
        let audio = json!({ "type": "audio", "mimeType": "audio/wav", "data": "AQID" });
        let steering_params = json!({ "prompt": [audio] });
        for (name, setting) in [
            ("eval", "enableEval"),
            ("github", "enableGithub"),
            ("security_scan", "enableSecurityScan"),
            ("subagent", "enableSubagent"),
        ] {
            let mut project = json!({
                "trustAllWorkspaces": true,
                "tools": { (setting): true },
                "media": { "maxBytes": 3 }
            });
            write_acp_settings(&cwd.join(".pi/settings.json"), project.clone());
            let (_, untrusted) = handle_session_new(&params, &options, None).unwrap();
            assert_acp_optional_tools(&untrusted, &[]);
            assert_eq!(untrusted.global_dir, source.global_dir);
            assert!(
                content::extract_prompt_content(std::slice::from_ref(&audio), &untrusted.config)
                    .is_err()
            );
            assert!(
                steering::Input::parse(&steering_params, Some(json!(7)), &untrusted.config)
                    .is_err()
            );
            assert!(options.for_workspace(&cwd).unwrap().skills_prompt.is_none());

            trust_acp_settings(&cwd, &source.global_dir);
            let (_, trusted) = handle_session_new(&params, &options, None).unwrap();
            assert_acp_optional_tools(&trusted, &[name]);
            assert!(
                content::extract_prompt_content(std::slice::from_ref(&audio), &trusted.config)
                    .is_ok()
            );
            assert!(
                steering::Input::parse(&steering_params, Some(json!(8)), &trusted.config).is_ok()
            );
            assert!(options.for_workspace(&cwd).unwrap().skills_prompt.is_none());

            project["tools"][setting] = json!(false);
            write_acp_settings(&cwd.join(".pi/settings.json"), project);
            let (_, changed) = handle_session_new(&params, &options, None).unwrap();
            assert_acp_optional_tools(&changed, &[]);
            assert!(
                content::extract_prompt_content(std::slice::from_ref(&audio), &changed.config)
                    .is_err()
            );
            // An already admitted session retains its exact input/tool policy.
            assert_acp_optional_tools(&trusted, &[name]);
            assert!(
                content::extract_prompt_content(std::slice::from_ref(&audio), &trusted.config)
                    .is_ok()
            );
        }
    }

    #[test]
    fn acp_operator_config_path_and_tool_controls_keep_their_authority() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        let root = tempfile::tempdir().unwrap();
        let mut options = acp_workspace_options(root.path(), runtime.handle());
        let cwd = root.path().join("target");
        let source = options.settings_source.as_ref().unwrap().clone();
        write_acp_settings(
            &source.global_dir.join("settings.json"),
            serde_json::to_value(&options.config).unwrap(),
        );
        write_acp_settings(
            &cwd.join(".pi/settings.json"),
            serde_json::to_value(&options.config).unwrap(),
        );
        trust_acp_settings(&cwd, &source.global_dir);
        let params = json!({ "cwd": cwd, "mcpServers": [] });
        options.launch.tools = Some("read".into());
        let (_, restricted) = handle_session_new(&params, &options, None).unwrap();
        assert_acp_optional_tools(&restricted, &[]);
        assert!(restricted.agent_session.as_ref().unwrap().has_tool("read"));
        options.launch.no_tools = true;
        let (_, disabled) = handle_session_new(&params, &options, None).unwrap();
        assert!(
            disabled
                .agent_session
                .as_ref()
                .unwrap()
                .session()
                .agent
                .shared_tools()
                .snapshot()
                .tools()
                .is_empty()
        );
        options.launch.no_tools = false;
        options.launch.tools = None;

        // The operator's relative path stays anchored at launch, even when
        // another workspace supplies a different file with the same name.
        write_acp_settings(
            &source.launch_cwd.join("operator.json"),
            json!({ "tools": { "enableGithub": true } }),
        );
        write_acp_settings(
            &cwd.join("operator.json"),
            json!({ "tools": { "enableSubagent": true } }),
        );
        let captured = options.settings_source.as_mut().unwrap();
        captured.config_override = Some(PathBuf::from("operator.json"));
        captured.workspace_trust_env = Some("untrusted".into());
        let (_, overridden) = handle_session_new(&params, &options, None).unwrap();
        assert_acp_optional_tools(&overridden, &["github"]);
        assert_eq!(overridden.global_dir, source.global_dir);
        assert!(options.for_workspace(&cwd).unwrap().skills_prompt.is_none());

        // Programmatic hosts without filesystem provenance still own their
        // supplied configuration and resource block.
        options.settings_source = None;
        let (_, supplied) = handle_session_new(&params, &options, None).unwrap();
        assert_acp_optional_tools(&supplied, &["eval", "github", "security_scan", "subagent"]);
        assert!(options.for_workspace(&cwd).unwrap().skills_prompt.is_some());
    }

    #[test]
    fn acp_workspace_loading_preserves_native_child_recovery_ownership() {
        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        let root = tempfile::tempdir().unwrap();
        let mut options = acp_workspace_options(root.path(), runtime.handle());
        let cwd = root.path().join("target");
        std::fs::create_dir_all(&cwd).unwrap();
        let policy: crate::failover::ChildFallbackPolicy = json!({
            "role": "smol",
            "retry": { "fallbackChains": { "smol": ["openai/parent-fallback"] } },
            "disabled_providers": ["blocked-by-parent"]
        })
        .to_string()
        .parse()
        .unwrap();
        options.launch.subagent_fallback_policy = Some(policy);
        let ambient = HashMap::from([(
            "default".to_string(),
            vec!["openai/ambient-fallback".to_string()],
        )]);
        let params = json!({ "cwd": cwd, "mcpServers": [] });
        for filesystem_source in [true, false] {
            if !filesystem_source {
                options.settings_source = None;
            }
            let (_, state) = handle_session_new(&params, &options, None).unwrap();
            assert!(
                state
                    .config
                    .disabled_providers
                    .as_ref()
                    .unwrap()
                    .iter()
                    .any(|provider| provider == "blocked-by-parent")
            );
            let chain = state
                .agent_session
                .as_ref()
                .unwrap()
                .session()
                .resolve_fallback_chain(
                    &ambient,
                    "openai",
                    "gpt-4o",
                    options.model_registry.models(),
                )
                .expect("parent-owned role chain");
            assert_eq!(chain.entries, vec!["openai/parent-fallback"]);
        }
    }

    /// ACP sessions get pi's real system prompt (full tool guidance, every
    /// context file) plus the editor note, not the old hand-written one.
    #[test]
    fn acp_system_prompt_is_pi_prompt_with_context_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("CLAUDE.md"), "acp-claude-md-marker").expect("write");
        let global = tempfile::tempdir().expect("captured global directory");
        std::fs::write(
            global.path().join("AGENTS.md"),
            "acp-captured-global-marker",
        )
        .expect("write global instructions");
        let tools = ["read", "bash", "edit", "write", "grep", "find", "ls"];
        let cli = AcpLaunchOptions::default()
            .selection_cli()
            .expect("neutral ACP CLI");
        let prompt = build_acp_system_prompt(
            &cli,
            dir.path(),
            global.path(),
            &tools,
            &Config::default(),
            Some("\n\n<available_skills>acp-skill-marker</available_skills>"),
        )
        .expect("ACP system prompt");
        assert!(prompt.contains("acp-skill-marker"), "skills are listed");
        assert!(
            prompt.contains("Make surgical edits to files (find exact text and replace)"),
            "pi's own tool guidance: {prompt}"
        );
        assert!(prompt.contains("via ACP (Agent Client Protocol)"));
        // Context files are skipped in PI_TEST_MODE by design.
        if std::env::var_os("PI_TEST_MODE").is_none() {
            assert!(prompt.contains("acp-claude-md-marker"), "CLAUDE.md is read");
            assert!(
                prompt.contains("acp-captured-global-marker"),
                "global instructions use the captured directory"
            );
        }
    }

    #[test]
    fn new_acp_session_in_memory_without_session_dir() {
        // No --session-dir → existing behavior: in-memory, persistence disabled.
        let (session, save_enabled) =
            new_acp_session(None, &Config::default(), std::path::Path::new("/tmp/proj"));
        assert!(
            !save_enabled,
            "ACP without --session-dir must keep persistence disabled"
        );
        assert!(
            session.session_dir.is_none(),
            "no session dir should be set: {:?}",
            session.session_dir
        );
        assert_eq!(session.header.cwd, "/tmp/proj");
    }

    #[test]
    fn new_acp_session_persists_with_session_dir() {
        // --session-dir set → session persists there and autosave is enabled (#102).
        let dir = PathBuf::from("/tmp/acp-sessions");
        let (session, save_enabled) = new_acp_session(
            Some(&dir),
            &Config::default(),
            std::path::Path::new("/tmp/proj"),
        );
        assert!(
            save_enabled,
            "ACP with --session-dir must enable persistence (#102)"
        );
        assert_eq!(
            session.session_dir.as_deref(),
            Some(dir.as_path()),
            "session must persist to the provided --session-dir"
        );
        assert_eq!(session.header.cwd, "/tmp/proj");
    }

    fn test_model_entry(provider: &str, id: &str) -> ModelEntry {
        ModelEntry {
            model: Model {
                id: id.to_string(),
                name: id.to_string(),
                api: "openai-responses".to_string(),
                provider: provider.to_string(),
                base_url: "https://example.invalid".to_string(),
                reasoning: true,
                input: vec![InputType::Text],
                cost: ModelCost {
                    audio: None,
                    input: 0.0,
                    output: 0.0,
                    cache_read: 0.0,
                    cache_write: 0.0,
                },
                context_window: 128_000,
                max_tokens: 8_192,
                headers: HashMap::new(),
            },
            api_key: None,
            headers: HashMap::new(),
            auth_header: true,
            compat: None,
            oauth_config: None,
        }
    }

    fn ready_selection_model(provider: &str, id: &str) -> ModelEntry {
        let mut entry = test_model_entry(provider, id);
        entry.model.base_url = format!("https://{provider}.example.test/v1");
        entry.api_key = Some("acp-selection-fixture-key".to_string());
        entry
    }

    fn selection_options(
        config: Config,
        models: Vec<ModelEntry>,
        runtime_handle: RuntimeHandle,
    ) -> AcpOptions {
        AcpOptions {
            settings_source: None,
            workspace_trust_guard: None,
            config,
            launch: AcpLaunchOptions::default(),
            available_models: models.clone(),
            model_registry: ModelRegistry::from_entries_for_tests(models),
            auth: AuthStorage::empty_at(PathBuf::from("/tmp/acp-selection-auth.json")),
            oauth_refresh_failures: Vec::new(),
            runtime_handle,
            session_dir: None,
            skills_prompt: None,
        }
    }

    fn select_new_acp_model(options: &AcpOptions) -> Result<crate::app::ModelSelection> {
        let mut cli = options.launch.selection_cli()?;
        resolve_acp_selection(
            &Session::in_memory(),
            std::path::Path::new("/tmp/acp-selection"),
            options,
            &mut cli,
        )
    }

    fn pending_permissions_empty(pending: &PendingPermissionMap) -> bool {
        pending.lock().is_ok_and(|guard| guard.is_empty())
    }

    #[test]
    fn json_rpc_ok_response_format() {
        let response = json_rpc_ok(Value::Number(1.into()), json!({"key": "value"}));
        let parsed: Value = serde_json::from_str(&response).expect("valid json");
        assert_eq!(parsed["jsonrpc"], "2.0");
        assert_eq!(parsed["id"], 1);
        assert_eq!(parsed["result"]["key"], "value");
        assert!(parsed.get("error").is_none());
    }

    #[test]
    fn json_rpc_error_response_format() {
        let response = json_rpc_error(Value::String("test-id".into()), PARSE_ERROR, "bad json");
        let parsed: Value = serde_json::from_str(&response).expect("valid json");
        assert_eq!(parsed["jsonrpc"], "2.0");
        assert_eq!(parsed["id"], "test-id");
        assert!(parsed.get("result").is_none());
        assert_eq!(parsed["error"]["code"], PARSE_ERROR);
        assert_eq!(parsed["error"]["message"], "bad json");
    }

    #[test]
    fn json_rpc_notification_format() {
        let notif = json_rpc_notification(
            "session/update",
            json!({
                "sessionId": "sess-1",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": { "type": "text", "text": "hi" },
                },
            }),
        );
        let parsed: Value = serde_json::from_str(&notif).expect("valid json");
        assert_eq!(parsed["jsonrpc"], "2.0");
        assert_eq!(parsed["method"], "session/update");
        assert_eq!(parsed["params"]["sessionId"], "sess-1");
        assert_eq!(
            parsed["params"]["update"]["sessionUpdate"],
            "agent_message_chunk"
        );
        assert!(parsed.get("id").is_none());
    }

    /// GH #245: configOptions carry ACP's reserved `model` and
    /// `thought_level` selects with current values; a current model missing
    /// from the available list is still offered.
    #[test]
    fn session_config_options_follow_the_acp_shape() {
        let mut entry = crate::models::ad_hoc_model_entry("openai", "gpt-5").expect("entry");
        entry.model.name = "GPT-5".to_string();
        let options = session_config_options(("openai", "gpt-5"), "high", &[entry]);
        let model = &options[0];
        assert_eq!(model["id"], "model");
        assert_eq!(model["category"], "model");
        assert_eq!(model["type"], "select");
        assert_eq!(model["currentValue"], "openai/gpt-5");
        assert_eq!(model["options"][0]["value"], "openai/gpt-5");
        assert_eq!(model["options"][0]["name"], "GPT-5");
        let thought = &options[1];
        assert_eq!(thought["id"], "thought_level");
        assert_eq!(thought["category"], "thought_level");
        assert_eq!(thought["currentValue"], "high");
        assert_eq!(thought["options"].as_array().map(Vec::len), Some(7));

        let unlisted = session_config_options(("local", "llama"), "off", &[]);
        assert_eq!(unlisted[0]["options"][0]["value"], "local/llama");
    }

    fn fixed_reasoning_acp_entry() -> ModelEntry {
        let mut entry = test_model_entry("morse", "amazon/ergo-1.0");
        entry.model.api = "openai-completions".to_string();
        entry.api_key = Some("fixed-reasoning-fixture-key".to_string());
        entry.compat = Some(
            serde_json::from_value(json!({
                "supportsReasoningEffort": false,
                "reasoningRequired": true,
                "thinkingLevelMap": {
                    "off": null, "minimal": null, "low": null, "medium": null,
                    "high": null, "xhigh": null, "max": null
                }
            }))
            .expect("fixed reasoning capabilities"),
        );
        entry
    }

    #[test]
    fn session_config_options_hide_effort_only_for_the_selected_fixed_model() {
        let fixed = fixed_reasoning_acp_entry();
        assert!(fixed.has_fixed_reasoning());
        assert!(fixed.available_thinking_levels().is_empty());
        let adjustable = test_model_entry("morse", "adjustable");
        let mut non_reasoning = test_model_entry("openai", "gpt-4o");
        non_reasoning.model.reasoning = false;
        let available = [fixed, adjustable, non_reasoning];

        let fixed_options =
            session_config_options(("morse", "amazon/ergo-1.0"), "high", &available);
        let fixed_options = fixed_options.as_array().expect("config options");
        assert_eq!(fixed_options.len(), 1);
        assert_eq!(fixed_options[0]["id"], "model");
        assert_eq!(fixed_options[0]["category"], "model");
        assert_eq!(fixed_options[0]["type"], "select");
        assert_eq!(fixed_options[0]["currentValue"], "morse/amazon/ergo-1.0");
        let choices = fixed_options[0]["options"].as_array().unwrap();
        assert_eq!(choices.len(), 3);
        assert_eq!(choices[0]["value"], "morse/amazon/ergo-1.0");
        assert_eq!(choices[1]["value"], "morse/adjustable");
        assert_eq!(choices[2]["value"], "openai/gpt-4o");

        for current in [
            ("morse", "adjustable"),
            ("openai", "gpt-4o"),
            ("local", "unlisted"),
        ] {
            let options = session_config_options(current, "high", &available);
            let options = options.as_array().expect("config options");
            assert_eq!(options.len(), 2);
            assert_eq!(options[0]["id"], "model");
            assert_eq!(
                options[0]["currentValue"],
                format!("{}/{}", current.0, current.1)
            );
            let thought = options
                .iter()
                .find(|option| option["id"] == "thought_level")
                .expect("ordinary models retain the thinking control");
            assert_eq!(thought["category"], "thought_level");
            assert_eq!(thought["type"], "select");
            assert_eq!(thought["currentValue"], "high");
            let levels = thought["options"]
                .as_array()
                .unwrap()
                .iter()
                .map(|option| option["value"].as_str().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(
                levels,
                vec!["off", "minimal", "low", "medium", "high", "xhigh", "max"]
            );
        }
    }

    #[test]
    fn live_config_options_use_active_capabilities_when_choices_are_missing_or_stale() {
        for fixed_runtime in [true, false] {
            let configured = fixed_reasoning_acp_entry();
            let mut active = configured.clone();
            if !fixed_runtime {
                active.compat = None;
            }
            let provider = providers::create_provider(&active, None).expect("Morse provider");
            let tools = ToolRegistry::new(&[], std::path::Path::new("."), None);
            let mut agent =
                crate::agent::Agent::new(provider, tools, crate::agent::AgentConfig::default());
            agent.stream_options_mut().thinking_level = Some(crate::model::ThinkingLevel::High);
            let mut stored = Session::in_memory();
            stored.set_model_header(
                Some(active.model.provider.clone()),
                Some(active.model.id.clone()),
                Some("high".to_string()),
            );
            let session = AgentSession::new(
                agent,
                Arc::new(Mutex::new(stored)),
                false,
                ResolvedCompactionSettings::default(),
            )
            .with_model_registry(ModelRegistry::from_entries_for_tests(vec![active]));
            let state = AcpSessionState {
                agent_session: Some(AgentSessionHandle::from_session_with_listeners(
                    session,
                    EventListeners::default(),
                )),
                // An active fixed model can be absent from the offered list.
                // A stale fixed row must not override an adjustable runtime.
                available_models: if fixed_runtime {
                    Vec::new()
                } else {
                    vec![configured]
                },
                cwd: PathBuf::from("."),
                config: Arc::new(Config::default()),
                plan_auto_approve: false,
                plan_models: planning::ModelRoles::default(),
                global_dir: PathBuf::from("."),
                mcp: None,
            };

            let setup = session_setup_response("fixed-fixture", &state)
                .expect("session setup")
                .expect("live session");
            let live = config_options_for(&state)
                .expect("live configuration")
                .expect("live session");
            assert_eq!(setup["configOptions"], live);
            let options = live.as_array().expect("config options");
            let model = options
                .iter()
                .find(|option| option["id"] == "model")
                .expect("model selection remains available");
            assert_eq!(model["currentValue"], "morse/amazon/ergo-1.0");
            assert_eq!(model["options"][0]["value"], "morse/amazon/ergo-1.0");
            assert_eq!(
                options.iter().any(|option| option["id"] == "thought_level"),
                !fixed_runtime
            );
        }
    }

    #[test]
    fn set_config_option_reads_the_acp_config_id() {
        assert_eq!(
            config_option_id(&json!({ "configId": "model", "value": "x" })),
            Some("model")
        );
        assert_eq!(
            config_option_id(&json!({ "name": "thinking" })),
            Some("thinking")
        );
        assert_eq!(config_option_id(&json!({ "value": "x" })), None);
    }

    #[test]
    fn handle_initialize_returns_correct_shape() {
        let result = handle_initialize();

        // ACP requires protocolVersion as an integer, not a string.
        assert_eq!(result["protocolVersion"], 1);
        // The OMP extension advertises outside agentCapabilities.
        assert_eq!(result["_meta"]["steering"]["supported"], true);
        assert_eq!(result["agentInfo"]["name"], "pi-agent");
        assert_eq!(result["agentInfo"]["version"], env!("CARGO_PKG_VERSION"));
        // Loading now replays history before returning its response.
        assert_eq!(result["agentCapabilities"]["loadSession"], true);
        // GH #245: session/list is implemented, so it is advertised.
        assert!(result["agentCapabilities"]["sessionCapabilities"]["list"].is_object());
        // Native image/audio and embedded-context decoding is wired to the agent.
        assert_eq!(
            result["agentCapabilities"]["promptCapabilities"]["audio"],
            true
        );
        assert_eq!(
            result["agentCapabilities"]["promptCapabilities"]["image"],
            true
        );
        assert_eq!(
            result["agentCapabilities"]["promptCapabilities"]["embeddedContext"],
            true
        );
        // mcpCapabilities advertised explicitly so the client knows transports.
        assert_eq!(result["agentCapabilities"]["mcpCapabilities"]["http"], true);
        assert_eq!(result["agentCapabilities"]["mcpCapabilities"]["sse"], true);
        // Tool approval is exposed as implementation metadata; the standard
        // permission request itself is an Agent -> Client JSON-RPC call.
        assert_eq!(
            result["agentCapabilities"]["_meta"]["pi.dev"]["toolApproval"],
            true
        );
        assert_eq!(
            result["agentCapabilities"]["_meta"]["pi.dev"]["requestPermission"],
            true
        );
        // authMethods is required even when empty.
        assert!(result["authMethods"].is_array());
        assert_eq!(result["authMethods"].as_array().unwrap().len(), 0);
        // Old fields must be gone — old clients that read them will fail loudly.
        assert!(result.get("serverInfo").is_none());
        assert!(result.get("capabilities").is_none());
    }

    #[test]
    fn acp_configured_model_is_independent_of_provider_and_scope_order() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        let model_id = "deepseek/deepseek-v4.1-flash-1017";
        for reverse_registry in [false, true] {
            for scope_order in [None, Some(false), Some(true)] {
                for (provider, spec) in [
                    ("routerAI", format!("routerAI/{model_id}")),
                    ("polza", format!("routerAI/{model_id}")),
                    ("routerAI", model_id.to_string()),
                ] {
                    let mut models = vec![
                        ready_selection_model("polza", model_id),
                        ready_selection_model("routerAI", "deepseek/different"),
                        ready_selection_model("routerAI", model_id),
                    ];
                    if reverse_registry {
                        models.reverse();
                    }
                    let enabled_models = scope_order.map(|reverse| {
                        let mut patterns = vec![
                            format!("polza/{model_id}"),
                            "routerAI/deepseek/different".to_string(),
                            format!("routerAI/{model_id}"),
                        ];
                        if reverse {
                            patterns.reverse();
                        }
                        patterns
                    });
                    let options = selection_options(
                        Config {
                            default_provider: Some(provider.to_string()),
                            default_model: Some(spec),
                            enabled_models,
                            ..Config::default()
                        },
                        models,
                        runtime.handle(),
                    );
                    let selected = select_new_acp_model(&options).expect("configured ACP model");
                    assert_eq!(selected.model_entry.model.provider, "routerAI");
                    assert_eq!(selected.model_entry.model.id, model_id);
                    assert_eq!(
                        selected.model_entry.model.base_url,
                        "https://routerAI.example.test/v1"
                    );
                    assert!(selected.fallback_message.is_none());
                }
            }
        }
    }

    #[test]
    fn acp_unresolved_configured_model_never_uses_automatic_fallback() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        for scoped in [false, true] {
            for (provider, spec) in [
                ("routerAI", "routerAI/missing"),
                ("routerAI", "unknown-acp-provider/shared"),
                ("unknown-acp-provider", "shared"),
                ("routerAI", ""),
            ] {
                let options = selection_options(
                    Config {
                        default_provider: Some(provider.to_string()),
                        default_model: Some(spec.to_string()),
                        enabled_models: scoped.then(|| vec!["polza/shared".to_string()]),
                        ..Config::default()
                    },
                    vec![
                        ready_selection_model("polza", "shared"),
                        ready_selection_model("routerAI", "different"),
                    ],
                    runtime.handle(),
                );
                let error = select_new_acp_model(&options)
                    .expect_err("unresolvable configured ACP model")
                    .to_string();
                assert!(
                    error.contains(&format!("default_model '{spec}'")),
                    "{error}"
                );
                assert!(error.contains("--list-models"), "{error}");
            }
        }
    }

    #[test]
    fn acp_unprefixed_defaults_and_undeclared_provider_aliases_resolve() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        for (provider, model_id, expected_provider) in [
            (Some("anthropic"), "claude-opus-4-5", "anthropic"),
            (None, "gpt-5.2", "openai"),
            (Some("gemini-cli"), "gemini-2.5-pro", "google-gemini-cli"),
        ] {
            let options = selection_options(
                Config {
                    default_provider: provider.map(str::to_string),
                    default_model: Some(model_id.to_string()),
                    ..Config::default()
                },
                vec![
                    ready_selection_model("acp-first", "different"),
                    ready_selection_model(expected_provider, model_id),
                ],
                runtime.handle(),
            );
            let selected = select_new_acp_model(&options).expect("configured ACP model");
            assert_eq!(selected.model_entry.model.provider, expected_provider);
            assert_eq!(selected.model_entry.model.id, model_id);
            assert!(selected.fallback_message.is_none());
        }
    }

    #[test]
    fn acp_automatic_selection_preserves_admitted_order_and_provider_preference() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        for (provider, expected_provider, expected_id) in [
            (None, "anthropic", "claude-sonnet-4"),
            (Some("acp-second"), "acp-second", "shared"),
        ] {
            let mut options = selection_options(
                Config {
                    default_provider: provider.map(str::to_string),
                    ..Config::default()
                },
                vec![ready_selection_model("openai", "gpt-5.5")],
                runtime.handle(),
            );
            options.available_models = vec![
                ready_selection_model("anthropic", "claude-sonnet-4"),
                ready_selection_model("anthropic", "claude-opus-4-5"),
                ready_selection_model("acp-second", "shared"),
            ];
            let selected = select_new_acp_model(&options).expect("admitted automatic model");
            assert_eq!(selected.model_entry.model.provider, expected_provider);
            assert_eq!(selected.model_entry.model.id, expected_id);
            assert!(selected.fallback_message.is_none());
        }

        let authoritative = test_model_entry("acp-admitted", "shared");
        let mut options = selection_options(
            Config::default(),
            vec![
                ready_selection_model("openai", "gpt-5.5"),
                authoritative.clone(),
            ],
            runtime.handle(),
        );
        options.available_models = vec![ready_selection_model("acp-admitted", "shared")];
        let selected = select_new_acp_model(&options).expect("admitted identity remains selected");
        assert_eq!(selected.model_entry.model.provider, "acp-admitted");
        assert_eq!(
            selected.model_entry.model.base_url,
            authoritative.model.base_url
        );
        assert!(selected.model_entry.api_key.is_none());
        let cli = options.launch.selection_cli().expect("launch CLI");
        let error = crate::app::resolve_api_key(&options.auth, &cli, &selected.model_entry)
            .expect_err("authoritative missing credentials must remain visible")
            .to_string();
        assert!(error.contains("No API key found for provider acp-admitted"));
    }

    #[test]
    fn acp_automatic_selection_keeps_declared_provider_aliases_distinct() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        for (provider, competitor) in [("azure", "azure-openai"), ("azure-openai", "azure")] {
            for reverse in [false, true] {
                let mut options = selection_options(
                    Config {
                        default_provider: Some(provider.to_string()),
                        ..Config::default()
                    },
                    vec![ready_selection_model(competitor, "shared")],
                    runtime.handle(),
                );
                options
                    .available_models
                    .push(ready_selection_model(provider, "shared"));
                if reverse {
                    options.available_models.reverse();
                }
                let selected = select_new_acp_model(&options).expect("exact admitted provider");
                assert_eq!(selected.model_entry.model.provider, provider);
                assert!(selected.fallback_message.is_none());

                let mut entries = acp_model_registry(&options).models().to_vec();
                for entry in &mut entries {
                    if entry.model.provider == provider {
                        entry.api_key = None;
                    }
                }
                options.model_registry = ModelRegistry::from_entries_for_tests(entries);
                options
                    .available_models
                    .retain(|entry| entry.model.provider == competitor);
                let selected = select_new_acp_model(&options).expect("permitted ACP fallback");
                assert_eq!(selected.model_entry.model.provider, competitor);
                let warning = selected
                    .fallback_message
                    .expect("provider fallback diagnostic");
                assert!(warning.contains(&format!("default_provider '{provider}'")));
                assert!(warning.contains(&format!("{competitor}/shared")));
                assert!(warning.contains("--provider/--model"));
            }
        }
        let options = selection_options(
            Config {
                default_provider: Some("azure".to_string()),
                ..Config::default()
            },
            vec![ready_selection_model("azure-openai", "shared")],
            runtime.handle(),
        );
        let selected = select_new_acp_model(&options).expect("undeclared alias");
        assert_eq!(selected.model_entry.model.provider, "azure-openai");
        assert!(selected.fallback_message.is_none());
    }

    #[test]
    fn acp_automatic_selection_skips_retired_and_empty_extension_catalogs() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        for active in [false, true] {
            for preferred in [None, Some("open-router")] {
                let mut options = selection_options(
                    Config {
                        default_provider: preferred.map(str::to_string),
                        ..Config::default()
                    },
                    vec![
                        ready_selection_model("openrouter", "shared"),
                        ready_selection_model("anthropic", "unadmitted"),
                    ],
                    runtime.handle(),
                );
                let stale = ready_selection_model("open-router", "shared");
                options
                    .model_registry
                    .merge_extension_entries(vec![stale.clone()])
                    .expect("register extension model");
                options.available_models =
                    vec![stale.clone(), ready_selection_model("openrouter", "shared")];
                let bindings = if active {
                    vec![crate::models::ExtensionProviderBinding {
                        provider: "open-router".to_string(),
                        oauth_config: None,
                    }]
                } else {
                    Vec::new()
                };
                options
                    .model_registry
                    .merge_extension_registry(&bindings, Vec::new())
                    .expect("replace extension snapshot");

                let selected = select_new_acp_model(&options).expect("later admitted model");
                assert_eq!(selected.model_entry.model.provider, "openrouter");
                assert_eq!(selected.model_entry.model.id, "shared");
                if preferred.is_some() {
                    let warning = selected
                        .fallback_message
                        .expect("provider fallback warning");
                    assert!(warning.contains("default_provider 'open-router'"));
                    assert!(warning.contains("openrouter/shared"));
                    assert!(warning.contains("--provider/--model"));
                } else {
                    assert!(selected.fallback_message.is_none());
                }
                let registry = acp_model_registry(&options);
                let choices = admitted_acp_model_choices(
                    &options,
                    &registry,
                    std::path::Path::new("/tmp/acp-selection"),
                );
                assert_eq!(choices.len(), 1, "stale models must not enter the picker");
                assert_eq!(choices[0].model.provider, "openrouter");

                options.available_models = vec![stale];
                assert!(
                    select_new_acp_model(&options)
                        .expect_err("stale admission cannot expose an unadmitted registry model")
                        .to_string()
                        .contains("No models available")
                );
            }
        }
    }

    #[test]
    fn acp_empty_admitted_catalog_still_allows_configured_models_and_roles() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        let mut options = selection_options(
            Config::default(),
            vec![
                ready_selection_model("polza", "shared"),
                ready_selection_model("routerAI", "shared"),
            ],
            runtime.handle(),
        );
        options.available_models.clear();
        assert!(
            select_new_acp_model(&options)
                .expect_err("an empty admitted catalog forbids registry fallback")
                .to_string()
                .contains("No models available")
        );
        options.config.default_model = Some("routerAI/shared".to_string());
        let selected = select_new_acp_model(&options).expect("explicit configured destination");
        assert_eq!(selected.model_entry.model.provider, "routerAI");
        options.config.default_model = None;
        options.config.model_roles = Some(crate::config::ModelRoleSettings {
            default: Some("routerAI/shared:low".to_string()),
            ..crate::config::ModelRoleSettings::default()
        });
        let selected = select_new_acp_model(&options).expect("configured default role");
        assert_eq!(selected.model_entry.model.provider, "routerAI");
        assert_eq!(selected.thinking_level, crate::model::ThinkingLevel::Low);
    }

    #[test]
    fn acp_default_role_precedes_legacy_defaults_and_preserves_thinking_precedence() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        for explicit_thinking in [None, Some("low")] {
            let mut options = selection_options(
                Config {
                    default_provider: Some("missing-acp-provider".to_string()),
                    default_model: Some("missing-acp-provider/missing".to_string()),
                    model_roles: Some(crate::config::ModelRoleSettings {
                        default: Some("routerAI/shared:high".to_string()),
                        ..crate::config::ModelRoleSettings::default()
                    }),
                    enabled_models: Some(vec![
                        "polza/shared:low".to_string(),
                        "routerAI/shared:medium".to_string(),
                    ]),
                    ..Config::default()
                },
                vec![
                    ready_selection_model("polza", "shared"),
                    ready_selection_model("routerAI", "shared"),
                ],
                runtime.handle(),
            );
            options.launch.thinking = explicit_thinking.map(str::to_string);
            let selected = select_new_acp_model(&options).expect("default role selection");
            assert_eq!(selected.model_entry.model.provider, "routerAI");
            assert_eq!(
                selected.thinking_level,
                if explicit_thinking.is_some() {
                    crate::model::ThinkingLevel::Low
                } else {
                    crate::model::ThinkingLevel::High
                }
            );
            assert!(selected.fallback_message.is_none());
        }
    }

    #[test]
    fn acp_scope_fallback_reports_requested_destination_and_preserves_scoped_thinking() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        let options = selection_options(
            Config {
                default_model: Some("routerAI/shared".to_string()),
                enabled_models: Some(vec!["polza/shared:low".to_string()]),
                ..Config::default()
            },
            vec![
                ready_selection_model("routerAI", "shared"),
                ready_selection_model("polza", "shared"),
            ],
            runtime.handle(),
        );
        let selected = select_new_acp_model(&options).expect("permitted scope fallback");
        assert_eq!(selected.model_entry.model.provider, "polza");
        assert_eq!(selected.thinking_level, crate::model::ThinkingLevel::Low);
        let warning = selected
            .fallback_message
            .expect("scope fallback diagnostic");
        assert!(warning.contains("routerAI/shared"));
        assert!(warning.contains("Using polza/shared"));
        assert!(warning.contains("enabled_models/--models"));
    }

    #[test]
    fn acp_supplied_key_requires_a_launch_destination_or_resolved_scope() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        let mut options = selection_options(
            Config {
                default_model: Some("routerAI/shared".to_string()),
                ..Config::default()
            },
            vec![ready_selection_model("routerAI", "shared")],
            runtime.handle(),
        );
        for key in [None, Some(" \t ")] {
            options.launch.api_key = key.map(str::to_string);
            let selected = select_new_acp_model(&options).expect("no key override");
            assert_eq!(selected.model_entry.model.provider, "routerAI");
        }
        options.launch.api_key = Some("supplied-fixture-key".to_string());
        let error = select_new_acp_model(&options)
            .expect_err("bare key cannot authorize automatic selection")
            .to_string();
        assert!(error.contains("--api-key requires a model"));

        let mut unready = test_model_entry("routerAI", "shared");
        unready.model.base_url = "https://routerAI.example.test/v1".to_string();
        options.model_registry = ModelRegistry::from_entries_for_tests(vec![unready]);
        options.available_models.clear();
        options.launch.models = Some("routerAI/shared:low".to_string());
        let selected = select_new_acp_model(&options).expect("scoped supplied key");
        assert_eq!(selected.model_entry.model.provider, "routerAI");
        assert_eq!(selected.thinking_level, crate::model::ThinkingLevel::Low);
        assert!(selected.fallback_message.is_none());
    }

    #[test]
    fn acp_explicit_launch_selection_overrides_invalid_configured_defaults() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        for (provider, model) in [
            (Some("routerAI"), Some("shared")),
            (Some("routerAI"), None),
            (None, Some("routerAI/shared")),
        ] {
            let mut options = selection_options(
                Config {
                    default_model: Some("missing-acp-provider/missing".to_string()),
                    enabled_models: Some(vec!["missing-acp-provider/missing".to_string()]),
                    ..Config::default()
                },
                vec![
                    ready_selection_model("polza", "shared"),
                    ready_selection_model("routerAI", "shared"),
                ],
                runtime.handle(),
            );
            options.launch.provider = provider.map(str::to_string);
            options.launch.model = model.map(str::to_string);
            let selected = select_new_acp_model(&options).expect("explicit launch override");
            assert_eq!(selected.model_entry.model.provider, "routerAI");
            assert_eq!(selected.model_entry.model.id, "shared");
            if model.is_none() {
                assert!(selected.fallback_message.is_some());
            } else {
                assert!(selected.fallback_message.is_none());
            }
        }
    }

    #[test]
    fn acp_restores_selected_branch_before_launch_scope_and_default_settings() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        let mut options = selection_options(
            Config {
                default_model: Some("missing-acp-provider/missing".to_string()),
                enabled_models: Some(vec!["missing-acp-provider/missing".to_string()]),
                ..Config::default()
            },
            vec![
                ready_selection_model("routerAI", "shared"),
                ready_selection_model("polza", "different"),
            ],
            runtime.handle(),
        );
        options.launch.provider = Some("polza".to_string());
        options.launch.model = Some("different".to_string());
        options.launch.thinking = Some("off".to_string());
        let mut session = Session::in_memory();
        session.append_model_change("routerAI".to_string(), "shared".to_string());
        session.append_thinking_level_change("low".to_string());
        let branch = session.leaf_id.clone().expect("selected branch");
        session.append_model_change("polza".to_string(), "different".to_string());
        assert!(session.navigate_to(&branch));
        let mut cli = options.launch.selection_cli().expect("launch CLI");
        let selected = resolve_acp_selection(
            &session,
            std::path::Path::new("/tmp/acp-selection"),
            &options,
            &mut cli,
        )
        .expect("saved branch selection");
        assert_eq!(selected.model_entry.model.provider, "routerAI");
        assert_eq!(selected.model_entry.model.id, "shared");
        assert_eq!(selected.thinking_level, crate::model::ThinkingLevel::Low);

        let mut missing = Session::in_memory();
        missing.append_model_change("missing-acp-provider".to_string(), "shared".to_string());
        let error = resolve_acp_selection(
            &missing,
            std::path::Path::new("/tmp/acp-selection"),
            &options,
            &mut cli,
        )
        .expect_err("missing saved destination cannot silently change")
        .to_string();
        assert!(error.contains("Saved session model is not registered"));
        assert!(error.contains("missing-acp-provider/shared"));
    }

    #[test]
    fn acp_saved_declared_alias_cannot_synthesize_a_native_route() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        for reverse in [false, true] {
            let mut entries = vec![
                ready_selection_model("openrouter", "unlisted"),
                ready_selection_model("open-router", "known"),
            ];
            if reverse {
                entries.reverse();
            }
            let options = selection_options(Config::default(), entries, runtime.handle());
            let mut session = Session::in_memory();
            session.append_model_change("open-router".to_string(), "unlisted".to_string());
            let previous = session.effective_model_for_current_path();
            let mut cli = options.launch.selection_cli().expect("launch CLI");
            let error = resolve_acp_selection(
                &session,
                std::path::Path::new("/tmp/acp-selection"),
                &options,
                &mut cli,
            )
            .expect_err("missing saved declared model must not use native routing")
            .to_string();
            assert!(error.contains("open-router/unlisted"));
            assert!(error.contains("--list-models"));
            assert_eq!(session.effective_model_for_current_path(), previous);
            assert!(cli.provider.is_none());
            assert!(cli.model.is_none());
        }
    }

    #[test]
    fn acp_saved_extension_model_requires_a_live_registered_destination() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        for provider in ["openai", "open-router"] {
            for active in [false, true] {
                let mut options = selection_options(
                    Config::default(),
                    vec![ready_selection_model("openrouter", "shared")],
                    runtime.handle(),
                );
                let extension = ready_selection_model(provider, "shared");
                options
                    .model_registry
                    .merge_extension_entries(vec![extension.clone()])
                    .expect("register extension model");
                options.available_models.insert(0, extension.clone());
                let mut session = Session::in_memory();
                session.append_model_change(provider.to_string(), "shared".to_string());
                let mut cli = options.launch.selection_cli().expect("launch CLI");
                let selected = resolve_acp_selection(
                    &session,
                    std::path::Path::new("/tmp/acp-selection"),
                    &options,
                    &mut cli,
                )
                .expect("live extension destination");
                assert_eq!(selected.model_entry.model.provider, provider);
                assert_eq!(
                    selected.model_entry.model.base_url,
                    extension.model.base_url
                );

                let bindings = if active {
                    vec![crate::models::ExtensionProviderBinding {
                        provider: provider.to_string(),
                        oauth_config: None,
                    }]
                } else {
                    Vec::new()
                };
                options
                    .model_registry
                    .merge_extension_registry(&bindings, Vec::new())
                    .expect("replace extension snapshot");
                let previous = session.effective_model_for_current_path();
                let mut cli = options.launch.selection_cli().expect("launch CLI");
                let error = resolve_acp_selection(
                    &session,
                    std::path::Path::new("/tmp/acp-selection"),
                    &options,
                    &mut cli,
                )
                .expect_err("saved extension cannot revert to a native route")
                .to_string();
                assert!(error.contains("Saved session model is not registered"));
                assert!(error.contains(&format!("{provider}/shared")));
                assert_eq!(session.effective_model_for_current_path(), previous);
                assert!(cli.provider.is_none());
                assert!(cli.model.is_none());
            }
        }
    }

    #[test]
    fn acp_saved_native_aliases_and_unlisted_models_remain_supported() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        let options = selection_options(
            Config::default(),
            vec![ready_selection_model("openrouter", "shared")],
            runtime.handle(),
        );
        for (provider, model, expected_provider) in [
            ("open-router", "shared", "openrouter"),
            ("openai", "unlisted-native-model", "openai"),
        ] {
            let mut session = Session::in_memory();
            session.append_model_change(provider.to_string(), model.to_string());
            let mut cli = options.launch.selection_cli().expect("launch CLI");
            let selected = resolve_acp_selection(
                &session,
                std::path::Path::new("/tmp/acp-selection"),
                &options,
                &mut cli,
            )
            .expect("saved native destination");
            assert_eq!(selected.model_entry.model.provider, expected_provider);
            assert_eq!(selected.model_entry.model.id, model);
            assert!(selected.fallback_message.is_none());
        }
    }

    #[test]
    fn resolve_acp_thinking_level_defaults_to_highest_supported_level() {
        let config = Config::default();
        let model_entry = test_model_entry("openai", "gpt-5.2");

        let thinking = resolve_acp_thinking_level(&config, &model_entry);

        assert_eq!(thinking, crate::model::ThinkingLevel::XHigh);
    }

    #[test]
    fn resolve_acp_thinking_level_clamps_non_reasoning_models_to_off() {
        let config = Config::default();
        let mut model_entry = test_model_entry("ollama", "llama3.2");
        model_entry.model.reasoning = false;

        let thinking = resolve_acp_thinking_level(&config, &model_entry);

        assert_eq!(thinking, crate::model::ThinkingLevel::Off);
    }

    #[test]
    fn extract_prompt_text_concatenates_text_blocks() {
        let blocks = vec![
            json!({ "type": "text", "text": "first line" }),
            json!({ "type": "text", "text": "second line" }),
        ];
        let result = extract_prompt_text(&blocks).expect("extracts text");
        assert_eq!(result, "first line\nsecond line");
    }

    #[test]
    fn extract_prompt_text_appends_resource_link_uri() {
        let blocks = vec![
            json!({ "type": "text", "text": "see also" }),
            json!({
                "type": "resource_link",
                "uri": "file:///tmp/notes.md",
                "name": "notes.md",
            }),
        ];
        let result = extract_prompt_text(&blocks).expect("extracts text");
        assert_eq!(result, "see also\nfile:///tmp/notes.md");
    }

    #[test]
    fn extract_prompt_text_rejects_unsupported_block_type() {
        // The text-only helper must not silently flatten images. Rich prompt
        // decoding and native image preservation are covered by content tests.
        let blocks = vec![json!({ "type": "image", "data": "base64..." })];
        let err = extract_prompt_text(&blocks).expect_err("should reject");
        assert!(err.contains("not supported"), "got: {err}");
    }

    #[test]
    fn extract_prompt_text_rejects_text_block_without_text_field() {
        let blocks = vec![json!({ "type": "text" })];
        let err = extract_prompt_text(&blocks).expect_err("should reject");
        assert!(
            err.contains("missing required field \"text\""),
            "got: {err}"
        );
    }

    #[test]
    fn extract_prompt_text_rejects_block_without_type_discriminator() {
        let blocks = vec![json!({ "text": "no type" })];
        let err = extract_prompt_text(&blocks).expect_err("should reject");
        assert!(err.contains("missing required discriminator"), "got: {err}");
    }

    #[test]
    fn map_stop_reason_covers_acp_values() {
        use crate::model::StopReason;
        assert_eq!(map_stop_reason(StopReason::Stop), "end_turn");
        assert_eq!(map_stop_reason(StopReason::ToolUse), "end_turn");
        assert_eq!(map_stop_reason(StopReason::Length), "max_tokens");
        assert_eq!(map_stop_reason(StopReason::Aborted), "cancelled");
        assert_eq!(map_stop_reason(StopReason::Refusal), "refusal");
        // Errors collapse to end_turn — the failure has already been streamed
        // via session/update; the response only carries a stopReason string.
        assert_eq!(map_stop_reason(StopReason::Error), "end_turn");
    }

    #[test]
    fn classify_tool_kind_maps_common_names() {
        assert_eq!(classify_tool_kind("read"), "read");
        assert_eq!(classify_tool_kind("read_text_file"), "read");
        assert_eq!(classify_tool_kind("EDIT"), "edit");
        assert_eq!(classify_tool_kind("apply_patch"), "edit");
        assert_eq!(classify_tool_kind("rg"), "search");
        assert_eq!(classify_tool_kind("bash"), "execute");
        assert_eq!(classify_tool_kind("curl"), "fetch");
        assert_eq!(classify_tool_kind("rm"), "delete");
        assert_eq!(classify_tool_kind("mv"), "move");
        assert_eq!(classify_tool_kind("think"), "think");
        // Unrecognised tool names fall through to the documented default.
        assert_eq!(classify_tool_kind("playwright_screenshot"), "other");
    }

    #[test]
    fn permission_response_approves_allow_once() {
        let decision = permission_response_to_decision(&json!({
            "outcome": {
                "outcome": "selected",
                "optionId": ACP_PERMISSION_ALLOW_ONCE,
            },
        }));

        assert_eq!(decision, ToolApprovalDecision::Allow);
    }

    #[test]
    fn permission_response_denies_reject_once_and_cancelled() {
        let rejected = permission_response_to_decision(&json!({
            "outcome": {
                "outcome": "selected",
                "optionId": ACP_PERMISSION_REJECT_ONCE,
            },
        }));
        let cancelled = permission_response_to_decision(&json!({
            "outcome": {
                "outcome": "cancelled",
            },
        }));

        assert!(matches!(
            rejected,
            ToolApprovalDecision::Deny { ref reason }
                if reason.contains("rejected")
        ));
        assert!(matches!(
            cancelled,
            ToolApprovalDecision::Deny { ref reason }
                if reason.contains("cancelled")
        ));
    }

    #[test]
    fn permission_response_malformed_is_denied() {
        let cases = [
            json!({}),
            json!({ "outcome": { "outcome": "selected" } }),
            json!({ "outcome": { "outcome": "selected", "optionId": "unknown" } }),
            json!({ "outcome": { "outcome": "weird" } }),
            json!({ "error": { "code": -32601, "message": "Method not found" } }),
        ];

        for case in cases {
            assert!(
                matches!(
                    permission_response_to_decision(&case),
                    ToolApprovalDecision::Deny { .. }
                ),
                "case should deny: {case}"
            );
        }
    }

    #[test]
    fn permission_request_emits_json_rpc_and_accepts_routed_response() {
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");

        runtime.block_on(async {
            let (out_tx, out_rx) = std::sync::mpsc::sync_channel::<String>(8);
            let out_tx = AcpOutput::new(out_tx);
            let pending = Arc::clone(&out_tx.shared.pending_permissions);
            let cx = AgentCx::for_testing();
            let client = AcpPermissionClient {
                out_tx,
                pending: Arc::clone(&pending),
                request_counter: Arc::new(AtomicU64::new(0)),
                timeout: Duration::from_secs(1),
                cx: cx.clone(),
            };
            let request = ToolApprovalRequest {
                tool_call_id: "call-1".to_string(),
                tool_name: "bash".to_string(),
                arguments: json!({ "command": "echo ok" }),
            };

            let responder = async {
                let outbound = out_rx.recv().expect("permission request");
                let parsed: Value = serde_json::from_str(&outbound).expect("valid request json");
                assert_eq!(parsed["jsonrpc"], "2.0");
                assert_eq!(parsed["method"], "session/request_permission");
                assert_eq!(parsed["params"]["sessionId"], "sess-1");
                assert_eq!(
                    parsed["params"]["toolCall"]["sessionUpdate"],
                    "tool_call_update"
                );
                assert_eq!(parsed["params"]["toolCall"]["toolCallId"], "call-1");
                assert_eq!(parsed["params"]["toolCall"]["kind"], "execute");
                assert_eq!(parsed["params"]["toolCall"]["status"], "pending");
                assert_eq!(
                    parsed["params"]["options"][0]["optionId"],
                    ACP_PERMISSION_ALLOW_ONCE
                );

                assert!(route_permission_response(
                    &json!({
                        "jsonrpc": "2.0",
                        "id": parsed["id"].clone(),
                        "result": {
                            "outcome": {
                                "outcome": "selected",
                                "optionId": ACP_PERMISSION_ALLOW_ONCE,
                            },
                        },
                    }),
                    &pending,
                    &cx,
                ));
            };

            let (decision, ()) =
                futures::join!(client.request_permission("sess-1", request), responder);
            assert_eq!(decision, ToolApprovalDecision::Allow);
            assert!(pending_permissions_empty(&pending));
        });
    }

    #[test]
    fn permission_request_times_out_fail_closed() {
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");

        runtime.block_on(async {
            let (out_tx, _out_rx) = std::sync::mpsc::sync_channel::<String>(8);
            let out_tx = AcpOutput::new(out_tx);
            let pending = Arc::clone(&out_tx.shared.pending_permissions);
            let client = AcpPermissionClient {
                out_tx,
                pending: Arc::clone(&pending),
                request_counter: Arc::new(AtomicU64::new(0)),
                timeout: Duration::from_millis(1),
                cx: AgentCx::for_testing(),
            };

            let decision = client
                .request_permission(
                    "sess-1",
                    ToolApprovalRequest {
                        tool_call_id: "call-1".to_string(),
                        tool_name: "edit".to_string(),
                        arguments: json!({}),
                    },
                )
                .await;

            assert!(matches!(
                decision,
                ToolApprovalDecision::Deny { ref reason }
                    if reason.contains("timed out")
            ));
            assert!(pending_permissions_empty(&pending));
        });
    }

    #[test]
    fn permission_request_client_disconnect_fail_closed() {
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");

        runtime.block_on(async {
            let (out_tx, out_rx) = std::sync::mpsc::sync_channel::<String>(8);
            let out_tx = AcpOutput::new(out_tx);
            drop(out_rx);
            let pending = Arc::clone(&out_tx.shared.pending_permissions);
            let client = AcpPermissionClient {
                out_tx,
                pending: Arc::clone(&pending),
                request_counter: Arc::new(AtomicU64::new(0)),
                timeout: Duration::from_secs(1),
                cx: AgentCx::for_testing(),
            };

            let decision = client
                .request_permission(
                    "sess-1",
                    ToolApprovalRequest {
                        tool_call_id: "call-1".to_string(),
                        tool_name: "write".to_string(),
                        arguments: json!({}),
                    },
                )
                .await;

            assert!(matches!(
                decision,
                ToolApprovalDecision::Deny { ref reason }
                    if reason.contains("disconnected")
            ));
            assert!(pending_permissions_empty(&pending));
        });
    }

    #[cfg(unix)]
    #[test]
    fn build_acp_sessions_resolve_command_credentials_in_each_workspace() {
        let root = tempfile::tempdir().expect("credential fixture");
        let host = root.path().join("host");
        let first = root.path().join("first");
        let second = root.path().join("second");
        for (cwd, key) in [
            (&host, "host-credential"),
            (&first, "first-workspace-credential"),
            (&second, "second-workspace-credential"),
        ] {
            std::fs::create_dir(cwd).expect("credential workspace");
            std::fs::write(cwd.join("credential.txt"), format!("{key}\n"))
                .expect("workspace credential");
        }
        // A unique custom provider avoids ambient credentials without changing
        // process-global environment or cwd. Construction never streams.
        let provider_id = format!("acp-workspace-command-{}", uuid::Uuid::new_v4());
        let mut auth = AuthStorage::empty_at(root.path().join("auth.json"));
        auth.set(
            &provider_id,
            crate::auth::AuthCredential::ApiKey {
                key: "$CMD:cat credential.txt".to_string(),
            },
        );
        auth.set_command_working_directory(&host)
            .expect("scope host auth");
        assert_eq!(
            auth.api_key(&provider_id).as_deref(),
            Some("host-credential")
        );
        let mut entry = test_model_entry(&provider_id, "acp-credential-fixture");
        entry.model.api = "openai-completions".to_string();
        entry.model.base_url = "https://acp-credential.invalid/v1".to_string();
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        let options = AcpOptions {
            settings_source: None,
            workspace_trust_guard: None,
            config: Config::default(),
            launch: AcpLaunchOptions {
                provider: Some(provider_id.clone()),
                model: Some(entry.model.id.clone()),
                no_tools: true,
                no_context_files: true,
                system_prompt: Some("ACP credential isolation fixture".to_string()),
                ..AcpLaunchOptions::default()
            },
            available_models: vec![entry.clone()],
            model_registry: ModelRegistry::from_entries_for_tests(vec![entry]),
            auth,
            oauth_refresh_failures: Vec::new(),
            runtime_handle: runtime.handle(),
            session_dir: None,
            skills_prompt: None,
        };
        let build = |cwd: &std::path::Path| {
            let (session, save_enabled) = new_acp_session(None, &options.config, cwd);
            build_acp_session(session, save_enabled, cwd.to_path_buf(), &options, None)
                .expect("construct ACP session")
        };
        let (first_id, first_state) = build(&first);
        let (second_id, second_state) = build(&second);
        assert_ne!(first_id, second_id);
        for (state, cwd, expected) in [
            (&first_state, &first, "first-workspace-credential"),
            (&second_state, &second, "second-workspace-credential"),
        ] {
            let handle = state.agent_session.as_ref().expect("configured agent");
            assert_eq!(state.cwd, *cwd);
            assert_eq!(
                handle.session().agent.stream_options().api_key.as_deref(),
                Some(expected)
            );
            // Reloads must inherit the same context retained by this session,
            // rather than the host store or the most recently created session.
            let mut reloaded = options.auth.clone();
            handle.session().scope_auth_storage(&mut reloaded);
            assert_eq!(reloaded.command_working_directory(), Some(cwd.as_path()));
            assert_eq!(reloaded.api_key(&provider_id).as_deref(), Some(expected));
        }
        assert_eq!(
            options.auth.command_working_directory(),
            Some(host.as_path())
        );
        assert_eq!(
            options.auth.api_key(&provider_id).as_deref(),
            Some("host-credential")
        );
    }

    // ── session/set_model + session/set_config_option (#105) ──────────────

    /// Build an `AcpSessionState` backed by a real registry + auth so the
    /// runtime-reconfig handlers can be exercised end to end. Mirrors the SDK's
    /// `set_model` test wiring: credentials present for `anthropic`/`openai`,
    /// active model `anthropic/claude-sonnet-4-5`.
    fn make_set_model_session_state() -> (Arc<Mutex<AcpSessionState>>, AuthStorage, ModelRegistry) {
        use crate::agent::{Agent, AgentConfig};
        use tempfile::tempdir;

        let dir = tempdir().expect("tempdir");
        let auth_path = dir.path().join("auth.json");
        let mut auth = AuthStorage::load(auth_path).expect("load auth");
        auth.set(
            "anthropic",
            crate::auth::AuthCredential::ApiKey {
                key: "anthropic-key".to_string(),
            },
        );
        auth.set(
            "openai",
            crate::auth::AuthCredential::ApiKey {
                key: "openai-key".to_string(),
            },
        );

        let registry = ModelRegistry::load(&auth, None);
        let entry = registry
            .find("anthropic", "claude-sonnet-4-5")
            .expect("anthropic model in registry");
        let provider = providers::create_provider(&entry, None).expect("create anthropic provider");
        let tools = ToolRegistry::new(&[], std::path::Path::new("."), None);
        let agent = Agent::new(
            provider,
            tools,
            AgentConfig {
                system_prompt: None,
                max_tool_iterations: 50,
                stream_options: StreamOptions::default(),
                block_images: false,
                model_accepts_images: true,
                fail_closed_hooks: false,
                tool_approval: None,
                keyword_settings: None,
                max_time: None,
                cost_budget: None,
                turn_recovery: crate::turn_recovery::TurnRecoveryMode::default(),
                approval_state: None,
                bash_settings: None,
                secrets: None,
            },
        );

        let mut session = Session::in_memory();
        session.header.provider = Some("anthropic".to_string());
        session.header.model_id = Some("claude-sonnet-4-5".to_string());

        let agent_session = AgentSession::new(
            agent,
            Arc::new(Mutex::new(session)),
            false,
            ResolvedCompactionSettings::default(),
        )
        .with_model_registry(registry.clone())
        .with_auth_storage(auth.clone());

        let state = Arc::new(Mutex::new(AcpSessionState {
            agent_session: Some(AgentSessionHandle::from_session_with_listeners(
                agent_session,
                EventListeners::default(),
            )),
            available_models: registry.get_available(),
            cwd: PathBuf::from("."),
            config: Arc::new(Config::default()),
            plan_auto_approve: false,
            plan_models: planning::ModelRoles::default(),
            global_dir: PathBuf::from("."),
            mcp: None,
        }));
        (state, auth, registry)
    }

    #[test]
    fn resolve_set_model_target_accepts_explicit_provider_model() {
        let auth = AuthStorage::load(std::env::temp_dir().join("pi-acp-resolve-auth.json"))
            .expect("load auth");
        let registry = ModelRegistry::load(&auth, None);
        let params = json!({ "provider": "openai", "model": "gpt-5.5" });
        let (provider, model) =
            resolve_set_model_target(&params, &registry).expect("resolves explicit pair");
        assert_eq!(provider, "openai");
        assert_eq!(model, "gpt-5.5");
    }

    #[test]
    fn resolve_set_model_target_resolves_provider_from_bare_value() {
        // The issue #105 client sends `config=model value=gpt-5.5` (no provider).
        let auth = AuthStorage::load(std::env::temp_dir().join("pi-acp-resolve-auth2.json"))
            .expect("load auth");
        let registry = ModelRegistry::load(&auth, None);
        let params = json!({ "value": "gpt-5.5" });
        let (provider, model) =
            resolve_set_model_target(&params, &registry).expect("resolves bare value");
        assert_eq!(model, "gpt-5.5");
        assert_eq!(provider, "openai", "provider resolved from registry");
    }

    #[test]
    fn retired_extension_selector_cannot_be_reinterpreted_as_another_models_id() {
        let host = crate::models::ad_hoc_model_entry("openai", "retired-provider/chat")
            .expect("native namespace fixture");
        let mut extension = host.clone();
        extension.model.provider = "retired-provider".to_string();
        extension.model.id = "chat".to_string();
        let mut registry = ModelRegistry::from_entries_for_tests(vec![host]);
        registry.merge_extension_entries(vec![extension]).unwrap();
        let selector = json!({"value": "retired-provider/chat"});
        assert_eq!(
            resolve_set_model_target(&selector, &registry).unwrap(),
            ("retired-provider".to_string(), "chat".to_string()),
        );
        registry.merge_extension_registry(&[], Vec::new()).unwrap();
        assert!(registry.find_by_id("retired-provider/chat").is_some());
        assert!(resolve_set_model_target(&selector, &registry).is_err());
    }

    #[test]
    fn resolve_set_model_target_rejects_missing_model() {
        let auth = AuthStorage::load(std::env::temp_dir().join("pi-acp-resolve-auth3.json"))
            .expect("load auth");
        let registry = ModelRegistry::load(&auth, None);
        let err = resolve_set_model_target(&json!({}), &registry).expect_err("missing model");
        assert!(err.contains("Missing required parameter"), "got: {err}");
    }

    #[test]
    fn resolve_set_model_target_rejects_unknown_model() {
        let auth = AuthStorage::load(std::env::temp_dir().join("pi-acp-resolve-auth4.json"))
            .expect("load auth");
        let registry = ModelRegistry::load(&auth, None);
        let err = resolve_set_model_target(&json!({ "model": "totally-made-up-model" }), &registry)
            .expect_err("unknown model");
        assert!(err.contains("Unknown model"), "got: {err}");
    }

    #[test]
    fn parse_config_option_accepts_thinking_aliases() {
        for name in [
            "thought_level",
            "thinking_level",
            "thinking",
            "reasoning",
            "effort",
            "reasoning_effort",
        ] {
            let option =
                parse_config_option(name, &json!("off")).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(matches!(
                option,
                RuntimeConfigOption::ThinkingLevel(crate::model::ThinkingLevel::Off)
            ));
        }
    }

    #[test]
    fn parse_config_option_accepts_numeric_value() {
        let option = parse_config_option("effort", &json!(3)).expect("numeric level");
        assert!(matches!(
            option,
            RuntimeConfigOption::ThinkingLevel(crate::model::ThinkingLevel::High)
        ));
    }

    #[test]
    fn parse_config_option_rejects_unknown_option() {
        let err = parse_config_option("temperature", &json!(0.7)).expect_err("unknown option");
        assert!(
            err.contains("Unknown or non-runtime config option"),
            "got: {err}"
        );
        assert!(err.contains("require a new session"), "got: {err}");
    }

    #[test]
    fn parse_config_option_rejects_bad_thinking_value() {
        let err = parse_config_option("thought_level", &json!("ludicrous")).expect_err("bad value");
        assert!(err.contains("Invalid value"), "got: {err}");
    }

    #[test]
    fn apply_set_model_switches_provider_and_model() {
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        runtime.block_on(async {
            let cx = AgentCx::for_testing();
            let (state, _auth, _registry) = make_set_model_session_state();

            let (provider, model) = apply_set_model(&state, "openai", "gpt-4o", &cx)
                .await
                .expect("switch succeeds");
            assert_eq!(provider, "openai");
            assert_eq!(model, "gpt-4o");

            // The live agent now reports the new provider/model.
            let guard = state.lock(&cx).await.expect("lock state");
            let agent_session = guard.agent_session.as_ref().expect("session present");
            let active = agent_session.session().agent.provider();
            assert_eq!(active.name(), "openai");
            assert_eq!(active.model_id(), "gpt-4o");
        });
    }

    #[test]
    fn apply_set_config_option_applies_thinking_level() {
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        runtime.block_on(async {
            let cx = AgentCx::for_testing();
            let (state, _auth, _registry) = make_set_model_session_state();

            apply_set_config_option(
                &state,
                RuntimeConfigOption::ThinkingLevel(crate::model::ThinkingLevel::Off),
                &cx,
            )
            .await
            .expect("apply thinking level");

            let guard = state.lock(&cx).await.expect("lock state");
            let agent_session = guard.agent_session.as_ref().expect("session present");
            assert_eq!(
                agent_session
                    .session()
                    .agent
                    .stream_options()
                    .thinking_level,
                Some(crate::model::ThinkingLevel::Off)
            );
        });
    }

    #[test]
    fn apply_set_model_rejects_unknown_model() {
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        runtime.block_on(async {
            let cx = AgentCx::for_testing();
            let (state, _auth, _registry) = make_set_model_session_state();

            // Provider exists but the model id is not in the registry → the
            // underlying set_provider_model rejects the switch.
            let err = apply_set_model(&state, "openai", "no-such-model", &cx)
                .await
                .expect_err("unknown model rejected");
            assert!(
                err.contains("switch") || err.contains("Unable") || err.contains("Unknown"),
                "got: {err}"
            );

            // Active model is unchanged after a failed switch.
            let guard = state.lock(&cx).await.expect("lock state");
            let agent_session = guard.agent_session.as_ref().expect("session present");
            assert_eq!(agent_session.session().agent.provider().name(), "anthropic");
        });
    }
}

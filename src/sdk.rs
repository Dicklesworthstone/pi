//! Stable SDK-facing API surface for embedding Pi as a library.
//!
//! This module is the supported entry point for external library consumers.
//! Prefer importing from `pi::sdk` instead of deep internal modules.
//!
//! # Examples
//!
//! ```rust
//! use pi::sdk::{AgentEvent, Message, ToolDefinition};
//!
//! let _events: Vec<AgentEvent> = Vec::new();
//! let _messages: Vec<Message> = Vec::new();
//! let _tools: Vec<ToolDefinition> = Vec::new();
//! ```
//!
//! Internal implementation types are intentionally not part of this surface.
//!
//! ```compile_fail
//! use pi::sdk::RpcSharedState;
//! ```

mod extension_bootstrap;
mod recovery;

use crate::agent::SessionEditSnapshot;
use crate::app;
use crate::auth::AuthStorage;
use crate::cli::Cli;
use crate::models::default_models_path;
use crate::provider::ThinkingBudgets;
use crate::providers;
use clap::Parser;
use futures::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub use crate::agent::{
    AbortHandle, AbortSignal, Agent, AgentConfig, AgentEvent, AgentSession, QueueMode,
};
pub use crate::agent_cx::AgentCx;
pub use crate::approval::{ApprovalMode, ApprovalState};
pub use crate::ask::{AskAnswer, AskResponse};
pub use crate::compaction::{
    AutoCompactionMethod, CompactionReader, ManualCompactionMode, ResolvedCompactionSettings,
};
pub use crate::config::Config;
pub use crate::error::{Error, Result};
pub use crate::extension_dispatcher::ExtensionUiHandler;
pub use crate::extensions::{
    ExtensionManager, ExtensionPolicy, ExtensionRegion, ExtensionUiRequest, ExtensionUiResponse,
};
pub use crate::model::ThinkingLevel;
pub use crate::model::{
    AssistantMessage, AssistantMessageEvent, ContentBlock, Cost, CustomMessage, ImageContent,
    MediaContent, Message, StopDetails, StopReason, StreamEvent, StreamUpdate, TextContent,
    ThinkingContent, ToolCall, ToolResultMessage, Usage, UserContent, UserMessage,
};
pub use crate::models::{ModelEntry, ModelRegistry};
pub use crate::plan::{PlanChange, PlanMode, PlanPersistence, SessionPlanReview};
pub use crate::provider::{
    Context as ProviderContext, InputType, Model, ModelCost, Provider, ProviderCapabilities,
    StreamOptions, ThinkingBudgets as ProviderThinkingBudgets, ToolDef,
};
pub use crate::session::{Session, edit_fork_content};
pub use crate::tools::{Tool, ToolOutput, ToolRegistry, ToolUpdate};

/// Stable alias for model-exposed tool schema definitions.
pub type ToolDefinition = ToolDef;

// ============================================================================
// Tool Factory Functions
// ============================================================================

use crate::tools::{
    BashTool, EditTool, FindTool, GrepTool, HashlineEditTool, LsTool, ReadTool, WriteTool,
};

/// Built-in tool names included in the default non-delegating SDK registry.
///
/// The opt-in `subagent` tool is configured through the CLI/session delegation
/// surface and is intentionally not constructed by [`create_all_tools`].
pub const BUILTIN_TOOL_NAMES: &[&str] = &[
    "read",
    "bash",
    "edit",
    "write",
    "grep",
    "find",
    "ls",
    "hashline_edit",
];

/// Create a read tool configured for `cwd`.
pub fn create_read_tool(cwd: &Path) -> Box<dyn Tool> {
    Box::new(ReadTool::new(cwd))
}

/// Create a bash tool configured for `cwd`.
pub fn create_bash_tool(cwd: &Path) -> Box<dyn Tool> {
    Box::new(BashTool::new(cwd))
}

/// Create an edit tool configured for `cwd`.
pub fn create_edit_tool(cwd: &Path) -> Box<dyn Tool> {
    Box::new(EditTool::new(cwd))
}

/// Create a write tool configured for `cwd`.
pub fn create_write_tool(cwd: &Path) -> Box<dyn Tool> {
    Box::new(WriteTool::new(cwd))
}

/// Create a grep tool configured for `cwd`.
pub fn create_grep_tool(cwd: &Path) -> Box<dyn Tool> {
    Box::new(GrepTool::new(cwd))
}

/// Create a find tool configured for `cwd`.
pub fn create_find_tool(cwd: &Path) -> Box<dyn Tool> {
    Box::new(FindTool::new(cwd))
}

/// Create an ls tool configured for `cwd`.
pub fn create_ls_tool(cwd: &Path) -> Box<dyn Tool> {
    Box::new(LsTool::new(cwd))
}

/// Create a hashline edit tool configured for `cwd`.
pub fn create_hashline_edit_tool(cwd: &Path) -> Box<dyn Tool> {
    Box::new(HashlineEditTool::new(cwd))
}

/// Create the default non-delegating built-in tools configured for `cwd`.
pub fn create_all_tools(cwd: &Path) -> Vec<Box<dyn Tool>> {
    vec![
        create_read_tool(cwd),
        create_bash_tool(cwd),
        create_edit_tool(cwd),
        create_write_tool(cwd),
        create_grep_tool(cwd),
        create_find_tool(cwd),
        create_ls_tool(cwd),
        create_hashline_edit_tool(cwd),
    ]
}

/// Convert a [`Tool`] into its [`ToolDefinition`] schema.
pub fn tool_to_definition(tool: &dyn Tool) -> ToolDefinition {
    ToolDefinition {
        name: tool.name().to_string(),
        description: tool.description().to_string(),
        parameters: tool.parameters(),
    }
}

/// Return schemas for the default non-delegating built-in tools.
pub fn all_tool_definitions(cwd: &Path) -> Vec<ToolDefinition> {
    create_all_tools(cwd)
        .iter()
        .map(|t| tool_to_definition(t.as_ref()))
        .collect()
}

// ============================================================================
// Streaming Callbacks and Tool Hooks
// ============================================================================

/// Opaque identifier for an event subscription.
///
/// Returned by [`AgentSessionHandle::subscribe`] and used to remove the
/// listener via [`AgentSessionHandle::unsubscribe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SubscriptionId(u64);

/// Callback invoked when a tool execution starts.
///
/// Arguments: `(tool_name, input_args)`.
pub type OnToolStart = Arc<dyn Fn(&str, &Value) + Send + Sync>;

/// Callback invoked when a tool execution ends.
///
/// Arguments: `(tool_name, output, is_error)`.
pub type OnToolEnd = Arc<dyn Fn(&str, &ToolOutput, bool) + Send + Sync>;

/// Callback invoked for assistant content events and each completed response.
///
/// Native incremental updates retain their raw event variants. If an update
/// contains state that those events cannot reconstruct, the hook receives
/// authoritative `Snapshot` events for the rest of that response.
///
/// Terminals include the response's stop reason and assistant payload and arrive
/// before the matching generic message-end event, including turns generated by
/// an extension command or shortcut. A terminal reports response completion;
/// the logical agent-end event still owns the later persistence outcome.
pub type OnStreamEvent = Arc<dyn Fn(&StreamEvent) + Send + Sync>;

/// Complete the typed stream hook without changing generic events or
/// extension observations. Explicit terminal updates (notably cancellation)
/// already reach the typed hook; synthesize only a missing MessageEnd terminal.
#[derive(Default)]
struct StreamTerminalForwarder {
    terminal_seen: AtomicBool,
}

impl StreamTerminalForwarder {
    fn missing_terminal(&self, event: &AgentEvent) -> Option<StreamEvent> {
        use crate::model::AssistantMessageEvent;

        match event {
            AgentEvent::MessageStart {
                message: Message::Assistant(_),
            } => {
                self.terminal_seen.store(false, Ordering::SeqCst);
                None
            }
            AgentEvent::MessageUpdate {
                assistant_message_event:
                    AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. },
                ..
            } => {
                self.terminal_seen.store(true, Ordering::SeqCst);
                None
            }
            AgentEvent::MessageEnd {
                message: Message::Assistant(message),
            } => {
                if self.terminal_seen.swap(true, Ordering::SeqCst) {
                    return None;
                }
                let reason = message.stop_reason;
                if matches!(reason, StopReason::Error | StopReason::Aborted) {
                    Some(StreamEvent::Error {
                        reason,
                        error: (**message).clone(),
                    })
                } else {
                    Some(StreamEvent::Done {
                        reason,
                        message: (**message).clone(),
                    })
                }
            }
            _ => None,
        }
    }
}

pub type EventSubscriber = Arc<dyn Fn(AgentEvent) + Send + Sync>;
type EventSubscribers = HashMap<SubscriptionId, EventSubscriber>;

/// Collection of session-level event listeners.
///
/// These are registered once and invoked for every prompt throughout the
/// session lifetime, in contrast to per-prompt callbacks on
/// [`AgentSessionHandle::prompt`].
#[derive(Clone, Default)]
pub struct EventListeners {
    next_id: Arc<AtomicU64>,
    subscribers: Arc<std::sync::Mutex<EventSubscribers>>,
    pub on_tool_start: Option<OnToolStart>,
    pub on_tool_end: Option<OnToolEnd>,
    pub on_stream_event: Option<OnStreamEvent>,
}

impl EventListeners {
    fn new() -> Self {
        Self {
            next_id: Arc::new(AtomicU64::new(1)),
            subscribers: Arc::new(std::sync::Mutex::new(HashMap::new())),
            on_tool_start: None,
            on_tool_end: None,
            on_stream_event: None,
        }
    }

    /// Register a session-level event listener.
    pub fn subscribe(&self, listener: EventSubscriber) -> SubscriptionId {
        let id = SubscriptionId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let mut subs = self
            .subscribers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        subs.insert(id, listener);
        id
    }

    /// Remove a previously registered listener.
    pub fn unsubscribe(&self, id: SubscriptionId) -> bool {
        let mut subs = self
            .subscribers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        subs.remove(&id).is_some()
    }

    /// Dispatch an [`AgentEvent`] to all registered subscribers.
    pub fn notify(&self, event: &AgentEvent) {
        let listeners: Vec<_> = {
            let subs = self
                .subscribers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            subs.values().cloned().collect()
        };
        for listener in listeners {
            listener(event.clone());
        }
    }

    /// Dispatch tool-start to the typed hook (if set).
    pub fn notify_tool_start(&self, tool_name: &str, args: &Value) {
        if let Some(cb) = &self.on_tool_start {
            cb(tool_name, args);
        }
    }

    /// Dispatch tool-end to the typed hook (if set).
    pub fn notify_tool_end(&self, tool_name: &str, output: &ToolOutput, is_error: bool) {
        if let Some(cb) = &self.on_tool_end {
            cb(tool_name, output, is_error);
        }
    }

    /// Dispatch a raw stream event (if hook is set).
    pub fn notify_stream_event(&self, event: &StreamEvent) {
        if let Some(cb) = &self.on_stream_event {
            cb(event);
        }
    }
}

impl std::fmt::Debug for EventListeners {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = self.subscribers.lock().map_or(0, |s| s.len());
        let next_id = self.next_id.load(Ordering::Relaxed);
        f.debug_struct("EventListeners")
            .field("subscriber_count", &count)
            .field("next_id", &next_id)
            .field("has_on_tool_start", &self.on_tool_start.is_some())
            .field("has_on_tool_end", &self.on_tool_end.is_some())
            .field("has_on_stream_event", &self.on_stream_event.is_some())
            .finish()
    }
}

/// MCP discovery inputs for one SDK-owned session.
#[derive(Debug, Clone, Default)]
pub struct McpSessionOptions {
    /// Explicit MCP configuration files, ordered after discovered project and
    /// global configuration in the same way as CLI `--mcp-config` values.
    pub config_paths: Vec<PathBuf>,
    /// Optional global directory override. Embedders and tests can keep trust
    /// state isolated; normal CLI callers use [`Config::global_dir`].
    pub global_dir: Option<PathBuf>,
}

/// What a session needs to walk a configured fallback chain.
///
/// Print mode and the RPC server each resolve these from their own plumbing —
/// `FailoverResolution` and `RpcOptions` respectively. An SDK session has
/// neither, so an embedder supplies them here (bd-u2qv4).
#[derive(Clone)]
pub struct FailoverOptions {
    /// `retry.fallbackChains`: a role name or exact `provider/model` spec
    /// mapped to the ordered fallbacks that follow it.
    pub chains: std::collections::HashMap<String, Vec<String>>,
    /// Models a chain spec can resolve against. A well-formed spec that names
    /// nothing here still resolves to an ad-hoc entry.
    pub available_models: Vec<crate::models::ModelEntry>,
    /// Credential store consulted per candidate. An entry with no usable
    /// credential is skipped rather than installed: failing over into an auth
    /// error is strictly worse than the quota error that started it.
    pub auth: crate::auth::AuthStorage,
    /// An explicit `--api-key` equivalent, which pins and never rotates.
    pub cli_api_key: Option<String>,
    /// Seconds before the primary may be used again after a swap.
    pub cooldown_secs: u64,
}

impl FailoverOptions {
    /// Read the chain configuration out of a [`Config`], with the models and
    /// credentials the caller already has.
    ///
    /// `None` when no fallback chain is configured, which is the same condition
    /// under which both existing surfaces decline to fail over.
    #[must_use]
    pub fn from_config(
        config: &Config,
        available_models: Vec<crate::models::ModelEntry>,
        auth: crate::auth::AuthStorage,
        cli_api_key: Option<String>,
    ) -> Option<Self> {
        let chains = config
            .retry
            .as_ref()
            .and_then(|retry| retry.fallback_chains.as_ref())?
            .clone();
        Some(Self {
            chains,
            available_models,
            auth,
            cli_api_key,
            cooldown_secs: config.failover_cooldown_secs(),
        })
    }
}

/// SDK session construction options.
///
/// These options provide the programmatic equivalent of the core CLI startup
/// path used in `src/main.rs`.
// Independent on/off toggles mirroring CLI flags; an enum or builder state
// machine would obscure the flag-to-field mapping.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone)]
pub struct SessionOptions {
    pub provider: Option<String>,
    pub model: Option<String>,
    /// Ordered model patterns, including optional `:thinking` suffixes, as
    /// supplied by `--models`. `None` uses the matching workspace scope or
    /// configured enabled models; an empty vector explicitly clears that scope.
    pub model_scope: Option<Vec<String>>,
    pub api_key: Option<String>,
    pub thinking: Option<crate::model::ThinkingLevel>,
    /// One-shot handoff after planning and the first successful project edit.
    /// Explicitly opt in for this session; resumed sessions never re-arm it
    /// from saved history. The destination must be registered and authenticated.
    pub prewalk: Option<crate::prewalk::PrewalkTarget>,
    pub system_prompt: Option<String>,
    pub append_system_prompt: Option<String>,
    /// Built-in selection. `None` uses defaults plus optional tools enabled by
    /// trusted settings. A nonempty vector overrides that selection; an empty
    /// vector disables all built-ins, including configuration-driven tools.
    ///
    /// Explicit extensions and MCP tools remain available. A custom
    /// [`ToolFactory`] controls its own registry; [`default_tool_registry`]
    /// with an empty list retains the disabled-builtins policy.
    /// Plan entry and checkpoint restoration report `PLAN_TOOLS_DISABLED`
    /// under that policy; opening a saved conversation remains available.
    pub enabled_tools: Option<Vec<String>>,
    /// Per-session override for `out://` interim replies. `None` uses loaded
    /// configuration; SDK/noninteractive sessions default to disabled.
    /// Child agents always reject these replies, even when explicitly enabled.
    pub out_enabled: Option<bool>,
    /// Host surface default for `out://` replies, used only when both
    /// `out_enabled` and loaded configuration leave the setting unset.
    /// Interactive hosts enable this; SDK/noninteractive hosts default to false.
    pub out_default_enabled: bool,
    /// Primary workspace for a new session. When resuming, an explicit value
    /// must identify the saved workspace; omitting it selects the session's
    /// latest workdir attachment rather than the caller's process cwd.
    pub working_directory: Option<PathBuf>,
    /// Whether project-local configuration under the working directory may
    /// be loaded. Programmatic callers default to fail-closed; CLI hosts pass
    /// the decision produced by `workspace_trust::establish`.
    pub workspace_trusted: bool,
    /// Launch admission for hosts that reuse discovered project resources.
    /// When present, this guard revalidates before initialization and its
    /// original decision takes precedence over `workspace_trusted`. Omit it
    /// to retain the explicit trust contract for programmatic callers.
    pub workspace_trust_guard: Option<crate::workspace_trust::WorkspaceTrustGuard>,
    pub no_session: bool,
    pub session_path: Option<PathBuf>,
    pub session_dir: Option<PathBuf>,
    /// Optional override for the package directory (`PI_PACKAGE_DIR`
    /// equivalent) used for prompt documentation discovery. Relative values
    /// are resolved against the session's working directory so advertised
    /// paths stay readable through the same roots the tools use (bd-jtehj).
    pub package_dir: Option<PathBuf>,
    pub extension_paths: Vec<PathBuf>,
    pub extension_policy: Option<String>,
    pub repair_policy: Option<String>,
    /// Pre-parsed extension CLI flags to apply to this session's live runtime
    /// after extension registration and before dependent startup bridges.
    pub extension_flags: Vec<crate::cli::ExtensionCliFlag>,
    pub include_cwd_in_prompt: bool,
    /// The "available skills" block for the system prompt, as the CLI host
    /// renders it from its resource loader (`--no-skills`, trust and the
    /// read-tool rule applied). `None` lists no skills, which is what an
    /// embedder that loads no skills gets.
    pub skills_prompt: Option<String>,
    /// `--no-context-files` (gh #216): the host owns the whole prompt, so no
    /// AGENTS.md / CLAUDE.md and no foreign workspace rules are loaded.
    pub no_context_files: bool,
    pub max_tool_iterations: usize,
    /// Wall-clock run limit, checked at agent turn boundaries. An admitted
    /// provider/tool call finishes before the agent emits its time-cap marker
    /// and saves the turn. `None` keeps the run unbounded; zero stops before
    /// the first provider call. Mirrors the CLI's `--max-time` option.
    pub max_time: Option<Duration>,

    /// Positive finite USD warning/cap overrides for the shared session tree.
    pub warn_cost: Option<f64>,
    pub max_cost: Option<f64>,
    /// Share a parent account with an embedded child, or preserve a live account
    /// across a same-session rebuild. Native child processes inherit theirs.
    pub cost_budget: Option<crate::cost::CostBudget>,

    /// Provider retry for turns driven through this session.
    ///
    /// `None` — the default — returns a transient provider failure to the
    /// caller unchanged. `Some(policy)` applies to ordinary and abort-aware
    /// prompts and continuations alike, including `SessionTransport::InProcess`.
    ///
    /// The shared policy in [`crate::failover`] is also used by print mode and
    /// RPC. [`crate::failover::RetryPolicy::from_config`] reads it from
    /// configuration and yields `None` when the user has turned retry off.
    ///
    /// Retry alone. Walking a configured fallback CHAIN additionally needs
    /// [`SessionOptions::failover`].
    pub retry: Option<crate::failover::RetryPolicy>,

    /// Cross-model failover for turns driven through this session.
    ///
    /// `None` — the default — leaves a configured `retry.fallbackChains` inert,
    /// which is what both interactive stacks did: the chain the user configured
    /// never ran on the surface they configured it for, while the identical
    /// request in print mode or over RPC walked it (bd-u2qv4).
    ///
    /// Requires [`SessionOptions::retry`] as well. Failover happens when the
    /// same-provider retry budget is spent, so with no retry policy there is no
    /// point at which the chain would be consulted.
    pub failover: Option<FailoverOptions>,

    /// Opt in to MCP discovery for this SDK session.
    ///
    /// The manager is constructed inside [`create_agent_session`] so the
    /// session's own extension runtime can register contributed servers before
    /// the single connect-and-mount pass. This avoids cross-wiring tools from
    /// a different, already-dropped session (bd-vjfol).
    pub mcp: Option<McpSessionOptions>,
    /// The advisor (bd-cv653.3.3): a second model that reviews each turn.
    /// `None` — the default — runs no advisor. Each session built from these
    /// options gets its own runtime (fresh guard and failure count).
    pub advisor: Option<crate::advisor::AdvisorOptions>,
    /// Runtime this session dispatches background work on.
    ///
    /// Required for extension observation events to reach extensions at all:
    /// `EventCoalescer` spawns its batched dispatch onto a runtime, so without
    /// a handle the SDK path can build a coalescer that never fires. That was
    /// bd-82331 — the default interactive stack delivered lifecycle events and
    /// nothing else, silently, because no surface on this path supplied one.
    ///
    /// Omitting it while extensions are loaded makes
    /// [`create_agent_session`] build a runtime for the session and say so at
    /// debug on `pi::sdk`, so observation events still arrive (bd-8rvry). That
    /// runtime lives on the returned handle and is shut down with it. Supply
    /// one whenever the host already has a runtime: sharing it is cheaper than
    /// the four worker threads the fallback starts, and it keeps extension
    /// dispatch on the same executor as the rest of the host's work.
    ///
    /// Omitting it with no extensions loaded costs nothing and is the normal
    /// case for an embedder that does not use them.
    pub runtime_handle: Option<asupersync::runtime::RuntimeHandle>,

    /// Optional factory for the session's [`ToolRegistry`].
    ///
    /// When `None` (the default), [`create_agent_session`] builds the
    /// built-in tool set from [`SessionOptions::enabled_tools`] and applies
    /// the session's workspace admission to project agent definitions.
    ///
    /// Setting this lets a downstream embedder layer custom tools onto
    /// the registry: approval-gated wrappers around the built-ins, a
    /// read-only "plan mode" subset, a `Task` tool that spawns nested
    /// sandboxed sessions, etc. Implement [`ToolFactory`] on your own
    /// `Send + Sync` type and call [`default_tool_registry`] from inside
    /// it to inherit the current built-in resolution rules. That baseline
    /// helper excludes project agent definitions; a factory must retain its
    /// own admission to opt into them with [`ToolRegistry::with_workspace_trust`].
    /// [`ToolFactory::create_tool_registry_with_context`] supplies the SDK's
    /// effective admission and session resources without capturing stale values.
    /// Use [`ExplicitBuiltinTools`] to suppress automatic built-in additions.
    ///
    /// Wrapped in `Arc` because [`SessionOptions`] is cloned through
    /// the session-handle pipeline and the factory may need to outlive
    /// the options struct.
    pub tool_factory: Option<Arc<dyn ToolFactory>>,

    /// Optional multi-root workspace handle (bd-cv653.3.12). When set, the
    /// session's tool registry confines paths to primary + additional roots
    /// and `/add-dir` // `/remove-dir` mutate the shared set live.
    /// When omitted on resume, saved additional roots are restored if they
    /// still exist; unavailable roots are reported and skipped.
    pub workspace: Option<crate::workspace::WorkspaceHandle>,

    /// Undo history for the default registry's `write`, `edit` and
    /// `hashline_edit` (bd-cv653.3.13). `None` starts an empty in-memory recorder.
    /// Supply [`crate::undo::FileMutationRecorder::for_session`] or
    /// [`crate::undo::FileMutationRecorder::open_journal`] for durable history.
    /// A host rebuilding the same live conversation passes the same recorder
    /// so `/undo` keeps working across the rebuild. Durable hosts use a distinct
    /// recorder and session identifier for a new conversation or fork.
    /// [`ExplicitBuiltinTools`] uses it;
    /// custom factories can opt in through [`ToolFactoryContext`].
    pub mutation_recorder: Option<Arc<crate::undo::FileMutationRecorder>>,

    /// Session-level event listener invoked for every [`AgentEvent`].
    ///
    /// Unlike the per-prompt callback passed to [`AgentSessionHandle::prompt`],
    /// this fires for all prompts throughout the session lifetime.
    pub on_event: Option<Arc<dyn Fn(AgentEvent) + Send + Sync>>,

    /// Typed callback invoked when tool execution starts.
    pub on_tool_start: Option<OnToolStart>,

    /// Typed callback invoked when tool execution ends.
    pub on_tool_end: Option<OnToolEnd>,

    /// Callback for raw provider [`StreamEvent`]s.
    pub on_stream_event: Option<OnStreamEvent>,

    /// Optional UI handler bridging extension UI requests (including
    /// capability prompts) to the host application.
    ///
    /// In interactive mode the TUI answers these prompts; without a handler,
    /// SDK sessions keep the historical fail-closed behavior: extension UI
    /// requests error out and capability prompts resolve to deny.
    ///
    /// Only consulted when [`SessionOptions::extension_paths`] loads at least
    /// one extension. A capability prompt arrives as a `"confirm"` request;
    /// respond with `value: Value::Bool(allow)` for the default persistence
    /// behavior, or `value: json!({"allow": bool, "persist": bool})` to
    /// control whether the decision is persisted across sessions
    /// (`persist: false` keeps it scoped to this session).
    pub extension_ui_handler: Option<Arc<dyn ExtensionUiHandler>>,

    /// Whether extension capability prompt decisions are persisted to the
    /// on-disk permission store (`~/.pi/extension-permissions.json`).
    ///
    /// `true` (the default) matches the CLI/TUI behavior. `false` scopes all
    /// prompt decisions for this session to the in-memory cache, unless an
    /// individual handler response overrides with `persist: true`.
    pub persist_extension_permissions: bool,

    /// Optional per-session compaction settings override.
    ///
    /// When `Some`, the settings are used verbatim for this session. When
    /// `None` (the default), settings derive from the global config and the
    /// selected model's context window exactly as before. Either way the
    /// settings are fixed at session creation: a later
    /// [`AgentSessionHandle::set_model`] does not re-derive them (in
    /// particular, `context_window_tokens` is not updated to the new model's
    /// window).
    pub compaction_settings: Option<ResolvedCompactionSettings>,

    /// Graduated approval gating for this session (issue #196).
    ///
    /// When `Some`, tool calls are evaluated against the mode
    /// (`ask`/`write`/`yolo`) exactly as in the classic CLI stack. Calls that
    /// require approval are routed to [`SessionOptions::tool_approval`] when
    /// set; otherwise, when the session's ask tool is enabled, an approval
    /// card is bridged through the interactive ask surface
    /// ([`crate::ask::approval_handler_via_ask`]). With neither available the
    /// call is denied with an explicit reason (fail closed).
    ///
    /// `None` (the default) preserves the historical SDK behavior: no
    /// approval gating.
    pub approval_state: Option<crate::approval::ApprovalState>,

    /// Explicit tool-approval prompt handler.
    ///
    /// Takes precedence over the ask-surface bridge that
    /// [`SessionOptions::approval_state`] would otherwise install. Only
    /// consulted for calls that `approval_state` gates (or, matching
    /// `AgentConfig` semantics, for every tool call when `approval_state` is
    /// `None`).
    pub tool_approval: Option<crate::agent::ToolApprovalHandler>,

    /// One-shot pre-initialized startup state handed from `main` into the
    /// default FTUI launch (`bd-2crrf`), avoiding duplicate disk/network OAuth
    /// token refreshes on startup while allowing subsequent `/new` and
    /// `/resume` template clones to reload fresh disk state.
    #[doc(hidden)]
    pub startup_bootstrap: Arc<Mutex<Option<SdkStartupBootstrap>>>,
}

#[doc(hidden)]
#[derive(Clone)]
pub struct SdkStartupBootstrap {
    pub config: Config,
    pub auth: AuthStorage,
    pub oauth_refresh: crate::auth::OAuthRefreshReport,
    pub model_registry: ModelRegistry,
}

impl SessionOptions {
    #[doc(hidden)]
    pub fn set_startup_bootstrap(&mut self, bootstrap: SdkStartupBootstrap) {
        self.startup_bootstrap = Arc::new(Mutex::new(Some(bootstrap)));
    }

    fn take_startup_bootstrap(&self) -> Option<SdkStartupBootstrap> {
        self.startup_bootstrap
            .lock()
            .ok()
            .and_then(|mut guard| guard.take())
    }
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            provider: None,
            model: None,
            model_scope: None,
            api_key: None,
            thinking: None,
            prewalk: None,
            system_prompt: None,
            append_system_prompt: None,
            enabled_tools: None,
            out_enabled: None,
            out_default_enabled: false,
            working_directory: None,
            workspace_trusted: false,
            workspace_trust_guard: None,
            package_dir: None,
            no_session: true,
            session_path: None,
            session_dir: None,
            extension_paths: Vec::new(),
            extension_policy: None,
            extension_flags: Vec::new(),
            tool_factory: None,
            workspace: None,
            mutation_recorder: None,
            repair_policy: None,
            include_cwd_in_prompt: true,
            skills_prompt: None,
            no_context_files: false,
            max_tool_iterations: crate::agent::resolved_max_tool_iterations_default(),
            max_time: None,
            warn_cost: None,
            max_cost: None,
            cost_budget: None,
            retry: None,
            failover: None,
            mcp: None,
            advisor: None,
            runtime_handle: None,
            on_event: None,
            on_tool_start: None,
            on_tool_end: None,
            on_stream_event: None,
            extension_ui_handler: None,
            persist_extension_permissions: true,
            compaction_settings: None,
            approval_state: None,
            tool_approval: None,
            startup_bootstrap: Arc::new(Mutex::new(None)),
        }
    }
}

/// Hook for assembling the session's [`ToolRegistry`].
///
/// Attach an `Arc<dyn ToolFactory>` to [`SessionOptions::tool_factory`]
/// to inject custom tools, wrap the built-ins, or restrict the active
/// set. The factory runs once during [`create_agent_session`], after
/// the tool-name allowlist has been resolved from
/// [`SessionOptions::enabled_tools`].
///
/// To layer on top of the existing built-ins instead of starting from
/// scratch, call [`default_tool_registry`] from inside your impl and
/// register additional tools (or wrap existing ones) on the returned
/// registry.
pub trait ToolFactory: Send + Sync {
    /// Build the registry for a new session.
    ///
    /// - `enabled` is the resolved tool-name allowlist: an explicit
    ///   [`SessionOptions::enabled_tools`] list, or defaults plus trusted
    ///   optional-tool settings when no list was supplied.
    /// - `cwd` is the working directory the session opened in.
    /// - `config` is pi's loaded [`Config`], passed through so custom
    ///   tools can read settings such as `block_images` without
    ///   duplicating the config-loading logic. Receiving configuration does
    ///   not grant workspace trust; the factory owns any explicit admission
    ///   it supplies to [`ToolRegistry::with_workspace_trust`].
    fn create_tool_registry(&self, enabled: &[&str], cwd: &Path, config: &Config) -> ToolRegistry;

    /// Build the registry with the SDK's resolved session admission.
    ///
    /// The default preserves existing factories' behavior. Override this to
    /// share the session's workspace, undo recorder, and workspace admission
    /// when constructing built-ins.
    fn create_tool_registry_with_context(
        &self,
        enabled: &[&str],
        cwd: &Path,
        config: &Config,
        _context: &ToolFactoryContext<'_>,
    ) -> ToolRegistry {
        self.create_tool_registry(enabled, cwd, config)
    }
}

/// Session resources and admission resolved by the SDK before a factory runs.
///
/// The references describe the current session, including a resumed workspace.
/// Receiving this context does not change an existing factory's behavior.
#[non_exhaustive]
pub struct ToolFactoryContext<'a> {
    /// Caller-supplied undo recorder; built-in factories create a default when absent.
    pub mutation_recorder: Option<&'a Arc<crate::undo::FileMutationRecorder>>,
    /// The workspace shared by this session's tools.
    pub workspace: Option<&'a crate::workspace::WorkspaceHandle>,
    /// Effective admission after validating the session's workspace guard.
    pub workspace_trusted: bool,
    /// The guard that continues to constrain project-controlled resources.
    pub workspace_trust_guard: Option<&'a crate::workspace_trust::WorkspaceTrustGuard>,
}

impl ToolFactoryContext<'_> {
    fn explicit_builtin_registry(
        &self,
        enabled: &[&str],
        cwd: &Path,
        config: &Config,
    ) -> ToolRegistry {
        if enabled.is_empty() {
            return ToolRegistry::without_builtins(Some(config));
        }
        ToolRegistry::with_builtin_tool_policy(
            enabled,
            cwd,
            Some(config),
            Some(self.mutation_recorder.cloned().unwrap_or_default()),
            self.workspace,
            self.workspace_trusted,
            self.workspace_trust_guard,
            false,
        )
    }
}

/// Construct only built-ins in the already resolved enabled-tool list.
///
/// Install this in [`SessionOptions::tool_factory`] to suppress automatic
/// built-in additions while preserving the SDK's workspace and undo support.
/// Configured optional-tool flags still contribute to the resolved list when
/// [`SessionOptions::enabled_tools`] is `None`. A derived `xdev` dispatcher may
/// expose the admitted discoverable tools. Extensions and MCP retain their
/// separate admission paths.
#[derive(Debug, Default)]
pub struct ExplicitBuiltinTools;

impl ToolFactory for ExplicitBuiltinTools {
    fn create_tool_registry(&self, enabled: &[&str], cwd: &Path, config: &Config) -> ToolRegistry {
        let context = ToolFactoryContext {
            mutation_recorder: None,
            workspace: None,
            workspace_trusted: false,
            workspace_trust_guard: None,
        };
        self.create_tool_registry_with_context(enabled, cwd, config, &context)
    }

    fn create_tool_registry_with_context(
        &self,
        enabled: &[&str],
        cwd: &Path,
        config: &Config,
        context: &ToolFactoryContext<'_>,
    ) -> ToolRegistry {
        context.explicit_builtin_registry(enabled, cwd, config)
    }
}

/// Build the standard built-in registry without project agent definitions.
///
/// This helper has no workspace admission. Global and bundled agent profiles
/// remain available when `subagent` is selected; hosts that explicitly admit
/// project profiles can use [`ToolRegistry::with_workspace_trust`]. The SDK's
/// default construction passes its effective session admission to that method.
///
/// Useful inside a [`ToolFactory`] impl when you want to start from
/// the standard built-in tool set and then layer custom tools on top
/// (e.g. wrap each tool with an approval gate, or add a `Task` tool
/// that spawns a nested session).
pub fn default_tool_registry(enabled: &[&str], cwd: &Path, config: &Config) -> ToolRegistry {
    if enabled.is_empty() {
        ToolRegistry::without_builtins(Some(config))
    } else {
        ToolRegistry::new(enabled, cwd, Some(config))
    }
}

/// Lightweight handle for programmatic embedding.
///
/// This wraps `AgentSession` and exposes high-level request methods while still
/// allowing access to the underlying session when needed.
///
/// Session-level event listeners can be registered via [`Self::subscribe`] or
/// by providing callbacks on [`SessionOptions`].  These fire for **every**
/// prompt, in addition to the per-prompt `on_event` callback.
pub struct AgentSessionHandle {
    session: AgentSession,
    listeners: EventListeners,
    /// Ask tool handle when the session enabled it (bd-cv653.3.8). `AskTool`
    /// is `Clone` over shared state, so a host can install a channel UI and
    /// resolve pending cards via `respond_ui` — without it the tool falls
    /// back to its non-interactive policy.
    ask_tool: Option<crate::ask::AskTool>,
    /// Multi-root workspace handle when the session was created with one
    /// (bd-cv653.3.12). Clones share the live root set.
    workspace: Option<crate::workspace::WorkspaceHandle>,
    /// Attachment policy from the same admitted configuration that built the
    /// session's tools. Frontends must replace this snapshot with the session,
    /// rather than retaining launch-time limits after `/reload`.
    file_argument_options: crate::tools::FileArgumentOptions,
    /// Provider retry policy for turns driven through this handle, from
    /// [`SessionOptions::retry`]. `None` is the historical behaviour: a
    /// transient failure goes straight back to the caller.
    retry: Option<crate::failover::RetryPolicy>,
    /// Chain configuration for turns driven through this handle, from
    /// [`SessionOptions::failover`]. Behind an `Arc` so a turn can hold it
    /// while the session itself is mutated by a swap.
    failover: Option<Arc<FailoverOptions>>,
    /// Where the chain walk left off, what to return to, and when the cooldown
    /// on returning started. Per-process, matching both existing surfaces.
    failover_state: crate::failover::FailoverState,
    /// Optional shared live credential store consulted dynamically during
    /// failover and primary restoration so `/login` and `/logout` update
    /// fallback eligibility immediately without restarting `pi`.
    shared_auth: Option<Arc<Mutex<(u64, crate::auth::AuthStorage)>>>,
    shared_auth_epoch: u64,
    /// Runtime this session built for itself because extensions were loaded and
    /// the embedder supplied no [`SessionOptions::runtime_handle`] (bd-8rvry).
    ///
    /// Held only to keep it alive: the session uses it through the handle
    /// installed on [`AgentSession`]. `None` is the common case — either the
    /// embedder supplied a runtime, or no extension is loaded to observe with.
    /// Dropping this handle shuts it down with everything else it owns.
    event_runtime: Option<asupersync::runtime::Runtime>,
}

/// Snapshot of the current agent session state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentSessionState {
    pub session_id: Option<String>,
    pub provider: String,
    pub model_id: String,
    pub thinking_level: Option<crate::model::ThinkingLevel>,
    pub save_enabled: bool,
    pub message_count: usize,
}

/// Prompt completion payload returned by `SessionTransport`.
#[derive(Debug, Clone)]
pub enum SessionPromptResult {
    InProcess(Box<AssistantMessage>),
    RpcEvents(Vec<Value>),
}

/// Event wrapper used by the unified `SessionTransport` callback.
#[derive(Debug, Clone)]
pub enum SessionTransportEvent {
    InProcess(Box<AgentEvent>),
    Rpc(Value),
}

/// Unified session state snapshot across in-process and RPC transports.
#[derive(Debug, Clone, PartialEq)]
pub enum SessionTransportState {
    InProcess(AgentSessionState),
    Rpc(Box<RpcSessionState>),
}

/// Model metadata exposed by RPC APIs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RpcModelInfo {
    pub id: String,
    pub name: String,
    pub api: String,
    pub provider: String,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub reasoning: bool,
    #[serde(default)]
    pub input: Vec<InputType>,
    #[serde(default)]
    pub context_window: u32,
    #[serde(default)]
    pub max_tokens: u32,
    #[serde(default)]
    pub cost: Option<ModelCost>,
}

/// Session state payload returned by RPC `get_state`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
#[allow(clippy::struct_excessive_bools)]
pub struct RpcSessionState {
    #[serde(default)]
    pub model: Option<RpcModelInfo>,
    #[serde(default)]
    pub thinking_level: String,
    #[serde(default)]
    pub is_streaming: bool,
    #[serde(default)]
    pub is_compacting: bool,
    #[serde(default)]
    pub steering_mode: String,
    #[serde(default)]
    pub follow_up_mode: String,
    #[serde(default)]
    pub session_file: Option<String>,
    #[serde(default)]
    pub session_id: String,
    #[serde(default)]
    pub session_name: Option<String>,
    #[serde(default)]
    pub auto_compaction_enabled: bool,
    #[serde(default)]
    pub auto_retry_enabled: bool,
    #[serde(default)]
    pub message_count: usize,
    /// Estimated tokens in the selected branch's active model context.
    /// Read at an idle boundary; this excludes archived and sibling history.
    #[serde(default)]
    pub context_tokens: u64,
    /// Resolved current model capacity, when the model is registered.
    #[serde(default)]
    pub context_window: Option<u32>,
    #[serde(default)]
    pub pending_message_count: usize,
    #[serde(default)]
    pub durability_mode: String,
}

/// Plan state reported by the RPC session. Restored approvals require fresh review.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RpcPlanMode {
    Off,
    Planning,
    PendingApproval,
    Approved,
}

/// The exact proposal shown to the host, with its connection-bound review ID.
/// Keep this value while awaiting a decision instead of fetching a newer plan.
#[derive(Clone, PartialEq, Eq)]
pub struct RpcPlanReview {
    review_id: String,
    text: String,
}

impl RpcPlanReview {
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }
}

impl std::fmt::Debug for RpcPlanReview {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RpcPlanReview")
            .field("bytes", &self.text.len())
            .finish_non_exhaustive()
    }
}

/// Read-only plan snapshot. A review ID refers to one live submission on one
/// connection; matching text alone never grants approval of a newer submission.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RpcPlanState {
    pub plan_mode: RpcPlanMode,
    pub plan: Option<String>,
    pub review_id: Option<String>,
}

impl RpcPlanState {
    /// Capture the complete pending proposal before presenting an approval UI.
    /// Invalid pending snapshots are errors rather than empty or implicit approvals.
    pub fn pending_review(&self) -> Result<Option<RpcPlanReview>> {
        if self.plan_mode != RpcPlanMode::PendingApproval {
            return Ok(None);
        }
        let text = self
            .plan
            .as_ref()
            .filter(|text| !text.trim().is_empty() && text.len() <= crate::plan::MAX_PLAN_BYTES)
            .ok_or_else(|| Error::api("RPC pending plan did not include reviewable text"))?;
        let review_id = self
            .review_id
            .as_ref()
            .filter(|id| !id.trim().is_empty() && id.len() <= 64 && !id.contains('\0'))
            .ok_or_else(|| Error::api("RPC pending plan did not include a valid review ID"))?;
        Ok(Some(RpcPlanReview {
            review_id: review_id.clone(),
            text: text.clone(),
        }))
    }
}

/// Persistence is independent of the live plan decision. Unconfirmed means the
/// decision already took effect; retry `checkpoint_plan`, not the old approval.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum RpcPlanPersistence {
    Unchanged,
    MemoryOnly,
    Saved,
    Unconfirmed { reason: String },
}

/// A completed RPC plan operation. A successful decision can still have an
/// unconfirmed save or an unavailable post-transition state snapshot.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RpcPlanChange {
    #[serde(flatten)]
    pub state: RpcPlanState,
    pub changed: bool,
    pub persistence: RpcPlanPersistence,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_error: Option<String>,
}

/// Goal operation accepted by RPC `goal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RpcGoalOp {
    Get,
    Create,
    Resume,
    Pause,
    Drop,
}

impl RpcGoalOp {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Get => "get",
            Self::Create => "create",
            Self::Resume => "resume",
            Self::Pause => "pause",
            Self::Drop => "drop",
        }
    }
}

/// OMP-compatible goal progress returned by RPC `goal`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RpcGoal {
    pub id: String,
    pub objective: String,
    pub status: String,
    #[serde(default)]
    pub token_budget: Option<u64>,
    pub tokens_used: u64,
    #[serde(default)]
    pub time_used_seconds: u64,
    #[serde(default)]
    pub created_at: u64,
    #[serde(default)]
    pub updated_at: u64,
    #[serde(default)]
    pub max_prompts: Option<u32>,
    #[serde(default)]
    pub prompts_started: Option<u32>,
    #[serde(default)]
    pub interrupted: bool,
}

/// Goal-mode state returned alongside RPC goal progress.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RpcGoalModeState {
    pub enabled: bool,
    pub mode: String,
    pub goal: RpcGoal,
}

/// Result payload returned by RPC `goal`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RpcGoalResult {
    #[serde(default)]
    pub goal: Option<RpcGoal>,
    #[serde(default)]
    pub state: Option<RpcGoalModeState>,
    #[serde(default)]
    pub persistence: Option<String>,
    #[serde(default)]
    pub persistence_error: Option<String>,
}

/// Session-level token aggregates returned by RPC `get_session_stats`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RpcTokenStats {
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub total: u64,
}

/// Session stats payload returned by RPC `get_session_stats`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RpcSessionStats {
    #[serde(default)]
    pub session_file: Option<String>,
    pub session_id: String,
    pub user_messages: u64,
    pub assistant_messages: u64,
    pub tool_calls: u64,
    pub tool_results: u64,
    pub total_messages: u64,
    pub tokens: RpcTokenStats,
    pub cost: f64,
}

/// Result payload for `new_session` and `switch_session`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RpcCancelledResult {
    pub cancelled: bool,
}

/// Result payload returned by RPC `cycle_model`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RpcCycleModelResult {
    pub model: RpcModelInfo,
    pub thinking_level: crate::model::ThinkingLevel,
    pub is_scoped: bool,
}

/// Result payload returned by RPC `cycle_thinking_level`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RpcThinkingLevelResult {
    pub level: crate::model::ThinkingLevel,
}

/// Bash execution result returned by RPC `bash`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RpcBashResult {
    pub output: String,
    pub exit_code: i32,
    pub cancelled: bool,
    pub truncated: bool,
    pub full_output_path: Option<String>,
    /// Output capture and retained-artifact status, when supplied by the server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture: Option<crate::tools::BashCapture>,
}

/// Compaction result returned by RPC `compact` or in-place `handoff`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RpcCompactionResult {
    pub summary: String,
    pub first_kept_entry_id: String,
    pub tokens_before: u64,
    /// Estimated tokens the next provider request will see after this
    /// compaction is applied. Additive/backward-compatible: defaults to `0`
    /// when deserializing payloads emitted before this field existed.
    #[serde(default)]
    pub tokens_after: u64,
    #[serde(default)]
    pub details: Value,
}

/// Text-only result payload returned by [`RpcTransportClient::fork`].
/// Use [`RpcForkContentResult`] when the selected prompt may contain attachments.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RpcForkResult {
    /// Editable prose; attachment badges and encoded bytes are not text.
    #[serde(default)]
    pub text: String,
    pub cancelled: bool,
}

/// Native selected input returned by [`RpcTransportClient::fork_with_content`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RpcForkContentResult {
    /// Editable prose, without attachment badges or encoded payloads.
    #[serde(default)]
    pub text: String,
    /// Exact structured selected prompt, absent for plain text, a veto, or a
    /// server that predates native fork content.
    /// Resubmit with `prompt_with_content`/`stream_prompt_with_content` to
    /// preserve attachments and their order rather than sending `text` alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<Vec<ContentBlock>>,
    pub cancelled: bool,
}

/// Forkable message entry returned by RPC `get_fork_messages`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RpcForkMessage {
    pub entry_id: String,
    pub text: String,
}

/// Slash command metadata returned by RPC `get_commands`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RpcCommandInfo {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    pub source: String,
    #[serde(default)]
    pub location: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
}

/// Export HTML response payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RpcExportHtmlResult {
    pub path: String,
}

/// Last-assistant-text response payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RpcLastAssistantText {
    pub text: Option<String>,
}

/// Extension UI response payload used by RPC `extension_ui_response`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RpcExtensionUiResponse {
    Value { value: Value },
    Confirmed { confirmed: bool },
    Cancelled,
}

/// Process-boundary transport options for SDK callers that prefer RPC mode.
#[derive(Debug, Clone)]
pub struct RpcTransportOptions {
    pub binary_path: PathBuf,
    pub args: Vec<String>,
    pub cwd: Option<PathBuf>,
}

impl Default for RpcTransportOptions {
    fn default() -> Self {
        Self {
            binary_path: PathBuf::from("pi"),
            args: vec!["--mode".to_string(), "rpc".to_string()],
            cwd: None,
        }
    }
}

/// Subprocess-backed SDK transport for `pi --mode rpc`.
// Native prompts admit up to 64 MiB of normalized content JSON, including
// escaped text, encoded attachment payloads, and metadata.
// User-message events echo that content; keep bounded headroom for those
// envelopes instead of killing a subprocess after it accepts a valid prompt.
// The pre-acknowledgement aggregate accommodates both user-message echoes
// together with their envelopes and other lifecycle events.
const RPC_MAX_LINE_BYTES: usize = 128 * 1024 * 1024;
const RPC_MAX_PRE_ACK_EVENTS: usize = 256;
const RPC_MAX_PRE_ACK_BYTES: usize = 256 * 1024 * 1024;
const RPC_PIPE_POLL_INTERVAL: Duration = Duration::from_millis(5);
const RPC_GRACEFUL_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(30);
const RPC_CLEANUP_CONFIRMATION_TIMEOUT: Duration = Duration::from_secs(5);

pub struct RpcTransportClient {
    owner: Arc<RpcSubprocessOwner>,
    stdin: Arc<Mutex<Option<ChildStdin>>>,
    stdout: futures::channel::mpsc::Receiver<Result<Value>>,
    reader_worker: Option<std::thread::JoinHandle<()>>,
    writer_worker: Option<std::thread::JoinHandle<()>>,
    next_request_id: Arc<AtomicU64>,
}

struct RpcWriteRequest {
    encoded: Vec<u8>,
    completed: futures::channel::oneshot::Sender<Result<()>>,
}

/// Every operation shares this lifetime, including controls retained after the
/// client is dropped. Closing it revokes writes before stopping the subprocess.
struct RpcSubprocessOwner {
    process: Mutex<RpcProcessCleanup>,
    // Seal new input while the server drains stdout and performs EOF cleanup.
    input_sealed: AtomicBool,
    closed: Arc<AtomicBool>,
    writer: Mutex<Option<std::sync::mpsc::SyncSender<RpcWriteRequest>>>,
    reader_abort: futures::future::AbortHandle,
}

struct RpcProcessCleanup {
    child: Option<crate::tools::ProcessGuard>,
    reaper: Option<RpcProcessReaper>,
}

struct RpcProcessReaper {
    worker: std::thread::JoinHandle<std::io::Result<std::process::ExitStatus>>,
    child: Arc<Mutex<Option<crate::tools::ProcessGuard>>>,
}

impl RpcSubprocessOwner {
    fn ensure_open(&self) -> Result<()> {
        if self.closed.load(Ordering::Acquire) || self.input_sealed.load(Ordering::Acquire) {
            Err(Error::api("RPC subprocess transport is closed"))
        } else {
            Ok(())
        }
    }

    fn close(&self, wait: bool) -> Result<()> {
        self.closed.store(true, Ordering::Release);
        self.reader_abort.abort();
        drop(
            self.writer
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take(),
        );
        let mut process = self
            .process
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(child) = process.child.take() {
            // Preserve ownership even if the OS refuses another worker. An
            // interrupted future starts cleanup without waiting; a later
            // shutdown still owns and joins this exact reap obligation.
            let child = Arc::new(Mutex::new(Some(child)));
            let reaper_child = Arc::clone(&child);
            if let Ok(worker) = std::thread::Builder::new()
                .name("pi-sdk-rpc-reaper".to_string())
                .spawn(move || {
                    let mut child = reaper_child
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    child
                        .as_mut()
                        .expect("RPC reaper owns its child")
                        .terminate_and_wait()
                })
            {
                process.reaper = Some(RpcProcessReaper { worker, child });
            } else {
                let mut child = child
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                    .expect("failed RPC reaper spawn retains its child");
                if let Err(error) = child.terminate_and_wait() {
                    process.child = Some(child);
                    return Err(Error::Io(Box::new(error)));
                }
            }
        }
        let reaper = if wait { process.reaper.take() } else { None };
        drop(process);
        if let Some(reaper) = reaper {
            let result = reaper
                .worker
                .join()
                .map_err(|_| Error::api("RPC subprocess reaper panicked"))
                .and_then(|result| result.map_err(|error| Error::Io(Box::new(error))));
            if result.is_err() {
                // A failed wait or worker panic does not release cleanup
                // ownership. A later explicit shutdown or final owner drop
                // can retry the same actual child handle and retained Job.
                self.process
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .child = reaper
                    .child
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
            }
            result?;
        }
        Ok(())
    }
}

impl Drop for RpcSubprocessOwner {
    fn drop(&mut self) {
        let _ = self.close(true);
    }
}

/// A dropped request has no safe next frame boundary. Stop its connection rather
/// than letting another call consume a delayed acknowledgement or terminal event.
struct RpcOperation {
    owner: Arc<RpcSubprocessOwner>,
    finished: bool,
}

impl RpcOperation {
    fn new(owner: &Arc<RpcSubprocessOwner>) -> Result<Self> {
        owner.ensure_open()?;
        Ok(Self {
            owner: Arc::clone(owner),
            finished: false,
        })
    }

    const fn finish(&mut self) {
        self.finished = true;
    }
}

impl Drop for RpcOperation {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.owner.close(false);
        }
    }
}

/// Write-only control lane for a running RPC operation.
///
/// The pending operation remains the sole consumer of parsed stdout frames.
/// A cloned control handle may be used from another thread or a live event
/// callback to steer a prompt, abort a prompt or Bash command, or answer a UI
/// request. Dispatch success means the command was written and flushed, not
/// that the subprocess acknowledged or completed it.
#[derive(Clone)]
pub struct RpcControlHandle {
    owner: Arc<RpcSubprocessOwner>,
    stdin: Arc<Mutex<Option<ChildStdin>>>,
    next_request_id: Arc<AtomicU64>,
}

impl std::fmt::Debug for RpcControlHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RpcControlHandle").finish_non_exhaustive()
    }
}

impl RpcControlHandle {
    fn send(&self, command: &str, payload: Map<String, Value>) -> Result<String> {
        self.owner.ensure_open()?;
        let request_id = next_rpc_request_id(&self.next_request_id)?;
        let mut frame = Map::new();
        frame.insert("type".to_string(), Value::String(command.to_string()));
        frame.insert("id".to_string(), Value::String(request_id.clone()));
        frame.extend(payload);
        let encoded = encode_rpc_json_line(&Value::Object(frame))?;
        write_rpc_bytes(&self.stdin, &self.owner, &encoded)?;
        Ok(request_id)
    }

    pub fn steer(&self, message: impl Into<String>) -> Result<String> {
        let mut payload = Map::new();
        payload.insert("message".to_string(), Value::String(message.into()));
        self.send("steer", payload)
    }

    pub fn follow_up(&self, message: impl Into<String>) -> Result<String> {
        let mut payload = Map::new();
        payload.insert("message".to_string(), Value::String(message.into()));
        self.send("follow_up", payload)
    }

    /// Dispatch ordered text, image, audio, and video blocks as steering input
    /// while another RPC operation owns stdout. Native text stays in its
    /// authored position and is not interpreted as a slash command or template.
    ///
    /// Content is validated before allocating an ID or writing to the pipe.
    /// The returned ID confirms dispatch, not server admission; the server
    /// still applies its configured media limits and queue policy.
    pub fn steer_with_content(&self, content: Vec<ContentBlock>) -> Result<String> {
        self.send("steer", rpc_native_content_payload(content)?)
    }

    /// Dispatch ordered native content for a follow-up model turn without
    /// borrowing the running operation's response reader. This has the same
    /// validation and dispatch-only acknowledgement as [`Self::steer_with_content`].
    pub fn follow_up_with_content(&self, content: Vec<ContentBlock>) -> Result<String> {
        self.send("follow_up", rpc_native_content_payload(content)?)
    }

    pub fn abort(&self) -> Result<String> {
        self.send("abort", Map::new())
    }

    /// Request cancellation of the pending RPC Bash command without borrowing
    /// its response reader. Keep polling the Bash future until its terminal
    /// result arrives so the connection remains usable.
    ///
    /// Returns the dispatch ID after writing and flushing the command, not an
    /// acknowledgement that the command was cancelled.
    pub fn abort_bash(&self) -> Result<String> {
        self.send("abort_bash", Map::new())
    }
}

/// Native prompts and queued inputs share one transport admission boundary.
/// Validate before allocating a request ID, including normalized JSON size:
/// payload bounds must not depend on which RPC control lane sends the input.
fn rpc_native_content_payload(content: Vec<ContentBlock>) -> Result<Map<String, Value>> {
    AgentSession::validate_user_content_blocks(&content)?;
    let content = serde_json::to_value(content).map_err(|err| Error::Json(Box::new(err)))?;
    let content = crate::rpc::parse_native_prompt_content(&content, 64 * 1024 * 1024)?;
    let mut payload = Map::new();
    payload.insert(
        "content".to_string(),
        serde_json::to_value(content).map_err(|err| Error::Json(Box::new(err)))?,
    );
    Ok(payload)
}

/// Unified adapter over in-process and subprocess-backed session control.
pub enum SessionTransport {
    InProcess(Box<AgentSessionHandle>),
    RpcSubprocess(RpcTransportClient),
    /// Shutdown has started and the live handle is no longer accessible.
    /// A failure is retained when cleanup failed or its future was abandoned.
    Closed { failure: Option<String> },
}

impl SessionTransport {
    pub async fn in_process(options: SessionOptions) -> Result<Self> {
        create_agent_session(options)
            .await
            .map(Box::new)
            .map(Self::InProcess)
    }

    pub fn rpc_subprocess(options: RpcTransportOptions) -> Result<Self> {
        RpcTransportClient::connect(options).map(Self::RpcSubprocess)
    }

    #[allow(clippy::missing_const_for_fn)]
    pub fn as_in_process_mut(&mut self) -> Option<&mut AgentSessionHandle> {
        match self {
            Self::InProcess(handle) => Some(handle.as_mut()),
            Self::RpcSubprocess(_) | Self::Closed { .. } => None,
        }
    }

    #[allow(clippy::missing_const_for_fn)]
    pub fn as_rpc_mut(&mut self) -> Option<&mut RpcTransportClient> {
        match self {
            Self::InProcess(_) | Self::Closed { .. } => None,
            Self::RpcSubprocess(client) => Some(client),
        }
    }

    /// Send one prompt over whichever transport is active.
    ///
    /// - In-process mode returns the final assistant message.
    /// - RPC mode waits for `agent_end` and returns collected raw events.
    pub async fn prompt(
        &mut self,
        input: impl Into<String>,
        on_event: impl Fn(SessionTransportEvent) + Send + Sync + 'static,
    ) -> Result<SessionPromptResult> {
        let input = input.into();
        let on_event = Arc::new(on_event);
        match self {
            Self::InProcess(handle) => {
                let on_event = Arc::clone(&on_event);
                let assistant = handle
                    .prompt(input, move |event| {
                        (on_event)(SessionTransportEvent::InProcess(Box::new(event)));
                    })
                    .await?;
                Ok(SessionPromptResult::InProcess(Box::new(assistant)))
            }
            Self::RpcSubprocess(client) => {
                let callback = Arc::clone(&on_event);
                let events = client
                    .prompt_with_options_streaming(input, None, None, move |event| {
                        (callback)(SessionTransportEvent::Rpc(event));
                    })
                    .await?;
                Ok(SessionPromptResult::RpcEvents(events))
            }
            Self::Closed { .. } => Err(Error::session("Session transport is closed")),
        }
    }

    /// Return a state snapshot from the active transport.
    pub async fn state(&mut self) -> Result<SessionTransportState> {
        match self {
            Self::InProcess(handle) => handle.state().await.map(SessionTransportState::InProcess),
            Self::RpcSubprocess(client) => client
                .get_state()
                .await
                .map(Box::new)
                .map(SessionTransportState::Rpc),
            Self::Closed { .. } => Err(Error::session("Session transport is closed")),
        }
    }

    /// Update provider/model for the active transport.
    pub async fn set_model(&mut self, provider: &str, model_id: &str) -> Result<()> {
        match self {
            Self::InProcess(handle) => handle.set_model(provider, model_id).await,
            Self::RpcSubprocess(client) => {
                let _ = client.set_model(provider, model_id).await?;
                Ok(())
            }
            Self::Closed { .. } => Err(Error::session("Session transport is closed")),
        }
    }

    /// Flush pending session state and stop the active transport's resources.
    ///
    /// In-process sessions await [`AgentSessionHandle::shutdown_owned_resources`],
    /// including owned jobs, hub services, extensions, and MCP transports. RPC
    /// sessions close stdin, drain server output and await the child's exit.
    /// An unsuccessful exit or expired grace period returns an error. Cleanup errors
    /// are returned after the independent resource families have been attempted.
    ///
    /// The transport becomes closed before the first cleanup await, even if
    /// cleanup fails or the future is dropped. It cannot accept more prompts or
    /// expose its former handle. Keep polling this future to confirm completion.
    /// Repeated shutdown does not repeat side effects: it returns the retained
    /// success or failure, including an unconfirmed result after interruption.
    pub async fn shutdown(&mut self) -> Result<()> {
        let active = std::mem::replace(
            self,
            Self::Closed {
                failure: Some(
                    "Session transport shutdown was interrupted; cleanup completion is unconfirmed"
                        .to_string(),
                ),
            },
        );
        let failure = match active {
            Self::InProcess(handle) => {
                let report = handle.shutdown_owned_resources().await;
                (!report.completed_cleanly()).then(|| {
                    format!(
                        "Session transport shutdown failed: {}",
                        report.failures().collect::<Vec<_>>().join("; ")
                    )
                })
            }
            Self::RpcSubprocess(client) => client
                .shutdown_gracefully(RPC_GRACEFUL_SHUTDOWN_TIMEOUT)
                .await
                .err()
                .map(|error| format!("RPC subprocess shutdown failed: {error}")),
            Self::Closed { failure } => failure,
        };
        *self = Self::Closed {
            failure: failure.clone(),
        };
        failure.map_or(Ok(()), |message| Err(Error::session(message)))
    }
}

impl RpcTransportClient {
    #[allow(clippy::too_many_lines)]
    pub fn connect(options: RpcTransportOptions) -> Result<Self> {
        let mut command = Command::new(&options.binary_path);
        command
            .args(&options.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if let Some(cwd) = options.cwd {
            command.current_dir(cwd);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt as _;
            command.process_group(0);
        }

        let child =
            crate::tools::spawn_command_with_job_discipline(&mut command).map_err(|err| {
                Error::config(format!(
                    "Failed to spawn RPC subprocess {}: {err}",
                    options.binary_path.display()
                ))
            })?;
        let mut child = crate::tools::ProcessGuard::new(
            child,
            crate::tools::ProcessCleanupMode::ProcessGroupTree,
        );
        let pipes = (|| {
            let stdin = child
                .take_stdin()
                .ok_or_else(|| Error::config("RPC subprocess stdin is not piped"))?;
            let stdout = child
                .take_stdout()
                .ok_or_else(|| Error::config("RPC subprocess stdout is not piped"))?;
            #[cfg(unix)]
            {
                prepare_rpc_pipe(&stdin)?;
                prepare_rpc_pipe(&stdout)?;
            }
            Ok::<_, Error>((stdin, stdout))
        })();
        let (stdin, stdout) = match pipes {
            Ok(pipes) => pipes,
            Err(error) => {
                let _ = child.kill();
                return Err(error);
            }
        };
        let stdin = Arc::new(Mutex::new(Some(stdin)));
        let closed = Arc::new(AtomicBool::new(false));
        let (writer_tx, writer_rx) = std::sync::mpsc::sync_channel::<RpcWriteRequest>(1);
        // A zero-capacity futures channel gives its sole sender one reserved
        // slot. The pump can hold at most one additional bounded frame locally.
        let (mut reader_tx, reader_rx) = futures::channel::mpsc::channel(0);
        let (reader_abort, reader_registration) = futures::future::AbortHandle::new_pair();
        let owner = Arc::new(RpcSubprocessOwner {
            process: Mutex::new(RpcProcessCleanup {
                child: Some(child),
                reaper: None,
            }),
            input_sealed: AtomicBool::new(false),
            closed: Arc::clone(&closed),
            writer: Mutex::new(Some(writer_tx)),
            reader_abort,
        });

        let read_owner = Arc::clone(&owner);
        let read_closed = Arc::clone(&closed);
        let reader_worker = std::thread::Builder::new()
            .name("pi-sdk-rpc-reader".to_string())
            .spawn(move || {
                let mut stdout = BufReader::new(stdout);
                let read = async move {
                    while !read_closed.load(Ordering::Acquire) {
                        let frame = read_rpc_json_line(&mut stdout, &read_closed);
                        let terminal = frame.is_err();
                        if !terminal && read_owner.input_sealed.load(Ordering::Acquire) {
                            // Graceful shutdown consumes final output without
                            // pacing the child's EOF cleanup on the SDK queue.
                            continue;
                        }
                        if reader_tx.send(frame).await.is_err() || terminal {
                            break;
                        }
                    }
                };
                // This executor belongs to an OS pipe worker, never to the
                // caller's runtime. Abort wakes it even under channel pressure.
                let _ = futures::executor::block_on(futures::future::Abortable::new(
                    read,
                    reader_registration,
                ));
            });
        let reader_worker = match reader_worker {
            Ok(worker) => worker,
            Err(error) => {
                let _ = owner.close(true);
                return Err(Error::Io(Box::new(error)));
            }
        };
        let write_stdin = Arc::clone(&stdin);
        let write_owner = Arc::clone(&owner);
        let writer_worker = std::thread::Builder::new()
            .name("pi-sdk-rpc-writer".to_string())
            .spawn(move || {
                while let Ok(request) = writer_rx.recv() {
                    let result = write_rpc_bytes(&write_stdin, &write_owner, &request.encoded);
                    let terminal = result.is_err();
                    let _ = request.completed.send(result);
                    if terminal {
                        break;
                    }
                }
            });
        let writer_worker = match writer_worker {
            Ok(worker) => worker,
            Err(error) => {
                if let Err(cleanup_error) = owner.close(true) {
                    // The owner's final drop retries its retained child. Do
                    // not join a pipe that the OS has failed to unblock.
                    return Err(Error::api(format!(
                        "Failed to start RPC writer worker: {error}; subprocess cleanup failed: {cleanup_error}"
                    )));
                }
                let _ = reader_worker.join();
                return Err(Error::Io(Box::new(error)));
            }
        };

        Ok(Self {
            owner,
            stdin,
            stdout: reader_rx,
            reader_worker: Some(reader_worker),
            writer_worker: Some(writer_worker),
            next_request_id: Arc::new(AtomicU64::new(1)),
        })
    }

    /// Clone a write-only lane that remains usable while `prompt*`, `bash*`,
    /// `compact*`, or `handoff*` borrows this client for its single response
    /// consumer.
    #[must_use]
    pub fn control_handle(&self) -> RpcControlHandle {
        RpcControlHandle {
            owner: Arc::clone(&self.owner),
            stdin: Arc::clone(&self.stdin),
            next_request_id: Arc::clone(&self.next_request_id),
        }
    }

    pub async fn request(&mut self, command: &str, payload: Map<String, Value>) -> Result<Value> {
        self.request_with_events(command, payload, |_| {}).await
    }

    async fn request_with_events(
        &mut self,
        command: &str,
        payload: Map<String, Value>,
        on_event: impl FnMut(Value),
    ) -> Result<Value> {
        if payload.contains_key("type") || payload.contains_key("id") {
            return Err(Error::validation(
                "RPC request payload cannot override reserved type/id fields",
            ));
        }
        let request_id = self.next_request_id()?;
        let mut command_payload = Map::new();
        command_payload.insert("type".to_string(), Value::String(command.to_string()));
        command_payload.insert("id".to_string(), Value::String(request_id.clone()));
        command_payload.extend(payload);

        let mut operation = self.dispatch_frame(Value::Object(command_payload)).await?;
        let response = self
            .wait_for_response(&request_id, command, on_event)
            .await?;
        let success = response
            .get("success")
            .and_then(Value::as_bool)
            .ok_or_else(|| Error::api("RPC response did not include a boolean success flag"))?;
        // A valid failure response ends this request just as conclusively as a
        // successful one. Only interrupted or malformed exchanges close the lane.
        operation.finish();
        if success {
            Ok(response.get("data").cloned().unwrap_or(Value::Null))
        } else {
            Err(rpc_error_from_response(&response, command))
        }
    }

    fn parse_response_data<T: DeserializeOwned>(data: Value, command: &str) -> Result<T> {
        serde_json::from_value(data).map_err(|err| {
            Error::api(format!(
                "Failed to decode RPC `{command}` response payload: {err}"
            ))
        })
    }

    async fn request_typed<T: DeserializeOwned>(
        &mut self,
        command: &str,
        payload: Map<String, Value>,
    ) -> Result<T> {
        let data = self.request(command, payload).await?;
        Self::parse_response_data(data, command)
    }

    async fn request_no_data(&mut self, command: &str, payload: Map<String, Value>) -> Result<()> {
        let _ = self.request(command, payload).await?;
        Ok(())
    }

    pub async fn steer(&mut self, message: impl Into<String>) -> Result<()> {
        let mut payload = Map::new();
        payload.insert("message".to_string(), Value::String(message.into()));
        self.request_no_data("steer", payload).await
    }

    pub async fn follow_up(&mut self, message: impl Into<String>) -> Result<()> {
        let mut payload = Map::new();
        payload.insert("message".to_string(), Value::String(message.into()));
        self.request_no_data("follow_up", payload).await
    }

    /// Queue ordered native text, image, audio, and video steering input and
    /// await the server's admission response. Content is validated before any
    /// request ID is consumed; native text is not parsed as a command/template.
    /// Use [`RpcControlHandle::steer_with_content`] while a prompt borrows this
    /// client and owns its response reader.
    pub async fn steer_with_content(&mut self, content: Vec<ContentBlock>) -> Result<()> {
        self.request_no_data("steer", rpc_native_content_payload(content)?)
            .await
    }

    /// Queue ordered native content for a follow-up turn and await server
    /// admission. Validation and queue semantics match [`Self::steer_with_content`].
    /// Use [`RpcControlHandle::follow_up_with_content`] during a live prompt.
    pub async fn follow_up_with_content(&mut self, content: Vec<ContentBlock>) -> Result<()> {
        self.request_no_data("follow_up", rpc_native_content_payload(content)?)
            .await
    }

    pub async fn abort(&mut self) -> Result<()> {
        self.request_no_data("abort", Map::new()).await
    }

    pub async fn new_session(
        &mut self,
        parent_session: Option<&Path>,
    ) -> Result<RpcCancelledResult> {
        self.new_session_with_events(parent_session, |_| {}).await
    }

    /// Create a session while forwarding extension hook events to the host.
    /// Clone a control handle first to answer UI requests from the callback.
    pub async fn new_session_with_events(
        &mut self,
        parent_session: Option<&Path>,
        on_event: impl FnMut(Value),
    ) -> Result<RpcCancelledResult> {
        let mut payload = Map::new();
        if let Some(parent_session) = parent_session {
            payload.insert(
                "parentSession".to_string(),
                Value::String(parent_session.display().to_string()),
            );
        }
        let data = self
            .request_with_events("new_session", payload, on_event)
            .await?;
        Self::parse_response_data(data, "new_session")
    }

    pub async fn get_state(&mut self) -> Result<RpcSessionState> {
        self.request_typed("get_state", Map::new()).await
    }

    pub async fn get_session_stats(&mut self) -> Result<RpcSessionStats> {
        self.request_typed("get_session_stats", Map::new()).await
    }

    /// Read the current proposal without changing the plan or starting a turn.
    pub async fn get_plan(&mut self) -> Result<RpcPlanState> {
        self.request_typed("get_plan", Map::new()).await
    }

    /// Enter read-only planning or exit it and remove the owned approved-plan pin.
    /// A pending proposal must be explicitly rejected or exited before re-entry.
    pub async fn set_plan_mode(&mut self, enabled: bool) -> Result<RpcPlanChange> {
        let mut payload = Map::new();
        payload.insert(
            "mode".to_string(),
            Value::String(if enabled { "on" } else { "off" }.to_string()),
        );
        self.request_typed("set_plan_mode", payload).await
    }

    /// Approve the exact proposal previously displayed. Stale reviews are
    /// rejected by the server; this never fetches or substitutes a newer review.
    pub async fn approve_plan_review(&mut self, review: &RpcPlanReview) -> Result<RpcPlanChange> {
        let mut payload = Map::new();
        payload.insert(
            "reviewId".to_string(),
            Value::String(review.review_id.clone()),
        );
        self.request_typed("approve_plan", payload).await
    }

    /// Reject the displayed proposal while retaining read-only planning.
    pub async fn reject_plan_review(&mut self, review: &RpcPlanReview) -> Result<RpcPlanChange> {
        let mut payload = Map::new();
        payload.insert(
            "reviewId".to_string(),
            Value::String(review.review_id.clone()),
        );
        self.request_typed("reject_plan", payload).await
    }

    /// Retry saving the live plan without repeating an approval or rejection.
    pub async fn checkpoint_plan(&mut self) -> Result<RpcPlanChange> {
        self.request_typed("save_plan", Map::new()).await
    }

    /// Restore the selected branch's checkpoint for fresh review. Saved approval
    /// never transfers execution authority into this connection.
    pub async fn restore_plan_checkpoint(&mut self) -> Result<RpcPlanChange> {
        self.request_typed("restore_plan", Map::new()).await
    }

    /// Read or mutate the persistent goal attached to the current RPC session.
    ///
    /// This matches OMP's get/create/resume/pause/drop operation set. Create
    /// accepts an optional token budget; `max_prompts` is an additive Rust
    /// extension. No operation here automatically starts a provider turn.
    pub async fn goal(
        &mut self,
        op: RpcGoalOp,
        objective: Option<&str>,
        token_budget: Option<u64>,
    ) -> Result<RpcGoalResult> {
        self.goal_with_limits(op, objective, token_budget, None)
            .await
    }

    /// `goal` with an optional native prompt-count budget.
    pub async fn goal_with_limits(
        &mut self,
        op: RpcGoalOp,
        objective: Option<&str>,
        token_budget: Option<u64>,
        max_prompts: Option<u32>,
    ) -> Result<RpcGoalResult> {
        let mut payload = Map::new();
        payload.insert("op".to_string(), Value::String(op.as_str().to_string()));
        if let Some(objective) = objective {
            payload.insert(
                "objective".to_string(),
                Value::String(objective.to_string()),
            );
        }
        if let Some(token_budget) = token_budget {
            payload.insert(
                "token_budget".to_string(),
                Value::Number(token_budget.into()),
            );
        }
        if let Some(max_prompts) = max_prompts {
            payload.insert(
                "max_prompts".to_string(),
                Value::Number(u64::from(max_prompts).into()),
            );
        }
        self.request_typed("goal", payload).await
    }

    pub async fn get_messages(&mut self) -> Result<Vec<Value>> {
        #[derive(Deserialize)]
        struct MessagesPayload {
            messages: Vec<Value>,
        }
        let payload: MessagesPayload = self.request_typed("get_messages", Map::new()).await?;
        Ok(payload.messages)
    }

    pub async fn get_available_models(&mut self) -> Result<Vec<RpcModelInfo>> {
        #[derive(Deserialize)]
        struct ModelsPayload {
            models: Vec<RpcModelInfo>,
        }
        let payload: ModelsPayload = self
            .request_typed("get_available_models", Map::new())
            .await?;
        Ok(payload.models)
    }

    pub async fn set_model(&mut self, provider: &str, model_id: &str) -> Result<RpcModelInfo> {
        let mut payload = Map::new();
        payload.insert("provider".to_string(), Value::String(provider.to_string()));
        payload.insert("modelId".to_string(), Value::String(model_id.to_string()));
        self.request_typed("set_model", payload).await
    }

    pub async fn cycle_model(&mut self) -> Result<Option<RpcCycleModelResult>> {
        self.request_typed("cycle_model", Map::new()).await
    }

    pub async fn set_thinking_level(&mut self, level: crate::model::ThinkingLevel) -> Result<()> {
        let mut payload = Map::new();
        payload.insert("level".to_string(), Value::String(level.to_string()));
        self.request_no_data("set_thinking_level", payload).await
    }

    pub async fn cycle_thinking_level(&mut self) -> Result<Option<RpcThinkingLevelResult>> {
        self.request_typed("cycle_thinking_level", Map::new()).await
    }

    pub async fn set_steering_mode(&mut self, mode: &str) -> Result<()> {
        let mut payload = Map::new();
        payload.insert("mode".to_string(), Value::String(mode.to_string()));
        self.request_no_data("set_steering_mode", payload).await
    }

    pub async fn set_follow_up_mode(&mut self, mode: &str) -> Result<()> {
        let mut payload = Map::new();
        payload.insert("mode".to_string(), Value::String(mode.to_string()));
        self.request_no_data("set_follow_up_mode", payload).await
    }

    pub async fn set_auto_compaction(&mut self, enabled: bool) -> Result<()> {
        let mut payload = Map::new();
        payload.insert("enabled".to_string(), Value::Bool(enabled));
        self.request_no_data("set_auto_compaction", payload).await
    }

    pub async fn set_auto_retry(&mut self, enabled: bool) -> Result<()> {
        let mut payload = Map::new();
        payload.insert("enabled".to_string(), Value::Bool(enabled));
        self.request_no_data("set_auto_retry", payload).await
    }

    pub async fn abort_retry(&mut self) -> Result<()> {
        self.request_no_data("abort_retry", Map::new()).await
    }

    pub async fn set_session_name(&mut self, name: impl Into<String>) -> Result<()> {
        let mut payload = Map::new();
        payload.insert("name".to_string(), Value::String(name.into()));
        self.request_no_data("set_session_name", payload).await
    }

    pub async fn get_last_assistant_text(&mut self) -> Result<Option<String>> {
        let payload: RpcLastAssistantText = self
            .request_typed("get_last_assistant_text", Map::new())
            .await?;
        Ok(payload.text)
    }

    pub async fn export_html(&mut self, output_path: Option<&Path>) -> Result<RpcExportHtmlResult> {
        let mut payload = Map::new();
        if let Some(path) = output_path {
            payload.insert(
                "outputPath".to_string(),
                Value::String(path.display().to_string()),
            );
        }
        self.request_typed("export_html", payload).await
    }

    /// Execute a Bash command and await its terminal result. Use
    /// [`Self::bash_with_events`] when extension hooks may request host UI.
    /// A cloned control handle can abort this request while it is pending.
    pub async fn bash(&mut self, command: impl Into<String>) -> Result<RpcBashResult> {
        self.bash_with_events(command, |_| {}).await
    }

    /// Execute Bash while forwarding live non-response frames, including UI
    /// and question requests from `user_bash` hooks. Clone [`Self::control_handle`]
    /// before starting, then use its UI response helpers or
    /// [`RpcControlHandle::abort_bash`] from this callback or another thread.
    ///
    /// Keep polling until the terminal Bash response arrives. Control dispatch
    /// does not replace that response, and dropping this future closes the
    /// connection. The callback does not imply that Bash output is streamed;
    /// captured output and its completeness are returned in [`RpcBashResult`].
    pub async fn bash_with_events(
        &mut self,
        command: impl Into<String>,
        on_event: impl FnMut(Value),
    ) -> Result<RpcBashResult> {
        let mut payload = Map::new();
        payload.insert("command".to_string(), Value::String(command.into()));
        let data = self.request_with_events("bash", payload, on_event).await?;
        Self::parse_response_data(data, "bash")
    }

    /// Send an acknowledged cancellation request when this client is idle.
    /// Use [`RpcControlHandle::abort_bash`] while a Bash future owns the client.
    pub async fn abort_bash(&mut self) -> Result<()> {
        self.request_no_data("abort_bash", Map::new()).await
    }

    /// Compact this session, including when automatic compaction is disabled.
    /// Use [`Self::compact_with_events`] to display progress while waiting.
    pub async fn compact(&mut self) -> Result<RpcCompactionResult> {
        self.compact_with_instructions(None).await
    }

    pub async fn compact_with_instructions(
        &mut self,
        custom_instructions: Option<&str>,
    ) -> Result<RpcCompactionResult> {
        self.compact_with_events(custom_instructions, |_| {}).await
    }

    /// Compact with live `manual_compaction_start` / `manual_compaction_end`
    /// frames, followed by the terminal response after durable installation.
    /// A skipped pass still emits both events and returns the server's error.
    /// Use [`Self::control_handle`] to abort while this request is pending, and
    /// continue polling until the terminal response arrives.
    pub async fn compact_with_events(
        &mut self,
        custom_instructions: Option<&str>,
        on_event: impl FnMut(Value),
    ) -> Result<RpcCompactionResult> {
        self.compact_in_mode_with_events(
            ManualCompactionMode::Summary,
            custom_instructions,
            on_event,
        )
        .await
    }

    /// Compact with an explicit policy for this request. Aggressive mode
    /// halves the server's keep-recent window; shake uses the native local
    /// compactor without a summary model request or credential refresh.
    /// Extension hooks retain the same veto and replacement authority.
    pub async fn compact_in_mode(
        &mut self,
        mode: ManualCompactionMode,
        custom_instructions: Option<&str>,
    ) -> Result<RpcCompactionResult> {
        self.compact_in_mode_with_events(mode, custom_instructions, |_| {})
            .await
    }

    /// Select a manual policy while forwarding progress and extension UI
    /// events. Await the terminal response after sending an abort through
    /// [`Self::control_handle`]; progress alone does not acknowledge persistence.
    pub async fn compact_in_mode_with_events(
        &mut self,
        mode: ManualCompactionMode,
        custom_instructions: Option<&str>,
        on_event: impl FnMut(Value),
    ) -> Result<RpcCompactionResult> {
        let mut payload = Map::new();
        payload.insert(
            "mode".to_string(),
            Value::String(
                match mode {
                    ManualCompactionMode::Summary => "summary",
                    ManualCompactionMode::Aggressive => "aggressive",
                    ManualCompactionMode::Shake => "shake",
                }
                .to_string(),
            ),
        );
        if let Some(custom_instructions) = custom_instructions {
            payload.insert(
                "customInstructions".to_string(),
                Value::String(custom_instructions.to_string()),
            );
        }
        let data = self
            .request_with_events("compact", payload, on_event)
            .await?;
        Self::parse_response_data(data, "compact")
    }

    /// Durably replace an older safe prefix with a continuation brief in the
    /// same session. Manual handoff works even when automatic compaction is off.
    ///
    /// Use [`Self::control_handle`] to send `abort` while this request is pending,
    /// and keep polling this future until its terminal response arrives.
    pub async fn handoff(&mut self, focus: Option<&str>) -> Result<RpcCompactionResult> {
        self.handoff_with_events(focus, |_| {}).await
    }

    /// Handoff with the native compaction lifecycle and extension UI events.
    ///
    /// The callback receives non-response frames. Success is the terminal
    /// `handoff` response after durable installation, not `agent_end`.
    pub async fn handoff_with_events(
        &mut self,
        focus: Option<&str>,
        on_event: impl FnMut(Value),
    ) -> Result<RpcCompactionResult> {
        let mut payload = Map::new();
        if let Some(focus) = focus {
            if focus.len() > 4096 || focus.contains('\0') {
                return Err(Error::validation(
                    "Handoff focus must fit 4096 bytes and contain no NUL",
                ));
            }
            payload.insert("focus".to_string(), Value::String(focus.to_string()));
        }
        let data = self
            .request_with_events("handoff", payload, on_event)
            .await?;
        Self::parse_response_data(data, "handoff")
    }

    pub async fn switch_session(&mut self, session_path: &Path) -> Result<RpcCancelledResult> {
        self.switch_session_with_events(session_path, |_| {}).await
    }

    /// Switch sessions while forwarding hook dialogs and diagnostics.
    /// A failed after-hook is reported as an event after the switch commits.
    pub async fn switch_session_with_events(
        &mut self,
        session_path: &Path,
        on_event: impl FnMut(Value),
    ) -> Result<RpcCancelledResult> {
        let mut payload = Map::new();
        payload.insert(
            "sessionPath".to_string(),
            Value::String(session_path.display().to_string()),
        );
        let data = self
            .request_with_events("switch_session", payload, on_event)
            .await?;
        Self::parse_response_data(data, "switch_session")
    }

    /// Fork and return the selected prompt's editable text without submitting it.
    /// Use [`Self::fork_with_content`] to retain native attachments as well.
    pub async fn fork(&mut self, entry_id: impl Into<String>) -> Result<RpcForkResult> {
        self.fork_with_events(entry_id, |_| {}).await
    }

    /// Fork editable text while forwarding interactive lifecycle events.
    /// The selected prompt is returned without being submitted.
    pub async fn fork_with_events(
        &mut self,
        entry_id: impl Into<String>,
        on_event: impl FnMut(Value),
    ) -> Result<RpcForkResult> {
        let mut payload = Map::new();
        payload.insert("entryId".to_string(), Value::String(entry_id.into()));
        let data = self.request_with_events("fork", payload, on_event).await?;
        Self::parse_response_data(data, "fork")
    }

    /// Fork and retain the selected prompt's ordered native attachments.
    /// The selected message remains unsent. Edit it with [`edit_fork_content`]
    /// and explicitly submit using [`Self::prompt_with_content`] when ready.
    /// An extension veto returns `cancelled: true` without selected content.
    pub async fn fork_with_content(
        &mut self,
        entry_id: impl Into<String>,
    ) -> Result<RpcForkContentResult> {
        self.fork_with_content_and_events(entry_id, |_| {}).await
    }

    /// Fork native selected input while forwarding interactive lifecycle events.
    /// Attachments retain their original order and the prompt remains unsent.
    pub async fn fork_with_content_and_events(
        &mut self,
        entry_id: impl Into<String>,
        on_event: impl FnMut(Value),
    ) -> Result<RpcForkContentResult> {
        let mut payload = Map::new();
        payload.insert("entryId".to_string(), Value::String(entry_id.into()));
        let data = self.request_with_events("fork", payload, on_event).await?;
        Self::parse_response_data(data, "fork")
    }

    pub async fn get_fork_messages(&mut self) -> Result<Vec<RpcForkMessage>> {
        #[derive(Deserialize)]
        struct ForkMessagesPayload {
            messages: Vec<RpcForkMessage>,
        }
        let payload: ForkMessagesPayload =
            self.request_typed("get_fork_messages", Map::new()).await?;
        Ok(payload.messages)
    }

    pub async fn get_commands(&mut self) -> Result<Vec<RpcCommandInfo>> {
        #[derive(Deserialize)]
        struct CommandsPayload {
            commands: Vec<RpcCommandInfo>,
        }
        let payload: CommandsPayload = self.request_typed("get_commands", Map::new()).await?;
        Ok(payload.commands)
    }

    pub async fn extension_ui_response(
        &mut self,
        request_id: &str,
        request_generation: u64,
        response: RpcExtensionUiResponse,
    ) -> Result<bool> {
        #[derive(Deserialize)]
        struct ExtensionUiResolvedPayload {
            resolved: bool,
        }

        let mut payload = Map::new();
        payload.insert(
            "requestId".to_string(),
            Value::String(request_id.to_string()),
        );
        payload.insert(
            "requestGeneration".to_string(),
            Value::from(request_generation),
        );

        match response {
            RpcExtensionUiResponse::Value { value } => {
                payload.insert("value".to_string(), value);
            }
            RpcExtensionUiResponse::Confirmed { confirmed } => {
                payload.insert("confirmed".to_string(), Value::Bool(confirmed));
            }
            RpcExtensionUiResponse::Cancelled => {
                payload.insert("cancelled".to_string(), Value::Bool(true));
            }
        }

        let response: Option<ExtensionUiResolvedPayload> =
            self.request_typed("extension_ui_response", payload).await?;
        Ok(response.is_none_or(|payload| payload.resolved))
    }

    pub async fn prompt(&mut self, message: impl Into<String>) -> Result<Vec<Value>> {
        self.prompt_with_options(message, None, None).await
    }

    pub async fn prompt_with_options(
        &mut self,
        message: impl Into<String>,
        images: Option<Vec<ImageContent>>,
        streaming_behavior: Option<&str>,
    ) -> Result<Vec<Value>> {
        self.prompt_with_options_streaming(message, images, streaming_behavior, |_| {})
            .await
    }

    /// Send ordered native text, image, audio, and video content over RPC.
    ///
    /// The RPC `content` field preserves block order without splitting text
    /// from its attachments. Empty input and assistant-only blocks are rejected
    /// before allocating a request ID or writing to the subprocess. The server
    /// applies its configured media limits before acknowledging the prompt.
    /// Native prompts are limited to 256 blocks and 64 MiB of normalized
    /// content JSON, including escaped text, encoded attachment payloads, and
    /// metadata, with at most 32 audio/video blocks. Received JSON lines have
    /// a 128 MiB byte bound; buffered pre-acknowledgement events have a 256 MiB
    /// aggregate bound. Oversized output fails without truncating history.
    pub async fn prompt_with_content(&mut self, content: Vec<ContentBlock>) -> Result<Vec<Value>> {
        self.prompt_with_content_streaming(content, None, |_| {})
            .await
    }

    /// Send native content and deliver acknowledged events as they arrive.
    ///
    /// `streaming_behavior` has the same meaning as in
    /// [`Self::prompt_with_options_streaming`]. Native content uses the same
    /// bounded pre-acknowledgement buffer and terminal `agent_end` handling as
    /// text and image prompts. Input is validated before dispatch. This method
    /// also retains every event for its return value; use
    /// [`Self::stream_prompt_with_content`] to deliver events without retaining
    /// a completed transcript in the client.
    pub async fn prompt_with_content_streaming(
        &mut self,
        content: Vec<ContentBlock>,
        streaming_behavior: Option<&str>,
        mut on_event: impl FnMut(Value),
    ) -> Result<Vec<Value>> {
        let mut events = Vec::new();
        self.stream_prompt_with_content(content, streaming_behavior, |event| {
            on_event(event.clone());
            events.push(event);
        })
        .await?;
        Ok(events)
    }

    /// Stream ordered native content without collecting the resulting events.
    ///
    /// The callback owns each event, and the client retains no delivered
    /// transcript. The bounded pipe queue and pre-acknowledgement buffer still
    /// apply; memory does not grow with the number of acknowledged events
    /// unless the callback stores them. Input validation, live controls,
    /// acknowledgement checks, and terminal `agent_end` handling are identical
    /// to [`Self::prompt_with_content_streaming`].
    ///
    /// A normal return means `agent_end` was delivered, including its error
    /// field if the turn failed. Protocol and I/O failures return an error.
    /// Dropping the future closes the transport; to cancel and reuse it, send
    /// [`RpcControlHandle::abort`] and keep polling until the terminal event.
    pub async fn stream_prompt_with_content(
        &mut self,
        content: Vec<ContentBlock>,
        streaming_behavior: Option<&str>,
        on_event: impl FnMut(Value),
    ) -> Result<()> {
        let payload = rpc_native_content_payload(content)?;
        self.prompt_payload_streaming(payload, streaming_behavior, on_event)
            .await
    }

    /// Run one RPC prompt while delivering raw events as soon as they are read.
    ///
    /// Some servers can emit lifecycle events before the prompt response is
    /// flushed. Those events are retained under explicit count/byte bounds and
    /// released in order once the matching success acknowledgement arrives.
    /// A failed acknowledgement never leaks speculative events to the caller.
    /// Delivered events are also retained for the return value; use
    /// [`Self::stream_prompt`] when only the live callback is needed.
    pub async fn prompt_with_options_streaming(
        &mut self,
        message: impl Into<String>,
        images: Option<Vec<ImageContent>>,
        streaming_behavior: Option<&str>,
        mut on_event: impl FnMut(Value),
    ) -> Result<Vec<Value>> {
        let mut events = Vec::new();
        self.stream_prompt(message, images, streaming_behavior, |event| {
            on_event(event.clone());
            events.push(event);
        })
        .await?;
        Ok(events)
    }

    /// Stream text and optional images without collecting the resulting events.
    ///
    /// Unlike [`Self::prompt_with_options_streaming`], this method transfers
    /// every acknowledged event directly to the callback and returns `()`.
    /// The client retains only the bounded pipe queue and pre-acknowledgement
    /// buffer, so it does not accumulate a transcript over long turns.
    /// Callbacks that retain events own that additional memory themselves.
    ///
    /// Success means a terminal `agent_end` event reached the callback; inspect
    /// that event's `error` field for turn failures. Protocol and I/O failures
    /// return an error. A failed acknowledgement exposes no speculative events.
    /// Dropping this future closes the transport. For cooperative cancellation
    /// and continued use, obtain [`Self::control_handle`] first, send its abort,
    /// and keep polling this future until the terminal event arrives.
    pub async fn stream_prompt(
        &mut self,
        message: impl Into<String>,
        images: Option<Vec<ImageContent>>,
        streaming_behavior: Option<&str>,
        on_event: impl FnMut(Value),
    ) -> Result<()> {
        let mut payload = Map::new();
        payload.insert("message".to_string(), Value::String(message.into()));
        if let Some(images) = images {
            payload.insert(
                "images".to_string(),
                serde_json::to_value(images).map_err(|err| Error::Json(Box::new(err)))?,
            );
        }
        self.prompt_payload_streaming(payload, streaming_behavior, on_event)
            .await
    }

    /// Dispatch an already validated prompt through the single response owner.
    /// Public prompt methods choose their wire input shape before reaching
    /// this boundary; only this method allocates the ID and reads stdout.
    async fn prompt_payload_streaming(
        &mut self,
        mut payload: Map<String, Value>,
        streaming_behavior: Option<&str>,
        mut on_event: impl FnMut(Value),
    ) -> Result<()> {
        let request_id = self.next_request_id()?;
        payload.insert("type".to_string(), Value::String("prompt".to_string()));
        payload.insert("id".to_string(), Value::String(request_id.clone()));
        if let Some(streaming_behavior) = streaming_behavior {
            payload.insert(
                "streamingBehavior".to_string(),
                Value::String(streaming_behavior.to_string()),
            );
        }
        let mut operation = self.dispatch_frame(Value::Object(payload)).await?;

        let mut saw_ack = false;
        // Annotated, not inferred: the first USE of the element type is
        // `event.get("type")` in the drain loop below, and the only thing that
        // would constrain it is the `pre_ack.push(item)` further down. Method
        // resolution does not wait, so without this the crate does not compile
        // (E0282).
        let mut pre_ack: Vec<Value> = Vec::new();
        let mut pre_ack_bytes = 0usize;
        loop {
            let item = self.read_json_line().await?;
            let item_type = item.get("type").and_then(Value::as_str);
            if item_type == Some("response") {
                if item.get("id").and_then(Value::as_str) != Some(request_id.as_str()) {
                    continue;
                }
                if item.get("command").and_then(Value::as_str) != Some("prompt") {
                    return Err(Error::api(
                        "RPC prompt acknowledgement used the matching id with the wrong command",
                    ));
                }
                if saw_ack {
                    return Err(Error::api("RPC prompt sent a duplicate acknowledgement"));
                }
                let success = item
                    .get("success")
                    .and_then(Value::as_bool)
                    .ok_or_else(|| {
                        Error::api(
                            "RPC prompt acknowledgement did not include a boolean success flag",
                        )
                    })?;
                if !success {
                    operation.finish();
                    return Err(rpc_error_from_response(&item, "prompt"));
                }
                saw_ack = true;
                // `mem::take` rather than `drain(..)`: same result (the buffer
                // is left empty and refilled by later iterations) and it is
                // what `clippy::iter_with_drain` asks for.
                for event in std::mem::take(&mut pre_ack) {
                    let reached_end =
                        event.get("type").and_then(Value::as_str) == Some("agent_end");
                    on_event(event);
                    if reached_end {
                        operation.finish();
                        return Ok(());
                    }
                }
                continue;
            }

            if !saw_ack {
                let encoded_len = serde_json::to_vec(&item)
                    .map_err(|err| Error::Json(Box::new(err)))?
                    .len();
                if pre_ack.len() >= RPC_MAX_PRE_ACK_EVENTS
                    || encoded_len > RPC_MAX_PRE_ACK_BYTES.saturating_sub(pre_ack_bytes)
                {
                    return Err(Error::api(
                        "RPC prompt emitted too many events before its acknowledgement",
                    ));
                }
                pre_ack_bytes += encoded_len;
                pre_ack.push(item);
                continue;
            }

            let reached_end = item_type == Some("agent_end");
            on_event(item);
            if reached_end {
                operation.finish();
                return Ok(());
            }
        }
    }

    /// Close stdin, drain remaining output, and wait for the subprocess to
    /// finish RPC session persistence and resource cleanup. A successful exit
    /// is required. If the grace period expires, stop the owned process tree
    /// and report the timeout even when forced cleanup succeeds.
    ///
    /// Retained controls are revoked before the first await. Dropping the
    /// future requests forced cleanup, and a worker retains the child and pipes
    /// through reap. This method consumes the client.
    pub async fn shutdown_gracefully(mut self, timeout: Duration) -> Result<()> {
        // Terminal cleanup also owns a transport already closed by a dropped
        // request. Skipping its worker would run the client's blocking Drop
        // on the caller's executor while the previous reap is still pending.
        let mut operation = RpcOperation {
            owner: Arc::clone(&self.owner),
            finished: false,
        };
        self.owner.input_sealed.store(true, Ordering::Release);
        let started = std::time::Instant::now();
        let (completed, completion) = futures::channel::oneshot::channel();
        let worker = std::thread::Builder::new()
            .name("pi-sdk-rpc-shutdown".to_string())
            .spawn(move || {
                let graceful = self.wait_for_eof_exit(started, timeout);
                // Also retire descendants after a natural root exit, including
                // descendants still holding stdout. Do not wait for pipe EOF.
                let cleanup = self.confirm_rpc_cleanup();
                let result = match (graceful, cleanup) {
                    (Err(error), Err(cleanup)) => Err(Error::api(format!(
                        "{error}; RPC subprocess cleanup also failed: {cleanup}"
                    ))),
                    (Err(error), _) | (_, Err(error)) => Err(error),
                    (Ok(()), Ok(())) => Ok(()),
                };
                let _ = completed.send(result);
            })?;
        // The completion carries the cleanup outcome. On future cancellation,
        // the worker still owns and reaps the process without blocking Drop.
        drop(worker);
        let result = completion
            .await
            .map_err(|_| Error::api("RPC subprocess shutdown worker stopped unexpectedly"))?;
        operation.finish();
        result
    }

    fn wait_for_eof_exit(&mut self, started: std::time::Instant, timeout: Duration) -> Result<()> {
        use futures::FutureExt as _;

        let mut stdin_closed = false;
        loop {
            if self.owner.closed.load(Ordering::Acquire) {
                return Err(Error::api(
                    "RPC subprocess graceful shutdown was interrupted",
                ));
            }
            if !stdin_closed {
                // A control already writing a frame owns the pipe until the
                // whole frame is sent. Never block the shutdown deadline on it.
                match self.stdin.try_lock() {
                    Ok(mut stdin) => {
                        drop(stdin.take());
                        stdin_closed = true;
                    }
                    Err(std::sync::TryLockError::WouldBlock) => {}
                    Err(std::sync::TryLockError::Poisoned(_)) => {
                        return Err(Error::api("RPC subprocess stdin writer lock poisoned"));
                    }
                }
            }
            let status = {
                let mut process = self
                    .owner
                    .process
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                process
                    .child
                    .as_mut()
                    .ok_or_else(|| Error::api("RPC subprocess was stopped before graceful exit"))?
                    .try_wait_child()?
            };
            if let Some(status) = status {
                return if status.success() {
                    Ok(())
                } else {
                    Err(Error::api(format!(
                        "RPC subprocess exited with {status} during shutdown"
                    )))
                };
            }
            let remaining = timeout.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                return Err(Error::api("RPC subprocess graceful shutdown timed out"));
            }
            // The reader has a bounded queue. A child may need to write many
            // final frames before it can finish saving and exit. Poll the exit
            // between frames so an inherited stdout descriptor cannot pin us.
            if !matches!(self.stdout.next().now_or_never(), Some(Some(_))) {
                std::thread::sleep(RPC_PIPE_POLL_INTERVAL.min(remaining));
            }
        }
    }

    fn confirm_rpc_cleanup(&mut self) -> Result<()> {
        self.owner.close(false)?;
        self.stdout.close();
        let started = std::time::Instant::now();
        loop {
            let reaped = self
                .owner
                .process
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .reaper
                .as_ref()
                .is_none_or(|reaper| reaper.worker.is_finished());
            let pipes_finished = self
                .reader_worker
                .iter()
                .chain(&self.writer_worker)
                .all(std::thread::JoinHandle::is_finished);
            if reaped && pipes_finished {
                // Collect every worker's actual outcome, including panics.
                return self.shutdown();
            }
            let remaining = RPC_CLEANUP_CONFIRMATION_TIMEOUT.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                // A Windows pipe can still be blocked on a handle duplicated
                // outside our Job. The shutdown worker sends this failure, then
                // its client Drop retains the reaper and joins both workers.
                return Err(Error::api(
                    "RPC subprocess or pipe cleanup remains unconfirmed after forced shutdown",
                ));
            }
            std::thread::sleep(RPC_PIPE_POLL_INTERVAL.min(remaining));
        }
    }

    /// Stop and reap immediately. Use `shutdown_gracefully` to let the server
    /// finish its stdin-EOF persistence and resource cleanup first.
    pub fn shutdown(&mut self) -> Result<()> {
        let result = self.owner.close(true);
        self.stdout.close();
        // If the OS did not stop the child, a Windows pipe may still be in a
        // blocking operation. Preserve the workers for a cleanup retry instead
        // of turning the reported termination failure into an unbounded join.
        result?;
        let reader_panicked = self
            .reader_worker
            .take()
            .is_some_and(|worker| worker.join().is_err());
        let writer_panicked = self
            .writer_worker
            .take()
            .is_some_and(|worker| worker.join().is_err());
        if reader_panicked || writer_panicked {
            Err(Error::api("RPC subprocess pipe worker panicked"))
        } else {
            Ok(())
        }
    }

    fn next_request_id(&self) -> Result<String> {
        next_rpc_request_id(&self.next_request_id)
    }

    // The writer guard spans the "still open" check and the enqueue, so
    // `RpcSubprocessOwner::close` cannot take the sender between them.
    #[allow(clippy::significant_drop_tightening)]
    async fn dispatch_frame(&self, payload: Value) -> Result<RpcOperation> {
        self.owner.ensure_open()?;
        let encoded = encode_rpc_json_line(&payload)?;
        drop(payload);
        // An oversized frame never reaches stdin. Arm the interruption guard
        // only after local validation, so a refused command leaves Pi live.
        let operation = RpcOperation::new(&self.owner)?;
        let (completed, completion) = futures::channel::oneshot::channel();
        {
            let writer = self
                .owner
                .writer
                .lock()
                .map_err(|_| Error::api("RPC subprocess writer queue lock poisoned"))?;
            let writer = writer
                .as_ref()
                .ok_or_else(|| Error::api("RPC subprocess transport is closed"))?;
            writer
                .try_send(RpcWriteRequest { encoded, completed })
                .map_err(|_| Error::api("RPC subprocess writer is unavailable"))?;
        }
        completion.await.map_err(|_| {
            Error::api("RPC subprocess writer stopped before completing the frame")
        })??;
        Ok(operation)
    }

    async fn read_json_line(&mut self) -> Result<Value> {
        self.owner.ensure_open()?;
        self.stdout
            .next()
            .await
            .ok_or_else(|| Error::api("RPC subprocess reader stopped before sending a response"))?
    }

    async fn wait_for_response(
        &mut self,
        request_id: &str,
        command: &str,
        mut on_event: impl FnMut(Value),
    ) -> Result<Value> {
        loop {
            let item = self.read_json_line().await?;
            let Some(item_type) = item.get("type").and_then(Value::as_str) else {
                continue;
            };
            if item_type != "response" {
                on_event(item);
                continue;
            }
            if item.get("id").and_then(Value::as_str) != Some(request_id) {
                continue;
            }
            if item.get("command").and_then(Value::as_str) != Some(command) {
                return Err(Error::api(
                    "RPC response used the matching id with the wrong command",
                ));
            }
            return Ok(item);
        }
    }
}

fn next_rpc_request_id(counter: &AtomicU64) -> Result<String> {
    let id = counter
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            current.checked_add(1)
        })
        .map_err(|_| Error::api("RPC request id space exhausted"))?;
    Ok(format!("rpc-{id}"))
}

#[cfg(unix)]
fn prepare_rpc_pipe(pipe: &impl std::os::fd::AsFd) -> Result<()> {
    let flags = rustix::fs::fcntl_getfl(pipe)
        .map_err(|error| Error::Io(Box::new(std::io::Error::from(error))))?;
    rustix::fs::fcntl_setfl(pipe, flags | rustix::fs::OFlags::NONBLOCK)
        .map_err(|error| Error::Io(Box::new(std::io::Error::from(error))))
}

fn encode_rpc_json_line(payload: &Value) -> Result<Vec<u8>> {
    let mut encoded = Vec::new();
    crate::rpc::write_bounded_rpc_json(
        &mut encoded,
        payload,
        crate::rpc::MAX_RPC_INPUT_FRAME_BYTES,
        "RPC command",
    )?;
    encoded.push(b'\n');
    Ok(encoded)
}

fn write_rpc_bytes(
    stdin: &Mutex<Option<ChildStdin>>,
    owner: &RpcSubprocessOwner,
    encoded: &[u8],
) -> Result<()> {
    let mut stdin = stdin
        .lock()
        .map_err(|_| Error::api("RPC subprocess stdin writer lock poisoned"))?;
    // Admission is checked under the same lock as taking stdin for EOF.
    // A late control cannot reopen or force-stop a gracefully draining child.
    owner.ensure_open()?;
    let stdin = stdin
        .as_mut()
        .ok_or_else(|| Error::api("RPC subprocess stdin is closed"))?;
    let result = write_open_rpc_bytes(stdin, &owner.closed, encoded);
    if result.is_err() {
        let _ = owner.close(false);
    }
    result
}

fn write_open_rpc_bytes(stdin: &mut ChildStdin, closed: &AtomicBool, encoded: &[u8]) -> Result<()> {
    let mut written = 0;
    while written < encoded.len() {
        if closed.load(Ordering::Acquire) {
            return Err(Error::api("RPC subprocess transport is closed"));
        }
        match stdin.write(&encoded[written..]) {
            Ok(0) => return Err(Error::api("RPC subprocess stdin closed during a frame")),
            Ok(count) => written += count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(RPC_PIPE_POLL_INTERVAL);
            }
            Err(error) => return Err(Error::Io(Box::new(error))),
        }
    }
    Ok(())
}

fn read_rpc_json_line(stdout: &mut BufReader<ChildStdout>, closed: &AtomicBool) -> Result<Value> {
    let mut line = Vec::new();
    loop {
        if closed.load(Ordering::Acquire) {
            return Err(Error::api("RPC subprocess transport is closed"));
        }
        let available = match stdout.fill_buf() {
            Ok(available) => available,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(RPC_PIPE_POLL_INTERVAL);
                continue;
            }
            Err(error) => return Err(Error::Io(Box::new(error))),
        };
        if available.is_empty() {
            return Err(Error::api(if line.is_empty() {
                "RPC subprocess exited before sending a response"
            } else {
                "RPC subprocess ended in the middle of a JSON line"
            }));
        }
        if let Some(newline) = available.iter().position(|byte| *byte == b'\n') {
            if newline > RPC_MAX_LINE_BYTES.saturating_sub(line.len()) {
                return Err(Error::api("RPC subprocess JSON line exceeded 128 MiB"));
            }
            line.extend_from_slice(&available[..newline]);
            stdout.consume(newline + 1);
            break;
        }
        if available.len() > RPC_MAX_LINE_BYTES.saturating_sub(line.len()) {
            return Err(Error::api("RPC subprocess JSON line exceeded 128 MiB"));
        }
        let available_len = available.len();
        line.extend_from_slice(available);
        stdout.consume(available_len);
    }
    if line.last() == Some(&b'\r') {
        line.pop();
    }
    serde_json::from_slice(&line).map_err(|err| Error::Json(Box::new(err)))
}

impl Drop for RpcTransportClient {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

fn rpc_error_from_response(response: &Value, command: &str) -> Error {
    let error = response
        .get("error")
        .and_then(Value::as_str)
        .unwrap_or("RPC command failed");
    // The server sends the displayed Session error, including this stable
    // marker. Match it only at the start so provider text quoting a previous
    // failure cannot change the classification of the current request.
    let message = error.strip_prefix("Session error: ").unwrap_or(error);
    if let Some(detail) = message.strip_prefix(Error::SESSION_PERSISTENCE_PREFIX) {
        return Error::session_persistence(format!("RPC {command} failed: {detail}"));
    }
    if response.get("errorCode").and_then(Value::as_str) == Some("cost_cap")
        && let Some(cap) = response.get("costCap")
        && let Some(spent) = cap.get("spent").and_then(Value::as_f64)
        && let Some(limit) = cap.get("cap").and_then(Value::as_f64)
        && spent >= 0.0
        && limit >= 0.0
    {
        return Error::CostCap { spent, cap: limit };
    }
    Error::api(format!("RPC {command} failed: {error}"))
}

/// A durable outgoing snapshot held stable while its replacement is prepared.
/// Dropping this token cancels preparation and releases mutation admission.
/// Install the candidate before consuming the old handle and token with
/// `commit_resource_shutdown`.
pub(crate) struct PreparedSessionShutdown {
    owner_session_id: String,
    owner: asupersync::Cx,
    cost_budget: Option<crate::cost::CostBudget>,
    // Drop the store before mutation admission on an uncommitted token too.
    session: asupersync::sync::OwnedMutexGuard<Session>,
    session_actions: crate::agent::SessionActionAdmissionGate,
    session_action_permit: asupersync::sync::OwnedMutexGuard<()>,
}

impl PreparedSessionShutdown {
    /// The saved source account and ancestry that a fork must retain before
    /// its first save. Cloning it does not activate a candidate writer.
    pub(crate) fn prepared_cost_budget(&self) -> Option<&crate::cost::CostBudget> {
        self.cost_budget.as_ref()
    }

    /// Persist a shared candidate's ancestry, then acknowledge the source
    /// handoff as the final action. The caller must install it synchronously
    /// after this succeeds; dropping a preparation leaves the source live.
    pub(crate) async fn retire_cost_for(&self, replacement: &mut AgentSessionHandle) -> Result<()> {
        let Some(budget) = &self.cost_budget else {
            return Ok(());
        };
        if replacement
            .session
            .agent
            .cost_budget()
            .is_some_and(|active| active.same_tree(budget))
        {
            let mut candidate = asupersync::sync::OwnedMutexGuard::lock(
                Arc::clone(&replacement.session.session),
                &self.owner,
            )
            .await
            .map_err(|error| Error::session(format!("replacement session lock failed: {error}")))?;
            let same_target = crate::cost::same_session_target(&self.session, &candidate);
            let retained = budget.for_replacement(&candidate, true)?;
            retained.checkpoint(&mut candidate)?;
            if replacement.session.save_enabled() {
                candidate.save().await?;
            }
            // A newly saved candidate only now has a native journal identity.
            // Watch independent writers that later resume this active fork.
            let retained = budget.for_replacement(&candidate, true)?;
            // Demoting the previous native source can discover a writer's
            // final bill. Save that reconciled amount before its closed
            // reference is pruned or the replacement becomes current.
            retained.checkpoint(&mut candidate)?;
            if replacement.session.save_enabled() {
                candidate.save().await?;
            }
            drop(candidate);
            replacement.session.agent.set_cost_budget(Some(retained));
            replacement
                .session
                .refresh_extension_completion_host_state();
            // Same-file reload reuses the registered source and keeps its
            // foreground account live.
            if same_target {
                return Ok(());
            }
        }
        // No await or fallible candidate preparation may follow final handoff.
        budget.retire_session(&self.session, &self.owner)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum McpShutdownOutcome {
    #[default]
    NotOwned,
    Released,
    Indeterminate,
}

/// Outcome of exhaustively stopping resources owned by one SDK session handle.
#[derive(Debug, Default)]
pub struct SessionResourceShutdown {
    failures: Vec<String>,
    mcp: McpShutdownOutcome,
}

const SESSION_MCP_SHUTDOWN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
const SESSION_SHUTDOWN_SAVE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

impl SessionResourceShutdown {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.failures.is_empty()
    }

    #[must_use]
    pub const fn completed_cleanly(&self) -> bool {
        self.failures.is_empty()
    }

    /// A replacement may start its MCP manager only after the previous
    /// manager's absence or complete release has been established.
    #[must_use]
    pub(crate) const fn permits_replacement_mcp_activation(&self) -> bool {
        matches!(
            self.mcp,
            McpShutdownOutcome::NotOwned | McpShutdownOutcome::Released
        )
    }

    pub fn failures(&self) -> impl Iterator<Item = &str> {
        self.failures.iter().map(String::as_str)
    }

    pub fn messages(&self) -> impl Iterator<Item = &str> {
        self.failures.iter().map(String::as_str)
    }

    pub(crate) fn fail(&mut self, message: String) {
        self.failures.push(message);
    }
}

impl AgentSessionHandle {
    /// Create a handle from a pre-built `AgentSession` with custom listeners.
    ///
    /// This is useful for tests and advanced embedding scenarios where
    /// the full `create_agent_session()` flow is not needed.
    ///
    /// No fallback event runtime is provisioned here, unlike
    /// [`create_agent_session`]: the caller built the `AgentSession` itself and
    /// owns the decision of what it dispatches on. If it carries extensions
    /// that should observe, install a runtime on it with
    /// `AgentSession::with_runtime_handle` first (bd-8rvry).
    pub const fn from_session_with_listeners(
        session: AgentSession,
        listeners: EventListeners,
    ) -> Self {
        Self {
            session,
            listeners,
            ask_tool: None,
            workspace: None,
            file_argument_options: crate::tools::FileArgumentOptions {
                auto_resize_images: true,
                max_media_bytes: crate::media_tools::DEFAULT_MEDIA_MAX_BYTES,
            },
            // A handle built straight from a session has no options to read a
            // policy from; the caller opts in through `create_agent_session`.
            retry: None,
            failover: None,
            failover_state: crate::failover::FailoverState::new_empty(),
            shared_auth: None,
            shared_auth_epoch: 0,
            event_runtime: None,
        }
    }

    /// Host picker handle for sessions built through [`create_agent_session`].
    /// Cloning is cheap shared state. It exists even when the model-facing
    /// `ask` tool is disabled, so permission prompts remain reachable.
    #[must_use]
    pub fn ask_tool(&self) -> Option<crate::ask::AskTool> {
        self.ask_tool.clone()
    }

    /// Multi-root workspace handle when the session was created with one
    /// (bd-cv653.3.12). Clones share the live root set.
    #[must_use]
    pub fn workspace(&self) -> Option<crate::workspace::WorkspaceHandle> {
        self.workspace.clone()
    }

    #[must_use]
    pub const fn file_argument_options(&self) -> crate::tools::FileArgumentOptions {
        self.file_argument_options
    }

    /// Only the native settings owner updates an already-running session,
    /// after its setting has been saved successfully.
    #[cfg(feature = "ftui")]
    pub(crate) const fn set_file_argument_options(
        &mut self,
        options: crate::tools::FileArgumentOptions,
    ) {
        self.file_argument_options = options;
    }

    /// MCP manager owned by this session, including one attached to a pre-built
    /// [`AgentSession`] before constructing this handle.
    #[must_use]
    pub fn mcp_manager(&self) -> Option<Arc<crate::mcp::McpManager>> {
        self.session.mcp_manager()
    }

    /// Permanently remove this deferred session's MCP manager when the
    /// predecessor's singleton transports were not proven released.
    pub(crate) fn disable_mcp(&mut self) {
        self.session.clear_mcp_manager();
    }

    /// Flush durable state and retain exclusive mutation admission while a
    /// replacement is prepared, without stopping runtime resources. Dropping
    /// the returned token keeps the current session available; a successful
    /// replacement consumes it only after installing its candidate.
    // `&mut self` is deliberate: the preflight must hold exclusive access to
    // the handle while ownership is captured, even though no field is mutated.
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub(crate) async fn preflight_replacement(
        &mut self,
    ) -> std::result::Result<PreparedSessionShutdown, SessionResourceShutdown> {
        let cx = crate::agent_cx::AgentCx::for_current_or_request();
        // Extension mutations take action admission before the store. Keep
        // that order so an in-flight callback can finish before we freeze it.
        let session_actions = self.session.session_action_admission_gate();
        let session_action_permit = match session_actions.acquire(cx.cx()).await {
            Ok(permit) => permit,
            Err(err) => {
                let warning = format!("failed to reserve session replacement: {err}");
                tracing::warn!(event = "sdk.session.shutdown.admission_failed", "{warning}");
                let mut report = SessionResourceShutdown::default();
                report.fail(warning);
                return Err(report);
            }
        };
        let mut session = match asupersync::sync::OwnedMutexGuard::lock(
            Arc::clone(&self.session.session),
            cx.cx(),
        )
        .await
        {
            Ok(session) => session,
            Err(err) => {
                let warning = format!("failed to lock session for resource shutdown: {err}");
                tracing::warn!(
                    event = "sdk.session.shutdown.jobs_owner_failed",
                    "{warning}"
                );
                let mut report = SessionResourceShutdown::default();
                report.fail(warning);
                return Err(report);
            }
        };
        let owner_session_id = session.header.id.clone();
        // Replacing the only live handle must preserve every pending mutation,
        // even when final process shutdown is configured as best-effort or
        // skips its flush. Prebuilt handles may never have prompted, so their
        // live cost source also needs its durable registration receipt before
        // a handoff can capture that source.
        if self.session.save_enabled() {
            let budget = self.session.agent.cost_budget();
            let admission = self.session.provider_admission_gate();
            // A cancelled preflight can leave its blocking writer running
            // after the handle becomes available again. Fence that unknown
            // outcome even when the session has no model cost account.
            let persisted = crate::agent::flush_turn_autosave(
                &mut session,
                &admission,
                crate::session::AutosaveFlushTrigger::Shutdown,
                budget.map(|budget| (budget, cx.cx())),
            )
            .await;
            if let Err(err) = persisted {
                if budget.is_some() {
                    admission.block(err.to_string());
                }
                let warning = format!("failed to flush session autosave: {err}");
                tracing::warn!(event = "sdk.session.shutdown.autosave_failed", "{warning}");
                let mut report = SessionResourceShutdown::default();
                report.fail(warning);
                return Err(report);
            }
        }
        let cost_budget = if self.session.save_enabled() {
            match self
                .session
                .agent
                .cost_budget()
                .map(|budget| budget.prepare_handoff(&session))
                .transpose()
            {
                Ok(budget) => budget,
                Err(error) => {
                    let mut report = SessionResourceShutdown::default();
                    report.fail(format!("failed to prepare model cost ancestry: {error}"));
                    return Err(report);
                }
            }
        } else {
            None
        };
        // Fresh sessions acquire their source path at the first save. Record
        // that acknowledged source before any descendant can be published.
        if let Some(budget) = &cost_budget {
            let admission = self.session.provider_admission_gate();
            if let Err(error) = crate::agent::flush_turn_autosave(
                &mut session,
                &admission,
                crate::session::AutosaveFlushTrigger::Shutdown,
                Some((budget, cx.cx())),
            )
            .await
            {
                admission.block(error.to_string());
                let mut report = SessionResourceShutdown::default();
                report.fail(format!("failed to save model cost ancestry: {error}"));
                return Err(report);
            }
        }
        Ok(PreparedSessionShutdown {
            owner_session_id,
            owner: cx.cx().clone(),
            cost_budget,
            session,
            session_actions,
            session_action_permit,
        })
    }

    /// Revoke each session-owned runtime's admission before any shutdown await.
    /// Retained MCP handles must not keep issuing while persistence or another
    /// resource family is still stopping. The awaited phase confirms cleanup.
    fn begin_runtime_shutdown(
        &self,
        owner_session_id: &str,
    ) -> (
        Result<crate::jobs::JobScopeShutdown>,
        Result<crate::hub::ServiceShutdown>,
    ) {
        let jobs = self.session.agent.job_session_scope().begin_shutdown();
        let services = crate::hub::begin_registry_shutdown(
            &self.session.agent.service_owner(owner_session_id),
        );
        if let Some(manager) = self.mcp_manager() {
            manager.begin_shutdown();
        }
        (jobs, services)
    }

    async fn shutdown_runtime_resources(
        self,
        job_shutdown: Result<crate::jobs::JobScopeShutdown>,
        service_shutdown: Result<crate::hub::ServiceShutdown>,
        persist_shutdown_mutations: bool,
        mut report: SessionResourceShutdown,
    ) -> SessionResourceShutdown {
        let job_result = match job_shutdown {
            Ok(shutdown) => shutdown.finish().await,
            Err(error) => Err(error),
        };
        if let Err(err) = job_result {
            let warning = format!("failed to stop session-owned background jobs: {err}");
            tracing::warn!(event = "sdk.session.shutdown.jobs_failed", "{warning}");
            report.fail(warning);
        }

        let service_result = match service_shutdown {
            Ok(shutdown) => shutdown.finish().await.map(|_| ()),
            Err(error) => Err(error),
        };
        if let Err(error) = service_result {
            let warning = format!("failed to stop session-owned hub services: {error}");
            tracing::warn!(event = "sdk.session.shutdown.services_failed", "{warning}");
            report.fail(warning);
        }

        if let Some(region) = self.session.extensions.as_ref() {
            if !region.shutdown().await {
                let warning =
                    "extension shutdown did not complete cleanly within its budget".to_string();
                tracing::warn!(
                    event = "sdk.session.shutdown.extension_timeout",
                    "{warning}"
                );
                report.fail(warning);
            }
            // Shutdown hooks can append entries or change session metadata.
            // The pre-shutdown save only covers mutations made before those
            // hooks ran. Flush again after the actor has actually stopped,
            // including partial hook effects when a later hook failed.
            // A discarded candidate must never save; a committed replacement
            // may already own this same path and must not be overwritten by
            // the outgoing handle's older transcript.
            if persist_shutdown_mutations
                && self.session.save_enabled()
                && region.runtime_shutdown_confirmed()
            {
                let save = async {
                    let cx = crate::agent_cx::AgentCx::for_current_or_request();
                    let mut session = self
                        .session
                        .session
                        .lock(cx.cx())
                        .await
                        .map_err(|error| {
                            Error::session(format!("final shutdown session lock failed: {error}"))
                        })?;
                    session.flush_autosave_on_shutdown().await
                };
                let result = asupersync::time::timeout(
                    asupersync::time::wall_now(),
                    SESSION_SHUTDOWN_SAVE_TIMEOUT,
                    save,
                )
                .await;
                let failure = match result {
                    Ok(Ok(())) => None,
                    Ok(Err(error)) => Some(format!(
                        "failed to persist extension shutdown mutations: {error}"
                    )),
                    Err(_) => Some(format!(
                        "extension shutdown autosave exceeded {} seconds",
                        SESSION_SHUTDOWN_SAVE_TIMEOUT.as_secs()
                    )),
                };
                if let Some(warning) = failure {
                    tracing::warn!(
                        event = "sdk.session.shutdown.extension_autosave_failed",
                        "{warning}"
                    );
                    report.fail(warning);
                }
            }
        }

        if let Some(manager) = self.mcp_manager() {
            report.mcp = McpShutdownOutcome::Indeterminate;
            if asupersync::time::timeout(
                asupersync::time::wall_now(),
                SESSION_MCP_SHUTDOWN_TIMEOUT,
                manager.shutdown_all(),
            )
            .await
            .is_ok()
            {
                report.mcp = McpShutdownOutcome::Released;
            } else {
                let warning = format!(
                    "MCP manager did not stop within {} seconds",
                    SESSION_MCP_SHUTDOWN_TIMEOUT.as_secs()
                );
                tracing::warn!(event = "sdk.session.shutdown.mcp_timeout", "{warning}");
                report.fail(warning);
            }
        }

        report
    }

    /// Consume an old handle after its prepared replacement has become current,
    /// attempting every independent runtime resource family even after errors.
    pub(crate) async fn commit_resource_shutdown(
        self,
        prepared: PreparedSessionShutdown,
    ) -> SessionResourceShutdown {
        let PreparedSessionShutdown {
            owner_session_id,
            session,
            session_actions,
            session_action_permit,
            ..
        } = prepared;
        // Queued extension work must fail its old-origin check after the
        // commit. Release both guards before awaiting runtime shutdown, whose
        // callbacks may themselves need Session access.
        session_actions.advance_generation();
        drop(session);
        drop(session_action_permit);
        let (job_shutdown, service_shutdown) = self.begin_runtime_shutdown(&owner_session_id);
        self.shutdown_runtime_resources(
            job_shutdown,
            service_shutdown,
            false,
            SessionResourceShutdown::default(),
        )
        .await
    }

    /// Exhaustively discard a newly prepared handle that was never committed.
    /// Its session state is intentionally not autosaved, but every owner-scoped
    /// runtime family is still attempted without process-wide job cleanup.
    pub(crate) async fn discard_uncommitted_resources(self) -> SessionResourceShutdown {
        // Retire this candidate's live registry without resolving the saved
        // owner. A same-ID active handle retains its independent resources,
        // even when the discarded candidate's store cannot be locked.
        let (job_shutdown, service_shutdown) = self.begin_runtime_shutdown("");
        self.shutdown_runtime_resources(
            job_shutdown,
            service_shutdown,
            false,
            SessionResourceShutdown::default(),
        )
        .await
    }

    /// Await shutdown of every runtime resource owned by this session.
    ///
    /// Final driver exit uses this exhaustive seam: persistence or ownership
    /// failures are reported, but they never skip later independent cleanup.
    pub async fn shutdown_owned_resources(self) -> SessionResourceShutdown {
        // Registry ownership needs no durable-ID lookup. Publish all fences
        // before the first lock/save await so cancellation cannot skip cleanup.
        let (job_shutdown, service_shutdown) = self.begin_runtime_shutdown("");
        let mut report = SessionResourceShutdown::default();
        let cx = crate::agent_cx::AgentCx::for_current_or_request();
        match asupersync::sync::OwnedMutexGuard::lock(Arc::clone(&self.session.session), cx.cx())
            .await
        {
            Ok(mut session) => {
                if self.session.save_enabled() {
                    let budget = self.session.agent.cost_budget();
                    // A late-cost journal needs an acknowledged baseline,
                    // including its durable registration receipt, even when
                    // transcript shutdown is normally best-effort.
                    let persisted = if let Some(budget) = budget {
                        let admission = self.session.provider_admission_gate();
                        let persisted = crate::agent::flush_turn_autosave(
                            &mut session,
                            &admission,
                            crate::session::AutosaveFlushTrigger::Shutdown,
                            Some((budget, cx.cx())),
                        )
                        .await;
                        if let Err(error) = &persisted {
                            admission.block(error.to_string());
                        }
                        persisted
                    } else {
                        session.flush_autosave_on_shutdown().await
                    };
                    match persisted {
                        Ok(()) => {
                            if let Some(budget) = budget {
                                let preserved: Result<()> = async {
                                    let prepared = budget.prepare_handoff(&session)?;
                                    prepared.checkpoint(&mut session)?;
                                    session
                                        .flush_autosave(
                                            crate::session::AutosaveFlushTrigger::Shutdown,
                                        )
                                        .await?;
                                    prepared.retire_session(&session, cx.cx())
                                }
                                .await;
                                if let Err(error) = preserved {
                                    report.fail(format!(
                                        "failed to preserve late model spend: {error}"
                                    ));
                                }
                            }
                        }
                        Err(err) => {
                            let warning = format!("failed to flush session autosave: {err}");
                            tracing::warn!(
                                event = "sdk.session.shutdown.autosave_failed",
                                "{warning}"
                            );
                            report.fail(warning);
                            // Accounting can fail before it checkpoints, but
                            // ordinary queued transcript mutations must still
                            // get their final save attempt. This does not
                            // acknowledge the failed account or reopen it.
                            if budget.is_some()
                                && let Err(error) = session
                                    .flush_autosave(crate::session::AutosaveFlushTrigger::Shutdown)
                                    .await
                            {
                                report.fail(format!(
                                    "failed to flush remaining session autosave: {error}"
                                ));
                            }
                        }
                    }
                }
            }
            Err(err) => {
                let warning = format!("failed to lock session for resource shutdown: {err}");
                tracing::warn!(event = "sdk.session.shutdown.store_failed", "{warning}");
                report.fail(warning);
            }
        }
        self.shutdown_runtime_resources(job_shutdown, service_shutdown, true, report)
            .await
    }

    /// Synchronize MCP tools after a named server's trust/test operation.
    /// Returns the number of wrappers added, replaced, or removed.
    ///
    /// Existing names receive their current schemas, withdrawn tools disappear,
    /// and unrelated registrations are preserved. Repeated unchanged catalogs
    /// return zero.
    #[must_use]
    pub fn refresh_mcp_server_tools(&mut self, server_name: &str) -> usize {
        let Some(manager) = self.mcp_manager() else {
            return 0;
        };
        if !manager
            .list()
            .iter()
            .any(|server| server.name == server_name)
        {
            return 0;
        }
        crate::mcp::reconcile_tools(&manager, &self.session.agent.shared_tools())
    }

    /// Start acknowledged MCP servers and mount their cached tools into this
    /// exact Agent. Session replacement calls this only after the previous
    /// handle has been dropped, preventing overlapping singleton transports.
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub(crate) async fn activate_mcp(&mut self) {
        let Some(manager) = self.mcp_manager() else {
            return;
        };
        manager.connect_trusted().await;
        crate::mcp::reconcile_tools(&manager, &self.session.agent.shared_tools());
    }

    /// Bring MCP servers that extensions registered after startup into the
    /// live session (bd-8m21l).
    ///
    /// Startup copies the extension-registered server definitions into the
    /// MCP manager once; a `registerMcpServer` call from a later extension
    /// callback only updated the extension manager's snapshot and stayed
    /// unreachable until restart. This drains the snapshot: every definition
    /// whose name the MCP manager does not know yet is registered under the
    /// same trust gate as at startup, and when anything was new the trusted
    /// servers are connected and their owned tool catalogs are reconciled.
    /// Returns the number of newly registered definitions. Called at the start
    /// of every prompt; cheap when nothing changed.
    pub async fn sync_extension_mcp_registrations(&mut self) -> usize {
        let Some(manager) = self.mcp_manager() else {
            return 0;
        };
        let Some(extensions) = self.extension_manager().cloned() else {
            return 0;
        };
        crate::mcp::sync_extension_registrations(&manager, &extensions, &mut self.session.agent)
            .await
    }

    /// The session store this handle drives, for the rare caller that needs
    /// NON-BLOCKING access to it.
    ///
    /// `/share` is the reason this exists: exporting a session must report
    /// "the session is busy, retry" rather than park a user-cancellable
    /// subprocess flow behind a mutex another task is holding. Anything that
    /// can afford to wait should use [`Self::with_session`] instead, which
    /// cannot leave the lock held across a caller's await.
    #[must_use]
    pub fn session_store(&self) -> Arc<asupersync::sync::Mutex<crate::session::Session>> {
        Arc::clone(&self.session.session)
    }

    /// Whether a tool of this name is installed on the live agent.
    ///
    /// `/tan` is the caller this exists for: the `subagent` tool is opt-in, so
    /// a session without it has to say so plainly rather than fail somewhere
    /// inside the child launch (bd-ydz1t.2).
    #[must_use]
    pub fn has_tool(&self, name: &str) -> bool {
        self.session.agent.has_tool(name)
    }

    /// Create a new abort handle/signal pair for prompt cancellation.
    pub fn new_abort_handle() -> (AbortHandle, AbortSignal) {
        AbortHandle::new()
    }

    /// Register a session-level event listener.
    ///
    /// The listener fires for every [`AgentEvent`] across all future prompts
    /// until removed via [`Self::unsubscribe`].
    ///
    /// Returns a [`SubscriptionId`] that can be used to remove the listener.
    pub fn subscribe(
        &self,
        listener: impl Fn(AgentEvent) + Send + Sync + 'static,
    ) -> SubscriptionId {
        self.listeners.subscribe(Arc::new(listener))
    }

    /// Remove a previously registered event listener.
    ///
    /// Returns `true` if the listener was found and removed.
    pub fn unsubscribe(&self, id: SubscriptionId) -> bool {
        self.listeners.unsubscribe(id)
    }

    /// Access the session-level event listeners.
    pub const fn listeners(&self) -> &EventListeners {
        &self.listeners
    }

    /// Mutable access to session-level event listeners.
    ///
    /// Allows updating typed hooks (`on_tool_start`, `on_tool_end`,
    /// `on_stream_event`) after session creation.
    pub const fn listeners_mut(&mut self) -> &mut EventListeners {
        &mut self.listeners
    }

    // -----------------------------------------------------------------
    // Extensions & Capability Policy
    // -----------------------------------------------------------------

    /// Whether this session has extensions loaded.
    pub const fn has_extensions(&self) -> bool {
        self.session.extensions.is_some()
    }

    /// Return a reference to the extension manager (if extensions are loaded).
    pub fn extension_manager(&self) -> Option<&ExtensionManager> {
        self.session
            .extensions
            .as_ref()
            .map(ExtensionRegion::manager)
    }

    /// Return any non-fatal extension `startup` / `session_start` hook warnings
    /// recorded when this session initialized or reloaded its extensions.
    #[must_use]
    pub fn extension_startup_warnings(&self) -> Vec<String> {
        self.extension_manager()
            .map_or_else(Vec::new, ExtensionManager::startup_warnings)
    }

    /// Return a reference to the extension region (if extensions are loaded).
    ///
    /// The region wraps the extension manager with lifecycle management.
    pub const fn extension_region(&self) -> Option<&ExtensionRegion> {
        self.session.extensions.as_ref()
    }

    /// The compaction settings this session resolved at creation time.
    ///
    /// Reflects [`SessionOptions::compaction_settings`] when an override was
    /// supplied, or the config/model-derived defaults otherwise.
    pub const fn compaction_settings(&self) -> &ResolvedCompactionSettings {
        self.session.compaction_settings()
    }

    // -----------------------------------------------------------------
    // Provider & Model
    // -----------------------------------------------------------------

    /// Return the active provider/model pair.
    pub fn model(&self) -> (String, String) {
        let provider = self.session.agent.provider();
        (provider.name().to_string(), provider.model_id().to_string())
    }

    /// Update the active provider/model pair and persist it to session metadata.
    /// A successful explicit selection ends the previous fallback cycle, even
    /// when the selected model is the fallback that is already running.
    pub async fn set_model(&mut self, provider: &str, model_id: &str) -> Result<()> {
        self.session.set_provider_model(provider, model_id).await?;
        // Clear only after the durable selection commits. A failed selection
        // must leave the existing primary, cooldown and chain cursor intact.
        self.failover_state.clear();
        Ok(())
    }

    /// Select a model and reasoning level together, clamping the level to the
    /// destination model's capabilities. Validation or persistence failure
    /// leaves both live settings and the previous fallback cycle unchanged.
    pub async fn set_model_with_thinking(
        &mut self,
        provider: &str,
        model_id: &str,
        thinking: crate::model::ThinkingLevel,
    ) -> Result<()> {
        self.session
            .set_provider_model_with_thinking(provider, model_id, thinking)
            .await?;
        self.failover_state.clear();
        Ok(())
    }

    /// A terminal's explicit selection also permits its existing native
    /// ad-hoc model syntax, without broadening the public SDK contract.
    pub(crate) async fn set_model_from_origin(
        &mut self,
        provider: &str,
        model_id: &str,
        origin: &crate::extensions::SessionActionOrigin,
    ) -> Result<()> {
        self.session
            .set_provider_model_from_origin(provider, model_id, origin, true)
            .await?;
        self.failover_state.clear();
        Ok(())
    }

    /// Frontends use the same owned automatic planning-role selection.
    /// Preserve prewalk, but retire an older fallback cycle only after durable
    /// install: its cooldown must not silently replace the selected planner.
    pub(crate) async fn set_plan_role_model(
        &mut self,
        provider: &str,
        model: &str,
        thinking: crate::model::ThinkingLevel,
        origin: &crate::extensions::SessionActionOrigin,
        context: Option<&crate::plan::PlanContextOrigin>,
    ) -> Result<bool> {
        let Some(context) = context else {
            return Ok(false);
        };
        let installed = self
            .session
            .set_automatic_model_selection(provider, model, thinking, origin, Some(context))
            .await?;
        if installed {
            self.failover_state.clear();
        }
        Ok(installed)
    }

    /// Arm a one-shot prewalk. Repeated calls preserve an already armed target.
    /// `None` means the destination already matches the active model/reasoning.
    pub async fn arm_prewalk(
        &mut self,
        target: crate::prewalk::PrewalkTarget,
    ) -> Result<Option<crate::prewalk::PrewalkTarget>> {
        self.session.arm_prewalk(target).await
    }

    /// Durably return to a planning model and arm its implementation model.
    /// Both destinations are validated before changing the session. A
    /// successful restart retires the previous automatic fallback cycle.
    pub async fn restart_prewalk(
        &mut self,
        source: crate::prewalk::PrewalkTarget,
        target: crate::prewalk::PrewalkTarget,
    ) -> Result<Option<crate::prewalk::PrewalkTarget>> {
        let armed = self.session.restart_prewalk(source, target).await?;
        self.failover_state.clear();
        Ok(armed)
    }

    #[must_use]
    pub fn prewalk_target(&self) -> Option<&crate::prewalk::PrewalkTarget> {
        self.session.agent.prewalk_target()
    }

    pub fn disarm_prewalk(&mut self) {
        self.session.agent.disarm_prewalk();
    }

    /// Return the currently configured thinking level.
    pub const fn thinking_level(&self) -> Option<crate::model::ThinkingLevel> {
        self.session.agent.stream_options().thinking_level
    }

    /// Alias for thinking level access, matching the SDK naming style.
    pub const fn thinking(&self) -> Option<crate::model::ThinkingLevel> {
        self.thinking_level()
    }

    /// Update thinking level and persist it to session metadata.
    ///
    /// Delegates to [`AgentSession::set_thinking_level`] so the runtime
    /// reconfiguration logic (clamping, history dedupe, persistence) lives in
    /// one place and stays consistent across the SDK handle and the ACP
    /// transport, which both need it.
    pub async fn set_thinking_level(&mut self, level: crate::model::ThinkingLevel) -> Result<()> {
        self.session.set_thinking_level(level).await
    }

    /// Step the thinking level one place through the levels the running model
    /// actually offers, wrapping past the last one back to the first.
    ///
    /// Returns the level now in force, or `None` when there is nothing to
    /// cycle through: a non-reasoning model offers only `Off`, and a model the
    /// registry cannot resolve offers nothing at all. `None` is not an error —
    /// the caller reports it as "this model does not support thinking", the
    /// same as the charmed stack and the `cycle_thinking_level` RPC.
    ///
    /// The level list comes from [`ModelEntry::available_thinking_levels`],
    /// which is the single definition of that policy, and the write goes
    /// through [`Self::set_thinking_level`], so clamping, history dedupe and
    /// persistence behave exactly as they do for an explicit `/thinking`.
    pub async fn cycle_thinking_level(&mut self) -> Result<Option<crate::model::ThinkingLevel>> {
        let Some(entry) = self.session.current_model_entry() else {
            return Ok(None);
        };
        let levels = entry.available_thinking_levels();
        if levels.len() <= 1 {
            return Ok(None);
        }
        let current = self.thinking_level().unwrap_or_default();
        // An unknown current level starts the cycle at the beginning rather
        // than failing: a level clamped away by a model switch must not strand
        // the key.
        let index = levels
            .iter()
            .position(|level| *level == current)
            .unwrap_or(0);
        // `cycle` supplies the wrap, so this reads the same as indexing at
        // `(index + 1) % len` without an index that has to be proven in range.
        // The list is non-empty here, so `nth` always yields.
        let Some(next) = levels.iter().copied().cycle().nth(index + 1) else {
            return Ok(None);
        };
        self.set_thinking_level(next).await?;
        Ok(Some(next))
    }

    /// Update the persisted session display name.
    ///
    /// Records a `SessionInfo` entry with the new name on the leaf path and
    /// flushes session metadata to disk, mirroring how the in-process rename
    /// path works for runtime CLIs that need to retitle a live session.
    pub async fn set_session_name(&mut self, name: impl Into<String>) -> Result<()> {
        let name = name.into();
        let cx = crate::agent_cx::AgentCx::for_current_or_request();
        let admission = self.session.provider_admission_gate();
        let _provider_authority = admission.acquire_transition_authority(cx.cx()).await?;
        let session_actions = self.session.session_action_admission_gate();
        let _session_action_permit = session_actions.acquire(cx.cx()).await?;
        let store = self.session_store();
        let mut guard = asupersync::sync::OwnedMutexGuard::lock(store, cx.cx())
            .await
            .map_err(|e| Error::session(e.to_string()))?;
        let mut candidate = guard.clone();
        candidate.ensure_full_v2_hydration_before_save()?;
        candidate.append_session_info(Some(name));
        self.session
            .install_context_candidate(
                &mut guard,
                candidate,
                false,
                &admission,
                "session rename",
                cx.cx(),
            )
            .await
    }

    /// OMP `/fresh`: reset provider stream state without touching the
    /// transcript. Stream options are rebound to a new session id (which
    /// re-derives the prompt cache key), and a `fresh` custom entry records
    /// the reset. Returns the new id.
    pub async fn fresh_stream_state(&mut self) -> Result<String> {
        let cx = crate::agent_cx::AgentCx::for_current_or_request();
        let admission = self.session.provider_admission_gate();
        let _provider_authority = admission.acquire_transition_authority(cx.cx()).await?;
        let session_actions = self.session.session_action_admission_gate();
        let _session_action_permit = session_actions.acquire(cx.cx()).await?;
        let store = self.session_store();
        let mut guard = asupersync::sync::OwnedMutexGuard::lock(store, cx.cx())
            .await
            .map_err(|e| Error::session(e.to_string()))?;
        let mut candidate = guard.clone();
        candidate.ensure_full_v2_hydration_before_save()?;
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX));
        let new_id = format!("fresh-{now_ms}-{}", uuid::Uuid::new_v4().simple());
        candidate.append_custom_entry(
            "fresh".to_string(),
            Some(serde_json::json!({
                "schema": "pi.fresh.v1",
                "newSessionId": new_id,
                "reason": "operator /fresh: provider cache + stream bookkeeping reset",
            })),
        );
        self.session
            .install_context_candidate(
                &mut guard,
                candidate,
                false,
                &admission,
                "fresh stream state",
                cx.cx(),
            )
            .await?;
        crate::app::rebind_stream_options_session(self.session.agent.stream_options_mut(), &new_id);
        Ok(new_id)
    }

    /// Record an approval-mode change (`/approval`) in the session, as the
    /// classic stack does, so the transition is auditable after the fact.
    pub async fn record_approval_mode(
        &mut self,
        mode: crate::approval::ApprovalMode,
    ) -> Result<()> {
        let cx = crate::agent_cx::AgentCx::for_current_or_request();
        let admission = self.session.provider_admission_gate();
        let _provider_authority = admission.acquire_transition_authority(cx.cx()).await?;
        let session_actions = self.session.session_action_admission_gate();
        let _session_action_permit = session_actions.acquire(cx.cx()).await?;
        let store = self.session_store();
        let mut guard = asupersync::sync::OwnedMutexGuard::lock(store, cx.cx())
            .await
            .map_err(|e| Error::session(e.to_string()))?;
        let mut candidate = guard.clone();
        candidate.ensure_full_v2_hydration_before_save()?;
        candidate.append_custom_entry(
            "approval_mode".to_string(),
            Some(serde_json::json!({"mode": mode.as_str()})),
        );
        self.session
            .install_context_candidate(
                &mut guard,
                candidate,
                false,
                &admission,
                "approval mode",
                cx.cx(),
            )
            .await
    }

    /// Record a user `!` / `!!` shell run (a `BashExecution` message), as
    /// OMP's bash runner does. No turn starts: the next prompt carries the
    /// output to the model, unless the record says `excludeFromContext`.
    pub async fn record_bash_execution(
        &mut self,
        message: crate::session::SessionMessage,
    ) -> Result<()> {
        let cx = crate::agent_cx::AgentCx::for_current_or_request();
        let admission = self.session.provider_admission_gate();
        let _provider_authority = admission.acquire_transition_authority(cx.cx()).await?;
        let session_actions = self.session.session_action_admission_gate();
        let _session_action_permit = session_actions.acquire(cx.cx()).await?;
        let store = self.session_store();
        let mut guard = asupersync::sync::OwnedMutexGuard::lock(store, cx.cx())
            .await
            .map_err(|e| Error::session(e.to_string()))?;
        let mut candidate = guard.clone();
        candidate.ensure_full_v2_hydration_before_save()?;
        candidate.append_message(message);
        self.session
            .install_context_candidate(
                &mut guard,
                candidate,
                false,
                &admission,
                "bash execution",
                cx.cx(),
            )
            .await
    }

    /// `/checkpoint [name] [note]` (bd-cv653.3.7): mark the active context so
    /// a later [`Self::rewind_to_checkpoint`] can collapse everything after it.
    pub async fn mark_checkpoint(
        &mut self,
        name: &str,
        note: Option<&str>,
    ) -> Result<crate::checkpoint::Checkpoint> {
        let cx = crate::agent_cx::AgentCx::for_current_or_request();
        let admission = self.session.provider_admission_gate();
        let _provider_authority = admission.acquire_transition_authority(cx.cx()).await?;
        let session_actions = self.session.session_action_admission_gate();
        let _session_action_permit = session_actions.acquire(cx.cx()).await?;
        let store = self.session_store();
        let mut guard = asupersync::sync::OwnedMutexGuard::lock(store, cx.cx())
            .await
            .map_err(|e| Error::session(e.to_string()))?;
        let mut candidate = guard.clone();
        candidate.ensure_full_v2_hydration_before_save()?;
        let messages = candidate.to_messages_for_current_path();
        let checkpoint = crate::checkpoint::mark_checkpoint(&mut candidate, name, note, &messages);
        self.session
            .install_context_candidate(
                &mut guard,
                candidate,
                false,
                &admission,
                "checkpoint",
                cx.cx(),
            )
            .await?;
        Ok(checkpoint)
    }

    /// `/rewind [name]` (bd-cv653.3.7): collapse the active context since the
    /// named (default: latest) checkpoint into one summarized report. The
    /// session tree keeps every original entry; the rewind is recorded in it.
    /// Summary failures leave the active context unchanged. A checkpoint
    /// removed from the active context by compaction or an earlier rewind
    /// cannot be used until its original branch is restored.
    pub async fn rewind_to_checkpoint(
        &mut self,
        name: Option<&str>,
    ) -> Result<crate::checkpoint::RewindOutcome> {
        let cx = crate::agent_cx::AgentCx::for_current_or_request();
        let admission = self.session.provider_admission_gate();
        // Match compaction's provider-permit contract. Do not hold Session or
        // Session-action authority across provider callbacks: extensions may
        // read or mutate that store while producing the summary.
        let _provider_authority = admission.acquire_transition_authority(cx.cx()).await?;
        let session_actions = self.session.session_action_admission_gate();
        let store = self.session_store();
        let (snapshot, mut candidate, checkpoint, span) = {
            let _session_action_permit = session_actions.acquire(cx.cx()).await?;
            let guard = asupersync::sync::OwnedMutexGuard::lock(Arc::clone(&store), cx.cx())
                .await
                .map_err(|e| Error::session(e.to_string()))?;
            let snapshot = SessionEditSnapshot::capture(&guard)?;
            let mut candidate = guard.clone();
            candidate.ensure_full_v2_hydration_before_save()?;
            let checkpoint =
                crate::checkpoint::find_checkpoint(&candidate, name).ok_or_else(|| {
                    Error::session(name.map_or_else(
                        || String::from("No checkpoints yet — mark one with /checkpoint"),
                        |name| format!("No checkpoint named '{name}'"),
                    ))
                })?;
            let (messages, boundary) = checkpoint
                .entry_id
                .as_deref()
                .and_then(|id| candidate.context_for_checkpoint(id))
                .ok_or_else(|| {
                    Error::session(format!(
                        "Checkpoint '{}' is no longer in the active context after compaction or rewind; restore its branch or mark a new checkpoint",
                        checkpoint.name
                    ))
                })?;
            let span = messages[boundary..].to_vec();
            (snapshot, candidate, checkpoint, span)
        };
        let agent = &self.session.agent;
        if span.is_empty() {
            return Err(Error::session(format!(
                "Nothing to rewind — the active context is already at '{}'.",
                checkpoint.name
            )));
        }
        let privacy = agent.compaction_privacy();
        let settings = crate::compaction::ResolvedCompactionSettings {
            enabled: true,
            ..Default::default()
        };
        let mut stream_options = agent.stream_options().clone();
        self.session
            .refresh_compaction_credential(&mut stream_options)?;
        let summary = crate::checkpoint::summarize_span(
            &span,
            agent.provider(),
            &stream_options,
            &settings,
            &privacy,
        )
        .await?;
        let outcome = crate::checkpoint::RewindOutcome {
            schema: crate::checkpoint::CHECKPOINT_SCHEMA.to_string(),
            checkpoint: checkpoint.name,
            checkpoint_entry_id: checkpoint.entry_id,
            collapsed_messages: span.len(),
            summary_tokens_estimate: (summary.len() / 4) as u64,
            summary,
            tree_preserved: true,
        };
        candidate.append_custom_entry("rewind".to_string(), Some(serde_json::to_value(&outcome)?));
        let _session_action_permit = session_actions.acquire(cx.cx()).await?;
        let mut guard = asupersync::sync::OwnedMutexGuard::lock(store, cx.cx())
            .await
            .map_err(|e| Error::session(e.to_string()))?;
        admission.ensure_allowed()?;
        if SessionEditSnapshot::capture(&guard)? != snapshot {
            return Err(Error::session(
                "Session changed while the rewind summary was running; the result was not applied",
            ));
        }
        self.session
            .install_context_candidate(
                &mut guard,
                candidate,
                true,
                &admission,
                "checkpoint rewind",
                cx.cx(),
            )
            .await?;
        Ok(outcome)
    }

    /// OMP `/retry`: move the session leaf to the parent of the last
    /// retryable user turn, so re-sending its text (returned) lands as a
    /// SIBLING branch. The abandoned turn stays in the tree for `/tree`. The
    /// agent's context is rebuilt from the new path before this returns.
    /// Structured user input is refused before changing the session; use
    /// [`Self::prepare_retry_content`] to retain its ordered content blocks.
    pub async fn prepare_retry(&mut self) -> Result<String> {
        match self.session.prepare_retry_input(true).await? {
            UserContent::Text(text) => Ok(text),
            UserContent::Blocks(_) => Err(Error::session(
                "Structured retry input requires prepare_retry_content",
            )),
        }
    }

    /// Prepare a sibling retry while preserving native text, images, audio,
    /// and video in their original order. Re-send the returned `Text` through
    /// [`Self::prompt`] or the returned `Blocks` through
    /// [`Self::prompt_with_content`].
    ///
    /// The abandoned branch remains in the session tree. The parent leaf is
    /// persisted before the live context changes. A failed save leaves the
    /// live turn intact and fences subsequent provider calls until recovery.
    pub async fn prepare_retry_content(&mut self) -> Result<UserContent> {
        self.session.prepare_retry_content().await
    }

    /// OMP `/branch` and double-Esc rewind: move the session leaf to just
    /// before the user message `entry_id`, so the next prompt lands as its
    /// sibling while the old path stays in the tree. Returns the message
    /// for the editor. The agent's context is rebuilt from the new path and
    /// the move persisted before this returns.
    pub async fn rewind_to_user_message(
        &mut self,
        entry_id: &str,
    ) -> Result<crate::checkpoint::RewindPreparation> {
        let cx = crate::agent_cx::AgentCx::for_current_or_request();
        let admission = self.session.provider_admission_gate();
        let _provider_authority = admission.acquire_transition_authority(cx.cx()).await?;
        let session_actions = self.session.session_action_admission_gate();
        let _session_action_permit = session_actions.acquire(cx.cx()).await?;
        let store = self.session_store();
        let mut guard = asupersync::sync::OwnedMutexGuard::lock(store, cx.cx())
            .await
            .map_err(|e| Error::session(e.to_string()))?;
        let mut candidate = guard.clone();
        candidate.ensure_full_v2_hydration_before_save()?;
        let prepared = crate::checkpoint::rewind_to_user_entry(&mut candidate, entry_id)
            .ok_or_else(|| Error::session(format!("No user message {entry_id} on this branch")))?;
        self.session
            .install_context_candidate(
                &mut guard,
                candidate,
                true,
                &admission,
                "branch rewind",
                cx.cx(),
            )
            .await?;
        Ok(prepared)
    }

    /// Make `entry_id` the current leaf, such as another branch's tip (FTUI
    /// `/tree <n|id>`), and rebuild the agent's context from that path.
    /// Persisted and admitted like [`Self::rewind_to_user_message`].
    pub async fn switch_to_entry(&mut self, entry_id: &str) -> Result<()> {
        let cx = crate::agent_cx::AgentCx::for_current_or_request();
        let admission = self.session.provider_admission_gate();
        let _provider_authority = admission.acquire_transition_authority(cx.cx()).await?;
        let session_actions = self.session.session_action_admission_gate();
        let _session_action_permit = session_actions.acquire(cx.cx()).await?;
        let store = self.session_store();
        let mut guard = asupersync::sync::OwnedMutexGuard::lock(store, cx.cx())
            .await
            .map_err(|e| Error::session(e.to_string()))?;
        let mut candidate = guard.clone();
        candidate.ensure_full_v2_hydration_before_save()?;
        if !candidate.navigate_to(entry_id) {
            return Err(Error::session(format!("No session entry {entry_id}")));
        }
        self.session
            .install_context_candidate(
                &mut guard,
                candidate,
                true,
                &admission,
                "branch switch",
                cx.cx(),
            )
            .await
    }

    /// Read the per-prompt `max_tokens` cap currently configured on the
    /// session's stream options.
    ///
    /// `None` means the provider's default applies (e.g. 4096 for the
    /// openai-compat provider), which can truncate generations that emit
    /// large tool-call arguments. Embedders carrying tool-heavy traffic
    /// should raise this via [`Self::set_max_tokens`].
    pub const fn max_tokens(&self) -> Option<u32> {
        self.session.agent.stream_options().max_tokens
    }

    /// Override the per-prompt `max_tokens` cap.
    ///
    /// Persists for the lifetime of the in-process handle only; not written
    /// to session metadata. Model switches, retries and primary restoration
    /// retain the override. Pass `None` to use the provider's default cap,
    /// including after a model switch.
    pub fn set_max_tokens(&mut self, max_tokens: Option<u32>) {
        self.session.set_max_tokens_override(max_tokens);
    }

    /// `/add-dir` driver (bd-cv653.3.12): validate + add an additional
    /// workspace root on the shared handle and persist the canonical set
    /// into the session header. Relative paths use the saved primary workspace,
    /// including an explicit workdir attachment. New access is published only
    /// after persistence succeeds; an interrupted save fences provider re-entry.
    pub async fn add_workspace_root(&mut self, dir: impl AsRef<Path>) -> Result<String> {
        let dir = dir.as_ref();
        if dir.as_os_str().is_empty() {
            return Err(Error::validation(
                "cannot add an empty path as a workspace root",
            ));
        }
        let mut workspace = self
            .workspace
            .clone()
            .ok_or_else(|| Error::validation("no workspace handle in this session"))?;
        let cx = crate::agent_cx::AgentCx::for_current_or_request();
        let admission = self.session.provider_admission_gate();
        let _provider_authority = admission.acquire_transition_authority(cx.cx()).await?;
        let session_actions = self.session.session_action_admission_gate();
        let _session_action_permit = session_actions.acquire(cx.cx()).await?;
        let mut guard = asupersync::sync::OwnedMutexGuard::lock(self.session_store(), cx.cx())
            .await
            .map_err(|e| Error::session(e.to_string()))?;
        let mut candidate = guard.clone();
        candidate.ensure_full_v2_hydration_before_save()?;
        let cwd = crate::session_workdir::require_session_workdir(&candidate)?;
        let snapshot = workspace.snapshot_or(&cwd);
        crate::session_workdir::check_session_workdir(&candidate, snapshot.primary())?;
        let canonical = crate::workspace::validate_new_root(&resolve_path_for_cwd(dir, &cwd))?;
        let previous_roots = snapshot.additional();
        let mut roots = previous_roots.to_vec();
        let already = snapshot.contains_canonical(&canonical);
        if !already {
            roots.push(canonical.clone());
        }
        candidate.set_additional_roots(&roots);
        self.session
            .install_context_candidate(
                &mut guard,
                candidate,
                false,
                &admission,
                "workspace root grant",
                cx.cx(),
            )
            .await?;
        if !workspace.replace_additional_roots_if_unchanged(previous_roots, roots) {
            // The candidate reached disk, but another host changed live access.
            // Preserve that authority and require deliberate reconciliation.
            guard.set_additional_roots(&workspace.additional_roots());
            let reason = "Workspace roots changed while a root grant was being saved; \
                          live access was not overwritten";
            admission.block(reason.to_string());
            return Err(Error::session_persistence(reason));
        }
        let display = canonical.display().to_string();
        Ok(if already {
            format!("Already a workspace root: {display}")
        } else {
            format!("Workspace root added: {display}")
        })
    }

    /// `/remove-dir` driver (bd-cv653.3.12): revoke an additional root on
    /// the shared handle (immediate for every tool holding a clone) and
    /// persist before reporting success. Relative paths use the saved primary
    /// workspace. A failed or interrupted save keeps access revoked in memory
    /// and fences provider re-entry until the session is recovered.
    pub async fn remove_workspace_root(&mut self, dir: impl AsRef<Path>) -> Result<String> {
        let dir = dir.as_ref();
        if dir.as_os_str().is_empty() {
            return Err(Error::validation(
                "cannot remove an empty workspace root path",
            ));
        }
        let mut workspace = self
            .workspace
            .clone()
            .ok_or_else(|| Error::validation("no workspace handle in this session"))?;
        let cx = crate::agent_cx::AgentCx::for_current_or_request();
        let admission = self.session.provider_admission_gate();
        let _provider_authority = admission.acquire_transition_authority(cx.cx()).await?;
        let session_actions = self.session.session_action_admission_gate();
        let _session_action_permit = session_actions.acquire(cx.cx()).await?;
        let mut guard = asupersync::sync::OwnedMutexGuard::lock(self.session_store(), cx.cx())
            .await
            .map_err(|e| Error::session(e.to_string()))?;
        let mut candidate = guard.clone();
        candidate.ensure_full_v2_hydration_before_save()?;
        let cwd = crate::session_workdir::require_session_workdir(&candidate)?;
        let snapshot = workspace.snapshot_or(&cwd);
        crate::session_workdir::check_session_workdir(&candidate, snapshot.primary())?;
        let canonical = crate::extensions::safe_canonicalize(&resolve_path_for_cwd(dir, &cwd));
        let previous_roots = snapshot.additional();
        let mut roots = previous_roots.to_vec();
        roots.retain(|root| root != &canonical);
        if roots.len() == previous_roots.len() {
            return Ok(format!("Not a workspace root: {}", canonical.display()));
        }
        if !workspace.replace_additional_roots_if_unchanged(previous_roots, roots.clone()) {
            return Err(Error::session(
                "Workspace roots changed while preparing a root removal; retry the removal",
            ));
        }
        // Revocation is conservative: a failed or dropped save must never
        // restore access, including through a later flush of the live Session.
        guard.set_additional_roots(&roots);
        candidate.set_additional_roots(&roots);
        self.session
            .install_context_candidate(
                &mut guard,
                candidate,
                false,
                &admission,
                "workspace root removal",
                cx.cx(),
            )
            .await?;
        if !workspace.replace_additional_roots_if_unchanged(&roots, roots.clone()) {
            guard.set_additional_roots(&workspace.additional_roots());
            let reason = "Workspace roots changed while a root removal was being saved; \
                          live access was not overwritten";
            admission.block(reason.to_string());
            return Err(Error::session_persistence(reason));
        }
        Ok(format!("Workspace root removed: {}", canonical.display()))
    }

    /// Return all model messages for the current session path.
    pub async fn messages(&self) -> Result<Vec<Message>> {
        let cx = crate::agent_cx::AgentCx::for_request();
        let guard = self
            .session
            .session
            .lock(cx.cx())
            .await
            .map_err(|e| Error::session(e.to_string()))?;
        Ok(guard.to_messages_for_current_path())
    }

    /// Return a lightweight state snapshot.
    pub async fn state(&self) -> Result<AgentSessionState> {
        let (provider, model_id) = self.model();
        let thinking_level = self.thinking_level();
        let save_enabled = self.session.save_enabled();
        let cx = crate::agent_cx::AgentCx::for_request();
        let guard = self
            .session
            .session
            .lock(cx.cx())
            .await
            .map_err(|e| Error::session(e.to_string()))?;
        let session_id = Some(guard.header.id.clone());
        let message_count = guard.to_messages_for_current_path().len();

        Ok(AgentSessionState {
            session_id,
            provider,
            model_id,
            thinking_level,
            save_enabled,
            message_count,
        })
    }

    /// Run a read-only closure against the locked session.
    ///
    /// Lets embedding hosts take arbitrary snapshots (message history, header
    /// fields, usage) without the SDK growing one accessor per shape — e.g.
    /// the ftui launch path rebuilds its transcript after a session resume
    /// via `interactive::conversation_from_session`.
    pub async fn with_session<R>(
        &self,
        f: impl FnOnce(&crate::session::Session) -> R,
    ) -> Result<R> {
        let cx = crate::agent_cx::AgentCx::for_request();
        let guard = self
            .session
            .session
            .lock(cx.cx())
            .await
            .map_err(|e| Error::session(e.to_string()))?;
        Ok(f(&guard))
    }

    /// Trigger an immediate compaction pass, regardless of the automatic
    /// threshold and with auto-compaction off too. `instructions`
    /// (`/compact <focus>`) steer the summary. Returns whether it changed
    /// the session; `false` means there was too little history to compact.
    /// The callback and session subscribers receive exactly one
    /// `ManualCompactionStart` / `ManualCompactionEnd` pair for an admitted
    /// request, including a skipped pass, failure, or dropped operation.
    pub async fn compact(
        &mut self,
        instructions: Option<&str>,
        on_event: impl Fn(AgentEvent) + Send + Sync + 'static,
    ) -> Result<bool> {
        let on_event = self.make_combined_callback(on_event);
        self.session.compact_now(instructions, on_event).await
    }

    /// Explicitly cancellable manual compaction. The abort signal can stop
    /// summary generation and prevents installing a cancelled or stale result.
    /// Await completion so provider cleanup and any admitted durable save can
    /// finish; subscribers receive the same paired manual lifecycle events.
    pub async fn compact_with_abort(
        &mut self,
        instructions: Option<&str>,
        abort: AbortSignal,
        on_event: impl Fn(AgentEvent) + Send + Sync + 'static,
    ) -> Result<bool> {
        let on_event = self.make_combined_callback(on_event);
        self.session
            .compact_now_with_abort(instructions, &abort, on_event)
            .await
    }

    /// Compact with an explicit policy for this request. Aggressive mode
    /// halves the keep-recent window without changing automatic settings.
    /// All modes preserve hooks, source validation and durable installation;
    /// shake forwards instructions to hooks without a summary model request.
    pub async fn compact_in_mode_with_abort(
        &mut self,
        mode: ManualCompactionMode,
        instructions: Option<&str>,
        abort: AbortSignal,
        on_event: impl Fn(AgentEvent) + Send + Sync + 'static,
    ) -> Result<bool> {
        let on_event = self.make_combined_callback(on_event);
        self.session
            .compact_now_in_mode_with_abort(mode, instructions, &abort, on_event)
            .await
    }

    /// OMP `/shake`: compaction that drops bulky tool output from the older
    /// span instead of summarizing it with the model (no provider request).
    /// Returns whether it changed the session. Subscribers and the callback
    /// receive manual compaction progress with start mode `"shake"`.
    pub async fn shake(
        &mut self,
        on_event: impl Fn(AgentEvent) + Send + Sync + 'static,
    ) -> Result<bool> {
        let on_event = self.make_combined_callback(on_event);
        self.session.shake_now(on_event).await
    }

    /// Cancellable provider-free manual compaction. Once durable installation
    /// begins, cancellation does not drop its reconciliation transaction.
    pub async fn shake_with_abort(
        &mut self,
        abort: AbortSignal,
        on_event: impl Fn(AgentEvent) + Send + Sync + 'static,
    ) -> Result<bool> {
        let on_event = self.make_combined_callback(on_event);
        self.session.shake_now_with_abort(&abort, on_event).await
    }

    /// Generate and durably install a continuation brief in this session.
    ///
    /// Uses the native handoff transaction, including safe recent-turn
    /// retention, privacy screening, extension hooks and source validation.
    /// Automatic compaction settings do not disable this explicit operation.
    /// Cancellation is cooperative; keep polling until it returns so an
    /// in-progress persistence transaction can finish or retain its fence.
    /// Session subscribers and the supplied callback receive native compaction
    /// events. No user prompt or new session is created.
    pub async fn handoff(
        &mut self,
        focus: &str,
        abort: &AbortSignal,
        on_event: impl Fn(AgentEvent) + Send + Sync + 'static,
    ) -> Result<()> {
        let on_event = self.make_combined_callback(on_event);
        self.session.handoff_now(focus, abort, on_event).await?;
        // Installation has already committed. Caller cancellation must not
        // leave idle observers reading the old, uncompacted Agent projection.
        let cleanup_cx = crate::agent_cx::AgentCx::for_request();
        let messages = self
            .session
            .session
            .lock(cleanup_cx.cx())
            .await
            .map_err(|err| Error::session(err.to_string()))?
            .to_messages_for_current_path();
        self.session.agent.replace_messages(messages);
        Ok(())
    }

    /// Execute a registered command and finish any turns it requests through
    /// `sendUserMessage` or `sendMessage(..., { triggerTurn: true })`.
    /// Subscribers, typed hooks and the supplied callback receive those turns
    /// through the same event fan-out as ordinary SDK prompts. Keep polling
    /// after requesting cancellation so handler and turn cleanup can finish.
    pub async fn execute_extension_command_with_abort(
        &mut self,
        command_name: &str,
        args: &str,
        timeout_ms: u64,
        abort: Option<AbortSignal>,
        on_event: impl Fn(AgentEvent) + Send + Sync + 'static,
    ) -> Result<Value> {
        self.execute_extension_interaction_with_abort(
            crate::extensions::ExtensionInteraction::Command {
                name: command_name.to_string(),
                args: args.to_string(),
            },
            timeout_ms,
            abort,
            on_event,
        )
        .await
    }

    /// Execute a registered shortcut with the same cancellation, generated
    /// turns and subscriber delivery as a registered extension command.
    pub async fn execute_extension_shortcut_with_abort(
        &mut self,
        key_id: &str,
        timeout_ms: u64,
        abort: Option<AbortSignal>,
        on_event: impl Fn(AgentEvent) + Send + Sync + 'static,
    ) -> Result<Value> {
        self.execute_extension_interaction_with_abort(
            crate::extensions::ExtensionInteraction::Shortcut {
                key_id: key_id.to_string(),
            },
            timeout_ms,
            abort,
            on_event,
        )
        .await
    }

    pub(crate) async fn execute_extension_interaction_with_abort(
        &mut self,
        interaction: crate::extensions::ExtensionInteraction,
        timeout_ms: u64,
        abort: Option<AbortSignal>,
        on_event: impl Fn(AgentEvent) + Send + Sync + 'static,
    ) -> Result<Value> {
        let on_event = self.make_combined_callback(on_event);
        self.session
            .execute_extension_interaction_with_abort(interaction, timeout_ms, abort, on_event)
            .await
    }

    /// Access the underlying `AgentSession`.
    pub const fn session(&self) -> &AgentSession {
        &self.session
    }

    /// Mutable access to the underlying `AgentSession`.
    pub const fn session_mut(&mut self) -> &mut AgentSession {
        &mut self.session
    }

    /// Learn durable project facts from the current completed, persisted branch.
    /// The explicit operation works independently of `memory.autoExtract`.
    pub async fn sync_memory(&self) -> Result<crate::memory::MemorySyncReport> {
        self.session.sync_memory().await
    }

    /// The recovery policy used by the next turn. `None` disables both
    /// transient-error retries and fallback-provider requests. Automatic
    /// context-overflow compaction is controlled by the session's compaction
    /// settings and may still shrink the context and continue once.
    pub const fn retry_policy(&self) -> Option<crate::failover::RetryPolicy> {
        self.retry
    }

    /// Change recovery for subsequent turns without discarding fallback
    /// credentials, chain position, or the current primary's cooldown.
    /// Hosts can retain [`Self::retry_policy`] when temporarily disabling it.
    pub const fn set_retry_policy(&mut self, policy: Option<crate::failover::RetryPolicy>) {
        self.retry = policy;
    }

    /// Apply credentials changed by an interactive login/logout to both the
    /// live model and future fallback candidates, retaining the CLI key pin.
    pub fn adopt_auth_storage(&mut self, mut auth: crate::auth::AuthStorage) {
        self.session.scope_auth_storage(&mut auth);
        // Publish the explicit replacement before refreshing the local runtime.
        // Resolving a credential can run a slow command; another owner may
        // publish a newer login/logout while that refresh is still running.
        // Record only the revision actually consumed, never republish the old
        // snapshot after returning from the refresh.
        let published_epoch = self.shared_auth.as_ref().and_then(|shared| {
            shared.lock().ok().map(|mut guard| {
                let epoch = guard.0.saturating_add(1);
                *guard = (epoch, auth.clone());
                epoch
            })
        });
        self.apply_auth_storage(auth);
        if let Some(epoch) = published_epoch {
            self.shared_auth_epoch = epoch;
        }
    }

    /// Refresh this handle from one credential snapshot without publishing it.
    /// Readers and writers both use this local path after releasing the shared
    /// lock so provider refreshes cannot erase a newer shared revision.
    fn apply_auth_storage(&mut self, mut auth: crate::auth::AuthStorage) {
        self.session.scope_auth_storage(&mut auth);
        let previous = self
            .session
            .auth_storage()
            .cloned()
            .or_else(|| self.failover.as_ref().map(|opts| opts.auth.clone()));
        let pre_registry = self.session.model_registry().cloned();
        self.session.adopt_auth_storage(auth.clone());
        let post_registry = self.session.model_registry().cloned();
        if let Some(options) = &mut self.failover {
            let opts = Arc::make_mut(options);
            crate::models::refresh_entries_stored_credentials(
                &mut opts.available_models,
                previous.as_ref(),
                &auth,
            );
            if let (Some(before), Some(after)) = (&pre_registry, &post_registry) {
                for post_entry in after.models() {
                    let was_ready = before
                        .find(&post_entry.model.provider, &post_entry.model.id)
                        .is_some_and(|pre| crate::models::model_entry_is_ready(&pre));
                    let already_admitted = opts.available_models.iter().any(|existing| {
                        existing
                            .model
                            .provider
                            .eq_ignore_ascii_case(&post_entry.model.provider)
                            && existing.model.id.eq_ignore_ascii_case(&post_entry.model.id)
                    });
                    if !was_ready
                        && crate::models::model_entry_is_ready(post_entry)
                        && !already_admitted
                    {
                        opts.available_models.push(post_entry.clone());
                    }
                }
            }
            opts.available_models
                .retain(crate::models::model_entry_is_ready);
            opts.auth = auth;
        }
    }

    /// Update credentials through a shared `Arc<Mutex<...>>` handle and refresh
    /// fallback eligibility dynamically without restarting the session.
    pub fn update_shared_auth_storage(&mut self, f: impl FnOnce(&mut crate::auth::AuthStorage)) {
        let shared = self.ensure_shared_auth_storage();
        let (epoch, updated) = {
            let Ok(mut guard) = shared.lock() else {
                return;
            };
            f(&mut guard.1);
            self.session.scope_auth_storage(&mut guard.1);
            guard.0 = guard.0.saturating_add(1);
            (guard.0, guard.1.clone())
        };
        self.apply_auth_storage(updated);
        self.shared_auth_epoch = epoch;
    }

    pub(crate) fn ensure_shared_auth_storage(
        &mut self,
    ) -> Arc<Mutex<(u64, crate::auth::AuthStorage)>> {
        if let Some(shared) = &self.shared_auth {
            return Arc::clone(shared);
        }
        let initial = self
            .session
            .auth_storage()
            .cloned()
            .or_else(|| self.failover.as_ref().map(|opts| opts.auth.clone()))
            .unwrap_or_else(|| crate::auth::AuthStorage::empty_at(Config::auth_path()));
        let shared = Arc::new(Mutex::new((1_u64, initial)));
        self.shared_auth = Some(Arc::clone(&shared));
        self.shared_auth_epoch = 1;
        shared
    }

    pub(crate) fn sync_shared_auth_if_updated(&mut self) {
        let Some(shared) = self.shared_auth.clone() else {
            return;
        };
        let maybe_updated = shared.lock().ok().and_then(|guard| {
            (guard.0 != self.shared_auth_epoch).then(|| (guard.0, guard.1.clone()))
        });
        if let Some((epoch, auth)) = maybe_updated {
            self.apply_auth_storage(auth);
            self.shared_auth_epoch = epoch;
        }
    }

    /// Consume the handle and return the inner `AgentSession`.
    pub fn into_inner(self) -> AgentSession {
        self.session
    }

    /// Build a combined callback that fans out to the per-prompt callback,
    /// session-level subscribers, and typed hooks.
    fn make_combined_callback<F>(
        &self,
        per_prompt: F,
    ) -> impl Fn(AgentEvent) + Send + Sync + 'static + use<F>
    where
        F: Fn(AgentEvent) + Send + Sync + 'static,
    {
        let listeners = self.listeners.clone();
        // Every SDK operation uses this fan-out, including extension commands
        // and shortcuts whose generated turns do not enter SDK recovery.
        // Keep one forwarder for the whole operation and allocate no terminal
        // messages when the host has not installed a typed stream listener.
        let stream_terminals = listeners
            .on_stream_event
            .as_ref()
            .map(|_| StreamTerminalForwarder::default());
        let stream_projection = listeners
            .on_stream_event
            .as_ref()
            .map(|_| Mutex::new(StreamEventProjection::default()));
        // Extension observation events (bd-82331). Lifecycle events reach
        // extensions from inside the agent loop, but message_* and
        // tool_execution_* only arrive if the surface routes them through a
        // coalescer. Print, RPC and the classic stack each install one; this
        // path did not, so every extension running under the default
        // interactive stack — which is the SDK path since v0.4.0 — silently
        // observed nothing.
        //
        // Installing it here rather than in `interactive_ftui` is deliberate:
        // this is the single fan-out point every SDK event travels through, so
        // a future SDK-based surface inherits the routing instead of having to
        // remember it.
        //
        // Construction is deliberately unconditional when extensions exist.
        // Gating it on `has_any_event_hooks()` here would save four `Arc`
        // allocations per prompt and would be wrong: that answer is computed
        // once, at the start of the turn, while an extension may register a
        // handler part-way through it. The correct fast path is the per-event
        // `has_hook_for` check inside `dispatch_agent_event_lazy`, which
        // re-reads the manager's lock-free snapshot on every event and returns
        // before serializing when nothing is listening. That is where the
        // "subscribes to nothing costs nothing" guarantee actually lives.
        let coalescer = self
            .extension_manager()
            .map(|manager| crate::extensions::EventCoalescer::new(manager.clone()));
        let event_runtime = self.session.runtime_handle().cloned();
        if coalescer.is_some() && event_runtime.is_none() {
            // Nothing to spawn onto: the routing cannot work and would fail
            // silently, which is the exact shape of the bug this fixes. Emitted
            // per prompt rather than once, deliberately — a single line at
            // startup is easy to scroll past, and the condition is static, so
            // repeating it costs nothing and makes it findable from any point
            // in a session transcript.
            tracing::debug!(
                target: "pi::sdk",
                "extensions are loaded but this session has no runtime handle; \
                 message and tool-execution events will not reach them"
            );
        }
        move |event: AgentEvent| {
            if let Some(terminals) = &stream_terminals
                && let Some(terminal) = terminals.missing_terminal(&event)
            {
                listeners.notify_stream_event(&terminal);
            }
            // Typed tool hooks — fire before generic listeners.
            match &event {
                AgentEvent::ToolExecutionStart {
                    tool_name, args, ..
                } => {
                    listeners.notify_tool_start(tool_name, args);
                }
                AgentEvent::ToolExecutionEnd {
                    tool_name,
                    result,
                    is_error,
                    ..
                } => {
                    listeners.notify_tool_end(tool_name, result, *is_error);
                }
                AgentEvent::MessageStart {
                    message: Message::Assistant(_),
                }
                | AgentEvent::MessageEnd {
                    message: Message::Assistant(_),
                } => {
                    if let Some(projection) = &stream_projection {
                        projection
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .reset();
                    }
                }
                AgentEvent::MessageUpdate {
                    assistant_message_event,
                    ..
                } => {
                    if let Some(projection) = &stream_projection {
                        let stream_ev = projection
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .project(assistant_message_event);
                        // Release the projection lock before invoking host code.
                        if let Some(stream_ev) = stream_ev {
                            listeners.notify_stream_event(&stream_ev);
                        }
                    }
                }
                _ => {}
            }

            // Session-level generic subscribers.
            listeners.notify(&event);

            // Extension observation events, batched with lazy serialization.
            // The coalescer skips lifecycle events (already dispatched
            // in-loop) and returns before serializing when no extension has a
            // hook for this event kind, so a session whose extensions
            // subscribe to nothing pays nothing here (bd-82331).
            if let (Some(coal), Some(runtime)) = (coalescer.as_ref(), event_runtime.as_ref()) {
                coal.dispatch_agent_event_lazy(&event, runtime);
            }

            // Per-prompt callback.
            per_prompt(event);
        }
    }
}

/// Preserve authoritative partials when the raw hook history cannot reproduce
/// them. The reconstruction is owned: retaining an agent partial's `Arc` here
/// would force a full copy on the agent's next `Arc::make_mut`.
#[derive(Default)]
struct StreamEventProjection {
    reconstructed: Option<AssistantMessage>,
    tool_call_raw_args: HashMap<usize, String>,
    snapshot_mode: bool,
}

impl StreamEventProjection {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn observe_start(&mut self, partial: &AssistantMessage) {
        if !self.snapshot_mode {
            // Start is not forwarded to this hook. Its seeded content has not
            // reached the listener. Repeated native Starts may refresh metadata
            // while the already-delivered content and JSON prefixes stay valid.
            let content = self
                .reconstructed
                .take()
                .map_or_else(Vec::new, |message| message.content);
            self.reconstructed = Some(AssistantMessage {
                content,
                api: partial.api.clone(),
                provider: partial.provider.clone(),
                model: partial.model.clone(),
                usage: partial.usage.clone(),
                stop_reason: partial.stop_reason,
                stop_details: partial.stop_details.clone(),
                error_message: partial.error_message.clone(),
                timestamp: partial.timestamp,
            });
        }
    }

    fn project(&mut self, event: &AssistantMessageEvent) -> Option<StreamEvent> {
        use crate::model::AssistantMessageEvent as AME;

        let partial = match event {
            AME::Start { partial } => {
                self.observe_start(partial);
                return None;
            }
            AME::Done { .. } | AME::Error { .. } => {
                self.reset();
                return stream_event_from_assistant_message_event(event);
            }
            AME::TextStart { partial, .. }
            | AME::TextDelta { partial, .. }
            | AME::TextEnd { partial, .. }
            | AME::ThinkingStart { partial, .. }
            | AME::ThinkingDelta { partial, .. }
            | AME::ThinkingEnd { partial, .. }
            | AME::ToolCallStart { partial, .. }
            | AME::ToolCallDelta { partial, .. }
            | AME::ToolCallEnd { partial, .. } => partial,
        };

        if !self.snapshot_mode {
            // With no Start baseline, even an index-zero delta could hide
            // usage, provider metadata, or seeded content in its first partial.
            if let Some(message) = &mut self.reconstructed {
                apply_stream_projection_update(message, &mut self.tool_call_raw_args, event);
                if *message == **partial {
                    return stream_event_from_assistant_message_event(event);
                }
            }
            // A snapshot replaces the accumulated state, including any
            // unfinished raw JSON prefix. Stay in snapshot mode until the next
            // response so no later suffix can depend on an unseen prefix.
            self.snapshot_mode = true;
            self.reconstructed = None;
            self.tool_call_raw_args.clear();
        }

        StreamUpdate::from_assistant_event(event).map(|update| StreamEvent::Snapshot {
            partial: Arc::clone(partial),
            update,
        })
    }
}

/// Apply the same indexed mutations as the native agent stream reducer.
/// Only changed text and argument buffers grow; no message is cloned per token.
#[allow(clippy::too_many_lines)]
fn apply_stream_projection_update(
    message: &mut AssistantMessage,
    tool_call_raw_args: &mut HashMap<usize, String>,
    event: &AssistantMessageEvent,
) {
    use crate::model::AssistantMessageEvent as AME;

    match event {
        AME::TextStart { content_index, .. }
        | AME::TextDelta { content_index, .. }
        | AME::TextEnd { content_index, .. } => {
            if *content_index == message.content.len() {
                message
                    .content
                    .push(ContentBlock::Text(TextContent::new("")));
            }
            if let Some(ContentBlock::Text(text)) = message.content.get_mut(*content_index) {
                match event {
                    AME::TextDelta { delta, .. } => text.text.push_str(delta),
                    AME::TextEnd { content, .. } => text.text.clone_from(content),
                    _ => {}
                }
            }
        }
        AME::ThinkingStart { content_index, .. }
        | AME::ThinkingDelta { content_index, .. }
        | AME::ThinkingEnd { content_index, .. } => {
            if *content_index == message.content.len() {
                message
                    .content
                    .push(ContentBlock::Thinking(ThinkingContent {
                        thinking: String::new(),
                        thinking_signature: None,
                    }));
            }
            if let Some(ContentBlock::Thinking(thinking)) = message.content.get_mut(*content_index)
            {
                match event {
                    AME::ThinkingDelta { delta, .. } => thinking.thinking.push_str(delta),
                    AME::ThinkingEnd { content, .. } => thinking.thinking.clone_from(content),
                    _ => {}
                }
            }
        }
        AME::ToolCallStart { content_index, .. }
        | AME::ToolCallDelta { content_index, .. }
        | AME::ToolCallEnd { content_index, .. } => {
            if *content_index == message.content.len() {
                message.content.push(ContentBlock::ToolCall(ToolCall {
                    id: String::new(),
                    name: String::new(),
                    arguments: Value::Null,
                    thought_signature: None,
                }));
            }
            match event {
                AME::ToolCallStart { partial, .. } => {
                    if let Some(ContentBlock::ToolCall(current)) =
                        partial.content.get(*content_index)
                        && let Some(ContentBlock::ToolCall(tool_call)) =
                            message.content.get_mut(*content_index)
                    {
                        if tool_call.id.is_empty() {
                            tool_call.id.clone_from(&current.id);
                        }
                        if tool_call.name.is_empty() {
                            tool_call.name.clone_from(&current.name);
                        }
                    }
                }
                AME::ToolCallDelta { delta, .. } => {
                    let raw = tool_call_raw_args.entry(*content_index).or_default();
                    raw.push_str(delta);
                    if let Some(arguments) = crate::providers::openai::complete_partial_json(raw)
                        && let Some(ContentBlock::ToolCall(tool_call)) =
                            message.content.get_mut(*content_index)
                    {
                        tool_call.arguments = arguments;
                    }
                }
                AME::ToolCallEnd {
                    tool_call: current, ..
                } => {
                    if let Some(ContentBlock::ToolCall(tool_call)) =
                        message.content.get_mut(*content_index)
                    {
                        tool_call.clone_from(current);
                    }
                }
                _ => {}
            }
        }
        AME::Start { .. } | AME::Done { .. } | AME::Error { .. } => {}
    }
}

/// Extract the raw payload from an `AssistantMessageEvent`.
///
/// Callers must first establish that this payload preserves the authoritative
/// partial, as `StreamEventProjection` does for the typed stream hook.
fn stream_event_from_assistant_message_event(
    event: &crate::model::AssistantMessageEvent,
) -> Option<StreamEvent> {
    use crate::model::AssistantMessageEvent as AME;
    match event {
        AME::TextStart { content_index, .. } => Some(StreamEvent::TextStart {
            content_index: *content_index,
        }),
        AME::TextDelta {
            content_index,
            delta,
            ..
        } => Some(StreamEvent::TextDelta {
            content_index: *content_index,
            delta: delta.clone(),
        }),
        AME::TextEnd {
            content_index,
            content,
            ..
        } => Some(StreamEvent::TextEnd {
            content_index: *content_index,
            content: content.clone(),
        }),
        AME::ThinkingStart { content_index, .. } => Some(StreamEvent::ThinkingStart {
            content_index: *content_index,
        }),
        AME::ThinkingDelta {
            content_index,
            delta,
            ..
        } => Some(StreamEvent::ThinkingDelta {
            content_index: *content_index,
            delta: delta.clone(),
        }),
        AME::ThinkingEnd {
            content_index,
            content,
            ..
        } => Some(StreamEvent::ThinkingEnd {
            content_index: *content_index,
            content: content.clone(),
        }),
        AME::ToolCallStart {
            content_index,
            partial,
        } => {
            // #129: recover the tool-call id/name from the partial so the
            // reconstructed stream stays correlatable from the start.
            let (id, name) = match partial.content.get(*content_index) {
                Some(ContentBlock::ToolCall(tc)) => (tc.id.clone(), tc.name.clone()),
                _ => (String::new(), String::new()),
            };
            Some(StreamEvent::ToolCallStart {
                content_index: *content_index,
                id,
                name,
            })
        }
        AME::ToolCallDelta {
            content_index,
            delta,
            ..
        } => Some(StreamEvent::ToolCallDelta {
            content_index: *content_index,
            delta: delta.clone(),
        }),
        AME::ToolCallEnd {
            content_index,
            tool_call,
            ..
        } => Some(StreamEvent::ToolCallEnd {
            content_index: *content_index,
            tool_call: tool_call.clone(),
        }),
        AME::Done { reason, message } => Some(StreamEvent::Done {
            reason: *reason,
            message: (**message).clone(),
        }),
        AME::Error { reason, error } => Some(StreamEvent::Error {
            reason: *reason,
            error: (**error).clone(),
        }),
        AME::Start { .. } => None,
    }
}

fn resolve_path_for_cwd(path: &Path, cwd: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    }
}

fn load_session_config(
    cwd: &Path,
    global_dir: &Path,
    config_override: Option<&Path>,
    workspace_trusted: bool,
) -> Result<Config> {
    Config::load_with_roots_and_project_trust(config_override, global_dir, cwd, workspace_trusted)
}

fn apply_session_out_config(config: &mut Config, options: &SessionOptions) {
    let enabled = options
        .out_enabled
        .or_else(|| config.out.as_ref().and_then(|out| out.enabled))
        .unwrap_or(options.out_default_enabled);
    config.out.get_or_insert_with(Default::default).enabled = Some(enabled);
}

fn build_stream_options_with_optional_key(
    config: &Config,
    api_key: Option<String>,
    selection: &app::ModelSelection,
    session: &Session,
) -> StreamOptions {
    // Match the CLI path (`app::build_stream_options`): prompt caching
    // defaults to short retention, so SDK embedders get the same
    // Anthropic cache breakpoints instead of silently paying full input
    // price. `PI_CACHE_RETENTION` overrides ("long"/"none").
    let cache_retention =
        app::cache_retention_from_env(std::env::var("PI_CACHE_RETENTION").ok().as_deref());
    let mut options = StreamOptions {
        api_key,
        headers: selection.model_entry.headers.clone(),
        session_id: Some(session.header.id.clone()),
        thinking_level: Some(selection.thinking_level),
        cache_retention,
        // Session-scoped cache affinity for OpenAI-shaped requests (gh #188),
        // matching the CLI path.
        prompt_cache_key: app::resolve_prompt_cache_key(
            std::env::var("PI_PROMPT_CACHE_KEY").ok().as_deref(),
            cache_retention,
            Some(session.header.id.as_str()),
        ),
        // Seed the per-request output cap from the model registry's `maxTokens`
        // so embedders inherit the configured limit by default; they can still
        // override it via `set_max_tokens`.
        max_tokens: Some(selection.model_entry.model.max_tokens),
        ..Default::default()
    };

    if let Some(budgets) = &config.thinking_budgets {
        let defaults = ThinkingBudgets::default();
        options.thinking_budgets = Some(ThinkingBudgets {
            minimal: budgets.minimal.unwrap_or(defaults.minimal),
            low: budgets.low.unwrap_or(defaults.low),
            medium: budgets.medium.unwrap_or(defaults.medium),
            high: budgets.high.unwrap_or(defaults.high),
            xhigh: budgets.xhigh.unwrap_or(defaults.xhigh),
            max: budgets.max.unwrap_or(defaults.max),
        });
    }

    options
}

/// Create a fully configured embeddable agent session.
///
/// This is the programmatic entrypoint for non-CLI consumers that want to run
/// Pi sessions in-process.
pub async fn create_agent_session(options: SessionOptions) -> Result<AgentSessionHandle> {
    let mut handle = create_agent_session_deferred_mcp(options).await?;
    handle.activate_mcp().await;
    Ok(handle)
}

/// Build a session without starting acknowledged MCP transports.
///
/// The default FTUI uses this only for atomic `/new` and `/resume` handoff:
/// construct every fallible session component first, await shutdown of the
/// old handle, then call [`AgentSessionHandle::activate_mcp`] so singleton MCP
/// servers are never live in both sessions at once (bd-vjfol).
#[allow(clippy::too_many_lines)]
pub(crate) async fn create_agent_session_deferred_mcp(
    options: SessionOptions,
) -> Result<AgentSessionHandle> {
    let requested_cwd = match options.working_directory.as_deref() {
        Some(path) if path.is_absolute() => path.to_path_buf(),
        Some(path) => {
            let process_cwd = std::env::current_dir()
                .map_err(|e| Error::config(format!("cwd lookup failed: {e}")))?;
            resolve_path_for_cwd(path, &process_cwd)
        }
        None => {
            std::env::current_dir().map_err(|e| Error::config(format!("cwd lookup failed: {e}")))?
        }
    };
    // Resolve caller-supplied locations before discovering a saved workspace.
    // A relative session path must not be reinterpreted inside its own saved
    // cwd once metadata chooses the runtime's project directory.
    let mut resolved_session_path = options
        .session_path
        .as_deref()
        .map(|path| resolve_path_for_cwd(path, &requested_cwd));
    let resolved_session_dir = options
        .session_dir
        .as_deref()
        .map(|path| resolve_path_for_cwd(path, &requested_cwd));
    let saved_workdir = if !options.no_session
        && let Some(path) = resolved_session_path.as_deref()
        && crate::session::session_path_entry_exists(path)?
    {
        Some(crate::session_workdir::inspect_saved_session_workdir(path).await?)
    } else {
        None
    };
    let cwd = if let Some(saved) = &saved_workdir {
        let cwd = saved.resolve_runtime_cwd(
            options
                .working_directory
                .as_ref()
                .map(|_| requested_cwd.as_path()),
        )?;
        if let Some(workspace) = &options.workspace {
            saved.check_runtime_cwd(workspace.snapshot_or(&cwd).primary())?;
        }
        resolved_session_path = Some(saved.source_path.clone());
        cwd
    } else {
        requested_cwd
    };
    let workspace_trusted = if let Some(guard) = &options.workspace_trust_guard {
        guard.validate_workspace(&cwd)?;
        guard.trusted()
    } else {
        options.workspace_trusted
    };

    let mut cli = Cli::try_parse_from(["pi"])
        .map_err(|e| Error::validation(format!("CLI init failed: {e}")))?;
    cli.no_session = options.no_session;
    cli.provider = options.provider.clone();
    cli.model = options.model.clone();
    cli.models = options
        .model_scope
        .as_ref()
        .map(|patterns| patterns.join(","));
    cli.api_key = options.api_key.clone();
    cli.system_prompt = options.system_prompt.clone();
    cli.append_system_prompt = options.append_system_prompt.clone();
    cli.hide_cwd_in_prompt = !options.include_cwd_in_prompt;
    cli.no_context_files = options.no_context_files;
    cli.thinking = options.thinking.map(|t| t.to_string());
    cli.session = resolved_session_path
        .as_ref()
        .map(|p| p.to_string_lossy().to_string());
    cli.session_dir = resolved_session_dir
        .as_ref()
        .map(|p| p.to_string_lossy().to_string());
    if let Some(enabled_tools) = &options.enabled_tools {
        if enabled_tools.is_empty() {
            cli.no_tools = true;
        } else {
            cli.no_tools = false;
            cli.tools = Some(enabled_tools.join(","));
        }
    }

    let (global_dir, config_override) = options.workspace_trust_guard.as_ref().map_or_else(
        || {
            (
                Config::global_dir(),
                Config::config_path_override_from_env(&cwd),
            )
        },
        |guard| {
            (
                guard.global_dir().to_path_buf(),
                guard.config_override().map(Path::to_path_buf),
            )
        },
    );
    let mut startup_bootstrap = options.take_startup_bootstrap();
    let mut config = if let Some(bootstrap) = startup_bootstrap.as_ref() {
        bootstrap.config.clone()
    } else {
        load_session_config(
            &cwd,
            &global_dir,
            config_override.as_deref(),
            workspace_trusted,
        )?
    };
    apply_session_out_config(&mut config, &options);
    let mut session = Session::new(&cli, &config).await?;
    if let Some(saved) = &saved_workdir {
        // Recheck the observation after native transcript validation and
        // before credential refresh, providers, tools or extensions start.
        // This covers source replacement during configuration loading too.
        saved.check_loaded_session(&session)?;
        saved.check_runtime_cwd(&cwd)?;
    } else {
        if !options.no_session
            && let Some(path) = resolved_session_path.as_deref()
            && crate::session::session_path_entry_exists(path)?
        {
            return Err(Error::session(
                "PI_SESSION_WORKDIR_SOURCE_CHANGED: session appeared during startup; \
                 retry discovery before resuming. No workspace was substituted.",
            ));
        }
        session.header.cwd = cwd.display().to_string();
    }
    let workspace = options.workspace.clone().or_else(|| {
        let roots = session.additional_roots();
        if roots.is_empty() {
            return None;
        }
        let mut restored = crate::workspace::WorkspaceHandle::single(&cwd);
        for root in roots {
            if !root.is_absolute() {
                tracing::warn!(path = %root.display(), "Skipping non-absolute saved workspace root");
                continue;
            }
            match crate::workspace::validate_new_root(&root) {
                Ok(canonical) => restored.add_root(&canonical),
                Err(error) => tracing::warn!(%error, "Skipping unavailable saved workspace root"),
            }
        }
        Some(restored)
    });
    if options.workspace.is_some()
        && let Some(workspace) = &workspace
    {
        // An explicit live root set is authoritative and must survive the
        // next save, including CLI --add-dir handed through the FTUI SDK.
        session.set_additional_roots(&workspace.additional_roots());
    }
    let raw_package_dir = options
        .package_dir
        .clone()
        .unwrap_or_else(crate::config::Config::package_dir);
    // bd-jtehj: interpret relative package roots against the session cwd —
    // never the ambient process cwd — before prompt discovery sees them.
    let package_dir = crate::app::stable_package_dir(&raw_package_dir, Some(&cwd));
    let (mut auth, oauth_refresh, mut model_registry) = if let Some(bootstrap) =
        startup_bootstrap.take()
    {
        let mut auth = bootstrap.auth;
        auth.set_command_working_directory(&cwd)?;
        (auth, bootstrap.oauth_refresh, bootstrap.model_registry)
    } else {
        let auth_path = global_dir.join("auth.json");
        let auth_result = AuthStorage::load_async(auth_path.clone()).await;
        let mut auth = match auth_result {
            Ok(auth) => auth,
            Err(err)
                if options
                    .api_key
                    .as_deref()
                    .is_some_and(|k| !k.trim().is_empty()) =>
            {
                tracing::warn!(
                    "stored credentials are unavailable ({err}); continuing with explicit api_key only"
                );
                AuthStorage::empty_at(auth_path)
            }
            Err(err) => return Err(err),
        };
        auth.set_command_working_directory(&cwd)?;
        // gh #218: refresh per provider; only a failure for the provider this
        // session actually selects is an error (checked after selection below).
        let oauth_refresh = auth.refresh_expired_oauth_tokens_report().await;
        if !oauth_refresh.failed.is_empty() {
            tracing::warn!(
                providers = ?oauth_refresh.failed_provider_ids(),
                "stored OAuth credentials could not be refreshed; ignored unless the session selects one of them"
            );
        }
        let models_path = default_models_path(&global_dir);
        let model_registry = ModelRegistry::load(&auth, Some(models_path));
        (auth, oauth_refresh, model_registry)
    };

    let scope_override = config
        .model_scope_overrides
        .as_deref()
        .and_then(|overrides| crate::failover::best_scope_override(overrides, &cwd));
    let scoped_patterns = if let Some(models_arg) = &cli.models {
        app::parse_models_arg(models_arg)
    } else if let Some(patterns) = scope_override.and_then(|scope| scope.enabled_models.clone()) {
        patterns
    } else {
        config.enabled_models.clone().unwrap_or_default()
    };
    // The session owns the extension runtime, so registration must precede
    // final provider selection. Do not persist a provisional model: resumed
    // extension identities and explicit selectors must survive registration.
    let has_extensions = !options.extension_paths.is_empty();
    let scoped_models = if has_extensions {
        // An allowed extension model may not exist in the native catalog yet.
        // Validate the complete scoped pool after registration instead.
        Vec::new()
    } else {
        app::resolve_startup_model_scope(
            &cli,
            &session,
            &scoped_patterns,
            &model_registry,
            &config,
            &cwd,
        )
        .map_err(|error| Error::validation(error.to_string()))?
    };
    let selection = if has_extensions {
        extension_bootstrap::provisional_selection(&model_registry)?
    } else {
        app::select_model_and_thinking(
            &cli,
            &config,
            &session,
            &model_registry,
            &scoped_models,
            &global_dir,
        )
        .map_err(|err| Error::validation(err.to_string()))?
    };
    if !has_extensions {
        app::update_session_for_selection(&mut session, &selection, &model_registry);
    }

    let enabled_tools_owned = cli
        .enabled_tools(&config)
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    let enabled_tools = enabled_tools_owned
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();

    let sdk_test_mode = std::env::var_os("PI_TEST_MODE").is_some();
    // Foreign-format workspace rules (bd-cv653.6.2), shared with the agent's
    // scoped-rule activation below.
    let foreign_rules = if config.foreign_rules_enabled() && !sdk_test_mode && !cli.no_context_files
    {
        crate::context_files::discover_foreign_rules(&cwd)
    } else {
        crate::context_files::ForeignRules::default()
    };
    let system_prompt = app::build_system_prompt(
        &cli,
        &cwd,
        &enabled_tools,
        options
            .skills_prompt
            .as_deref()
            .filter(|block| !block.is_empty()),
        &global_dir,
        &package_dir,
        sdk_test_mode,
        options.include_cwd_in_prompt,
        Some(&foreign_rules),
        &config,
    )
    .map_err(|err| Error::validation(err.to_string()))?;

    let provider = providers::create_provider_with_auth(&selection.model_entry, None, Some(&auth))
        .map_err(|e| Error::provider("sdk", e.to_string()))?;

    let api_key = if has_extensions {
        None
    } else {
        app::resolve_api_key(&auth, &cli, &selection.model_entry)
            .map_err(|err| Error::validation(err.to_string()))?
    };
    if !has_extensions
        && cli.api_key.is_none()
        && let Some(failure) = oauth_refresh.failure_for(&selection.model_entry.model.provider)
    {
        return Err(Error::auth(format!(
            "OAuth token refresh failed for: {} ({})",
            failure.provider, failure.error
        )));
    }

    let stream_options =
        build_stream_options_with_optional_key(&config, api_key, &selection, &session);

    let agent_config = AgentConfig {
        system_prompt: Some(system_prompt),
        max_tool_iterations: options.max_tool_iterations,
        stream_options,
        block_images: config.image_block_images(),
        model_accepts_images: selection
            .model_entry
            .model
            .input
            .contains(&crate::provider::InputType::Image),
        fail_closed_hooks: config.fail_closed_hooks(),
        tool_approval: options.tool_approval.clone(),
        keyword_settings: config.keywords.clone(),
        max_time: options.max_time,
        cost_budget: crate::cost::resolve_budget(
            &session,
            config.session.as_ref(),
            options.warn_cost,
            options.max_cost,
            options.cost_budget.clone(),
        )?,
        turn_recovery: config.turn_recovery_mode(),
        approval_state: options.approval_state.clone(),
        bash_settings: config.bash.clone(),
        // The configured vault mode and patterns. `None` meant the built-in
        // obfuscate default whatever was set, so on the default (SDK-built)
        // stack `block` quietly became `obfuscate`, `off` was ignored and
        // user `extra_patterns` never applied.
        secrets: config.secrets.clone(),
    };

    let factory_context = ToolFactoryContext {
        mutation_recorder: options.mutation_recorder.as_ref(),
        workspace: workspace.as_ref(),
        workspace_trusted,
        workspace_trust_guard: options.workspace_trust_guard.as_ref(),
    };
    let tools = options.tool_factory.as_ref().map_or_else(
        // The default registry carries an undo recorder (bd-cv653.3.13) so
        // SDK-driven surfaces (ftui, embedders) can offer /undo //redo too.
        || {
            if cli.builtin_tools_disabled(&config) {
                return ToolRegistry::without_builtins(Some(&config));
            }
            let mut registry = ToolRegistry::with_builtin_tool_policy(
                &enabled_tools,
                &cwd,
                Some(&config),
                Some(options.mutation_recorder.clone().unwrap_or_default()),
                workspace.as_ref(),
                workspace_trusted,
                options.workspace_trust_guard.as_ref(),
                cli.implicit_tools_allowed(&config),
            );
            registry.promote_tools(&cli.explicit_tools());
            registry
        },
        |factory| {
            factory.create_tool_registry_with_context(
                &enabled_tools,
                &cwd,
                &config,
                &factory_context,
            )
        },
    );
    // Permission prompts belong to the host, not to the model-facing ask
    // capability. Every registry owns one picker even when "ask" is disabled.
    let host_ask = tools.host_ask_tool();
    let mut agent = Agent::new(provider, tools, agent_config);
    agent.restore_session_plan_restrictions(&session)?;
    let session_arc = Arc::new(asupersync::sync::Mutex::new(session));

    let compaction_settings = options.compaction_settings.clone().unwrap_or_else(|| {
        config.resolved_compaction_settings(selection.model_entry.model.context_window)
    });

    let mut agent_session = AgentSession::new(
        agent,
        Arc::clone(&session_arc),
        !cli.no_session,
        compaction_settings,
    );
    if let Some(handle) = options.runtime_handle.clone() {
        agent_session = agent_session.with_runtime_handle(handle);
    }
    // settings.json `steeringMode` / `followUpMode`. The classic UI and RPC
    // apply them to their own agents; without this every SDK-built session,
    // the default FTUI included, delivered queued messages one at a time
    // whatever was configured. Extensions enabled below copy these modes.
    agent_session.set_queue_modes(config.steering_queue_mode(), config.follow_up_queue_mode());
    agent_session.set_api_key_override(options.api_key.clone());
    // Native tools invoked by extension startup use the same scoped auth as
    // later turns. Final model selection may refresh it again below.
    agent_session.set_auth_storage(auth.clone());
    agent_session.set_memory_settings(config.memory.as_ref());
    agent_session.advisor = options.advisor.as_ref().map(|options| {
        options
            .runtime()
            .with_secrets_settings(config.secrets.as_ref())
    });
    if foreign_rules.scoped_rules().next().is_some() {
        agent_session
            .agent
            .set_foreign_scoped_rules(foreign_rules.rules.clone(), cwd.clone());
    }
    if !sdk_test_mode && !cli.no_context_files {
        agent_session
            .agent
            .set_stream_rule_source(crate::stream_rules::StreamRuleSource::new(
                cwd.clone(),
                global_dir.clone(),
                workspace_trusted,
            ))?;
    }
    // Session-coupled todo tool joins after construction (opt-in), matching
    // the CLI wiring in main.rs.
    if enabled_tools.contains(&"todo") {
        let todo_session = Arc::clone(&agent_session.session);
        agent_session.agent.extend_tools(vec![
            Box::new(crate::todo::TodoTool::new(todo_session)) as Box<dyn crate::tools::Tool>
        ]);
    }
    // The host picker always exists. Enabling "ask" grants the model the
    // structured-question tool by exposing this same shared handle in the
    // schema; disabling it does not remove the host's authorization surface.
    let ask_tool_handle = Some(host_ask.clone());
    if enabled_tools.contains(&"ask") {
        agent_session.agent.extend_tools(vec![
            Box::new(host_ask.clone()) as Box<dyn crate::tools::Tool>
        ]);
    }
    // Approval prompts bridge through the host picker whether or not the
    // model-facing ask tool is enabled.
    if let Some(approval_state) = &options.approval_state
        && options.tool_approval.is_none()
    {
        agent_session
            .agent
            .set_tool_approval(Some(crate::ask::approval_handler_via_ask(
                host_ask,
                approval_state.clone(),
            )));
    }

    agent_session.initialize_cost_journal().await?;

    if has_extensions {
        let extension_paths = options
            .extension_paths
            .iter()
            .map(|path| resolve_path_for_cwd(path, &cwd))
            .collect::<Vec<_>>();
        let resolved_ext_policy =
            config.resolve_extension_policy_with_metadata(options.extension_policy.as_deref());
        let resolved_repair_policy =
            config.resolve_repair_policy_with_metadata(options.repair_policy.as_deref());

        agent_session.set_extension_project_trust(&cwd, workspace_trusted);
        agent_session
            .enable_extensions_with_policy(
                &enabled_tools,
                &cwd,
                Some(&config),
                &extension_paths,
                Some(resolved_ext_policy.policy),
                Some(resolved_repair_policy.effective_mode),
                None,
                crate::agent::ExtensionHostConfiguration {
                    ui_handler: options.extension_ui_handler.clone(),
                    persist_permission_decisions: options.persist_extension_permissions,
                    cli_flags: options.extension_flags.clone(),
                },
            )
            .await?;
        extension_bootstrap::finish_selection(
            &mut agent_session,
            &mut model_registry,
            &mut auth,
            extension_bootstrap::SelectionInputs {
                cli: &cli,
                config: &config,
                cwd: &cwd,
                scoped_patterns: &scoped_patterns,
                global_dir: &global_dir,
                oauth_refresh: &oauth_refresh,
                preserve_compaction_window: options.compaction_settings.is_some(),
            },
        )
        .await?;
    }

    // Extensions observe through a coalescer that spawns onto a runtime
    // (bd-82331). Every surface in this repo now supplies one, but an embedder
    // that loads extensions and omits `runtime_handle` would still get the four
    // lifecycle events and nothing else, with no error — the exact failure
    // bd-82331 existed to remove. Build one rather than leave the trap set for
    // everyone outside this tree, and say so at debug: four worker threads
    // appearing because you loaded an extension should not be a surprise
    // (bd-8rvry).
    //
    // Gated on extensions actually being loaded, so a session that will never
    // dispatch an observation event allocates nothing.
    let event_runtime = if options.runtime_handle.is_none() && agent_session.extensions.is_some() {
        match asupersync::runtime::RuntimeBuilder::new().build() {
            Ok(runtime) => {
                agent_session = agent_session.with_runtime_handle(runtime.handle());
                tracing::debug!(
                    target: "pi::sdk",
                    "extensions are loaded and no runtime handle was supplied; built one so \
                     message and tool-execution events reach them"
                );
                Some(runtime)
            }
            Err(err) => {
                // Deliberately not fatal. Everything except extension
                // observation still works, and refusing to create the session
                // would be a worse trade than the degradation it replaces —
                // but it is a warning, not a debug line, because the events
                // really are being dropped.
                tracing::warn!(
                    target: "pi::sdk",
                    error = %err,
                    "extensions are loaded but no runtime could be built for them; message and \
                     tool-execution events will not reach extensions on this session"
                );
                None
            }
        }
    } else {
        None
    };

    if let Some(mcp) = &options.mcp {
        let global_dir = mcp.global_dir.clone().unwrap_or_else(|| global_dir.clone());
        let manager = Arc::new(crate::mcp::McpManager::bootstrap(
            &cwd,
            &global_dir,
            &mcp.config_paths,
            workspace_trusted && config.mcp_project_config_enabled(),
        )?);
        if let Some(extension_manager) = agent_session
            .extensions
            .as_ref()
            .map(ExtensionRegion::manager)
        {
            for spec in extension_manager.extension_mcp_servers() {
                let name = spec.get("name").and_then(Value::as_str).unwrap_or_default();
                if !name.is_empty() {
                    manager.register_extension_server(name, &spec);
                }
            }
        }
        // The native session is the single resource owner. SDK access,
        // extension synchronization and teardown must observe this same
        // registry, including when a caller later unwraps the handle.
        agent_session.set_mcp_manager(manager);
    }

    agent_session.set_model_registry(model_registry.clone());
    agent_session.set_auth_storage(auth);

    let history = {
        let cx = crate::agent_cx::AgentCx::for_request();
        let guard = session_arc
            .lock(cx.cx())
            .await
            .map_err(|e| Error::session(e.to_string()))?;
        // A recovered planning gate also needs its session-owned submission
        // tool. Bind after extension publication so a foreign helper cannot
        // replace the native manual-review and checkpoint contract.
        crate::plan::bind_recovered_plan_submission(&mut agent_session, &guard);
        guard.to_messages_for_current_path()
    };
    if !history.is_empty() {
        agent_session.agent.replace_messages(history);
    }

    if let Some(target) = options.prewalk {
        agent_session.arm_prewalk(target).await?;
    }

    let mut listeners = EventListeners::new();
    if let Some(on_event) = options.on_event {
        listeners.subscribe(on_event);
    }
    listeners.on_tool_start = options.on_tool_start;
    listeners.on_tool_end = options.on_tool_end;
    listeners.on_stream_event = options.on_stream_event;
    let failover_state = match options.failover.as_ref() {
        None => crate::failover::FailoverState::new_empty(),
        Some(failover) => {
            let cx = crate::agent_cx::AgentCx::for_request();
            let inner = agent_session.session.lock(cx.cx()).await.ok();
            inner.as_deref().map_or_else(
                || crate::failover::FailoverState::with_cooldown_secs(failover.cooldown_secs),
                |s| {
                    crate::failover::FailoverState::reconstruct_from_session(
                        s,
                        failover.cooldown_secs,
                        chrono::Utc::now(),
                    )
                },
            )
        }
    };
    let failover = options.failover.map(|mut options| {
        agent_session.scope_auth_storage(&mut options.auth);
        Arc::new(options)
    });
    let shared_auth = agent_session
        .auth_storage()
        .cloned()
        .map(|auth| Arc::new(Mutex::new((1_u64, auth))));
    let shared_auth_epoch = u64::from(shared_auth.is_some());
    Ok(AgentSessionHandle {
        session: agent_session,
        listeners,
        ask_tool: ask_tool_handle,
        workspace,
        file_argument_options: crate::tools::FileArgumentOptions::from_config(&config),
        retry: options.retry,
        failover_state,
        failover,
        shared_auth,
        shared_auth_epoch,
        event_runtime,
    })
}

#[cfg(test)]
mod tests {
    mod recovery;

    use super::*;
    use asupersync::runtime::RuntimeBuilder;
    use asupersync::runtime::reactor::create_reactor;
    use asupersync::sync::Mutex as AsyncMutex;
    use std::env;
    use std::sync::{Arc, Mutex};
    use tempfile::tempdir;

    #[test]
    fn rpc_bash_result_omits_absent_capture() {
        let payload = serde_json::json!({
            "output": "done\n",
            "exitCode": 0,
            "cancelled": false,
            "truncated": false,
            "fullOutputPath": null,
        });
        let result: RpcBashResult =
            serde_json::from_value(payload.clone()).expect("bash response without capture");

        assert!(result.capture.is_none());
        assert_eq!(
            serde_json::to_value(result).expect("bash response"),
            payload
        );
    }

    #[test]
    fn rpc_bash_result_reads_complete_capture_metadata() {
        let result: RpcBashResult = serde_json::from_value(serde_json::json!({
            "output": "done\n",
            "exitCode": 0,
            "cancelled": false,
            "truncated": false,
            "fullOutputPath": null,
            "capture": {"outputComplete": true},
        }))
        .expect("bash response with complete capture");

        assert_eq!(
            result.capture,
            Some(crate::tools::BashCapture {
                output_complete: true,
                artifact_truncated: false,
                artifact_error: None,
                artifact_path: None,
            })
        );
    }

    #[test]
    fn rpc_bash_result_preserves_incomplete_capture_metadata() {
        for (output_complete, artifact_truncated, artifact_error, artifact_path) in [
            (false, false, None, Some("/tmp/pi-bash-partial.log")),
            (true, true, None, Some("/tmp/pi-bash-capped.log")),
            (true, false, Some("artifact write failed"), None),
        ] {
            let payload = serde_json::json!({
                "output": "retained tail\n",
                "exitCode": 0,
                "cancelled": false,
                "truncated": true,
                "fullOutputPath": null,
                "capture": {
                    "outputComplete": output_complete,
                    "artifactTruncated": artifact_truncated,
                    "artifactError": artifact_error,
                    "artifactPath": artifact_path,
                },
            });
            let result: RpcBashResult =
                serde_json::from_value(payload.clone()).expect("bash capture limitations");

            assert_eq!(result.exit_code, 0);
            assert!(!result.cancelled);
            assert!(result.full_output_path.is_none());
            assert_eq!(
                result.capture,
                Some(crate::tools::BashCapture {
                    output_complete,
                    artifact_truncated,
                    artifact_error: artifact_error.map(str::to_string),
                    artifact_path: artifact_path.map(str::to_string),
                })
            );
            assert_eq!(
                serde_json::to_value(result).expect("bash response"),
                payload
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn rpc_compaction_policy_methods_preserve_wire_events_and_connection() {
        let mut client = RpcTransportClient::connect(RpcTransportOptions {
            binary_path: PathBuf::from("/bin/bash"),
            args: vec![
                "-c".to_string(),
                r#"
for round in 1 2 3 4; do
    IFS= read -r -t 5 command || exit 1
    printf '%s\n' '{"type":"manual_compaction_start"}'
    printf '%s\n' '{"type":"manual_compaction_end","aborted":false}'
    printf '{"type":"response","id":"rpc-%s","command":"compact","success":true,"data":{"summary":"retained decisions","firstKeptEntryId":"kept","tokensBefore":4000,"tokensAfter":1000,"details":{"request":%s}}}\n' "$round" "$command"
done
IFS= read -r -t 5 query || exit 1
printf '{"type":"response","id":"rpc-5","command":"probe","success":true,"data":%s}\n' "$query"
"#
                .to_string(),
            ],
            cwd: None,
        })
        .expect("spawn compaction protocol fixture");
        for (mode, wire_mode) in [
            (ManualCompactionMode::Summary, "summary"),
            (ManualCompactionMode::Aggressive, "aggressive"),
            (ManualCompactionMode::Shake, "shake"),
        ] {
            let mut events = Vec::new();
            let result = if mode == ManualCompactionMode::Summary {
                run_async(
                    client.compact_with_events(Some("retain decisions"), |event| {
                        events.push(event);
                    }),
                )
            } else {
                run_async(client.compact_in_mode_with_events(
                    mode,
                    Some("retain decisions"),
                    |event| events.push(event),
                ))
            }
            .expect("policy returns typed terminal result");
            assert_eq!(result.summary, "retained decisions");
            assert_eq!(result.tokens_after, 1000);
            assert_eq!(result.details["request"]["mode"], wire_mode);
            assert_eq!(
                result.details["request"]["customInstructions"],
                "retain decisions",
            );
            assert_eq!(events.len(), 2);
            assert_eq!(events[0]["type"], "manual_compaction_start");
            assert_eq!(events[1]["type"], "manual_compaction_end");
        }
        let result = run_async(client.compact_in_mode(ManualCompactionMode::Shake, None))
            .expect("nonstreaming policy method");
        assert_eq!(result.details["request"]["mode"], "shake");
        assert!(
            result.details["request"]
                .get("customInstructions")
                .is_none()
        );
        let probe = run_async(client.request("probe", Map::new()))
            .expect("terminal responses leave the connection reusable");
        assert_eq!(probe["id"], "rpc-5");
        client.shutdown().expect("subprocess shutdown");
    }

    #[cfg(unix)]
    mod rpc_bash_control {
        use super::*;
        use crate::ask::{AskAnswer, AskResponse};

        fn bridge(script: &str, cwd: Option<PathBuf>) -> RpcTransportClient {
            RpcTransportClient::connect(RpcTransportOptions {
                binary_path: PathBuf::from("/bin/bash"),
                args: vec!["-c".to_string(), script.to_string()],
                cwd,
            })
            .expect("spawn Bash protocol fixture")
        }

        #[test]
        fn shutdown_after_interrupted_request_yields_until_pipe_cleanup() {
            let mut client = bridge("IFS= read -r frame; exec sleep 60", None);
            let control = client.control_handle();
            run_async(async {
                let mut request = Box::pin(client.request("probe", Map::new()));
                assert!(futures::poll!(request.as_mut()).is_pending());
                drop(request);
            });
            assert!(control.abort().is_err());

            // Keep the real reader join pending until our executor can run
            // its next step, like a pipe whose final handle is held elsewhere.
            // The timeout ensures a synchronous-join regression fails cleanly.
            let reader = client.reader_worker.take().unwrap();
            let (release, wait) = std::sync::mpsc::channel();
            client.reader_worker = Some(std::thread::spawn(move || {
                reader.join().expect("real subprocess reader");
                let _ = wait.recv_timeout(Duration::from_secs(10));
            }));
            let mut transport = SessionTransport::RpcSubprocess(client);
            let error = run_async(async {
                let mut shutdown = Box::pin(transport.shutdown());
                assert!(
                    futures::poll!(shutdown.as_mut()).is_pending(),
                    "the executor must remain available to release the pipe"
                );
                release.send(()).expect("pipe cleanup still pending");
                shutdown.await.unwrap_err().to_string()
            });
            assert!(error.contains("graceful shutdown was interrupted"), "{error}");
            let repeated = run_async(transport.shutdown()).unwrap_err();
            assert_eq!(repeated.to_string(), error);
        }

        #[test]
        fn control_aborts_pending_bash_and_preserves_the_connection() {
            let directory = tempdir().expect("fixture directory");
            let mut client = bridge(
                r#"
IFS= read -r -t 5 command || exit 1
printf '%s\n' "$command" > command.json
: > ready
IFS= read -r -t 5 control || exit 1
printf '%s\n' "$control" > control.json
printf '%s\n' '{"type":"response","id":"rpc-2","command":"abort_bash","success":true}'
printf '%s\n' '{"type":"response","id":"rpc-1","command":"bash","success":true,"data":{"output":"retained tail","exitCode":130,"cancelled":true,"truncated":true,"fullOutputPath":null,"capture":{"outputComplete":false,"artifactTruncated":true,"artifactPath":"partial-output.log"}}}'
IFS= read -r -t 5 query || exit 1
printf '{"type":"response","id":"rpc-3","command":"probe","success":true,"data":%s}\n' "$query"
"#,
                Some(directory.path().to_path_buf()),
            );
            let control = client.control_handle();
            let abort_control = control.clone();
            let ready = directory.path().join("ready");
            let aborter = std::thread::spawn(move || {
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while !ready.exists() {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "fixture must receive Bash before abort is dispatched"
                    );
                    std::thread::sleep(Duration::from_millis(5));
                }
                abort_control.abort_bash()
            });

            let result = run_async(client.bash("long-running-command"))
                .expect("Bash must finish after control dispatch");
            assert_eq!(
                aborter
                    .join()
                    .expect("abort thread")
                    .expect("abort dispatched"),
                "rpc-2"
            );
            assert!(result.cancelled);
            assert_eq!(result.exit_code, 130);
            assert_eq!(result.output, "retained tail");
            assert_eq!(
                result.capture,
                Some(crate::tools::BashCapture {
                    output_complete: false,
                    artifact_truncated: true,
                    artifact_error: None,
                    artifact_path: Some("partial-output.log".to_string()),
                })
            );
            for (name, expected) in [
                (
                    "command.json",
                    serde_json::json!({
                        "type": "bash", "id": "rpc-1", "command": "long-running-command",
                    }),
                ),
                (
                    "control.json",
                    serde_json::json!({"type": "abort_bash", "id": "rpc-2"}),
                ),
            ] {
                let actual: Value = serde_json::from_slice(
                    &std::fs::read(directory.path().join(name)).expect("recorded pipe frame"),
                )
                .expect("recorded JSON");
                assert_eq!(actual, expected);
            }
            let next = run_async(client.request("probe", Map::new()))
                .expect("cancelled Bash leaves the response lane usable");
            assert_eq!(next, serde_json::json!({"type": "probe", "id": "rpc-3"}));
            client.shutdown().expect("shutdown fixture");
            assert!(control.abort_bash().is_err(), "shutdown revokes control");
        }

        #[test]
        fn bash_events_allow_ui_and_ask_replies_without_stealing_the_result() {
            let mut client = bridge(
                r#"
IFS= read -r -t 5 command || exit 1
printf '{"type":"fixture_command","frame":%s}\n' "$command"
printf '%s\n' '{"type":"extension_ui_request","id":"hook-confirm","requestGeneration":41,"method":"confirm","title":"Continue hook?"}'
IFS= read -r -t 5 reply || exit 1
printf '{"type":"fixture_reply","frame":%s}\n' "$reply"
printf '%s\n' '{"type":"response","id":"rpc-2","command":"extension_ui_response","success":true,"data":{"resolved":false}}'
printf '%s\n' '{"type":"extension_ui_request","id":"hook-confirm","requestGeneration":42,"method":"confirm","title":"Continue replacement hook?"}'
IFS= read -r -t 5 reply || exit 1
printf '{"type":"fixture_reply","frame":%s}\n' "$reply"
printf '%s\n' '{"type":"response","id":"rpc-3","command":"extension_ui_response","success":true,"data":{"resolved":true}}'
printf '%s\n' '{"type":"ask_request","id":"hook-location","questions":[{"id":"location","question":"Where should the hook run?","options":[{"label":"sandbox"},{"label":"workspace"}]}]}'
IFS= read -r -t 5 reply || exit 1
printf '{"type":"fixture_reply","frame":%s}\n' "$reply"
printf '%s\n' '{"type":"response","id":"rpc-4","command":"ask_response","success":true,"data":{"resolved":true}}'
printf '%s\n' '{"type":"response","id":"rpc-1","command":"bash","success":true,"data":{"output":"hook completed","exitCode":0,"cancelled":false,"truncated":false,"fullOutputPath":null}}'
IFS= read -r -t 5 query || exit 1
printf '{"type":"response","id":"rpc-5","command":"probe","success":true,"data":%s}\n' "$query"
"#,
                None,
            );
            let control = client.control_handle();
            let mut control_ids = Vec::new();
            let mut events = Vec::new();
            let result = run_async(client.bash_with_events("hook-command", |event| {
                match event["type"].as_str() {
                    Some("extension_ui_request") => {
                        control_ids.push(
                            control
                                .extension_ui_response(
                                    event["id"].as_str().expect("UI request ID"),
                                    event["requestGeneration"].as_u64().expect("UI generation"),
                                    RpcExtensionUiResponse::Confirmed { confirmed: true },
                                )
                                .expect("dispatch explicit UI reply"),
                        );
                    }
                    Some("ask_request") => {
                        control_ids.push(
                            control
                                .ask_response(
                                    event["id"].as_str().expect("question request ID"),
                                    AskResponse {
                                        answers: vec![AskAnswer {
                                            question_id: "location".to_string(),
                                            selected: vec!["sandbox".to_string()],
                                            other: None,
                                        }],
                                        dismissed: false,
                                    },
                                )
                                .expect("dispatch explicit question reply"),
                        );
                    }
                    _ => {}
                }
                events.push(event);
            }))
            .expect("Bash hook finishes only after all host replies arrive");

            assert_eq!(result.output, "hook completed");
            assert_eq!(result.exit_code, 0);
            assert!(!result.cancelled);
            assert_eq!(control_ids, ["rpc-2", "rpc-3", "rpc-4"]);
            assert_eq!(
                events[0]["frame"],
                serde_json::json!({"type": "bash", "id": "rpc-1", "command": "hook-command"})
            );
            let replies = events
                .iter()
                .filter(|event| event["type"] == "fixture_reply")
                .map(|event| event["frame"].clone())
                .collect::<Vec<_>>();
            assert_eq!(
                replies,
                vec![
                    serde_json::json!({
                        "type": "extension_ui_response", "id": "rpc-2",
                        "requestId": "hook-confirm", "requestGeneration": 41,
                        "confirmed": true,
                    }),
                    serde_json::json!({
                        "type": "extension_ui_response", "id": "rpc-3",
                        "requestId": "hook-confirm", "requestGeneration": 42,
                        "confirmed": true,
                    }),
                    serde_json::json!({
                        "type": "ask_response", "id": "rpc-4",
                        "requestId": "hook-location",
                        "answers": [{"questionId": "location", "selected": ["sandbox"]}],
                    }),
                ]
            );
            assert!(events.iter().all(|event| event["type"] != "response"));
            let next = run_async(client.request("probe", Map::new()))
                .expect("UI acknowledgements must not corrupt the next request");
            assert_eq!(next, serde_json::json!({"type": "probe", "id": "rpc-5"}));
            client.shutdown().expect("shutdown fixture");
        }
    }

    /// Drives `future` to completion on a `current_thread` runtime.
    ///
    /// Note that this polls on the CALLING thread, which is the libtest thread,
    /// so the frames land on whatever stack libtest gave it. These session
    /// builds do not fit the 2 MiB default in a debug build, and a stack
    /// overflow ABORTS the process rather than failing one test, so the whole
    /// binary reports nothing — not a tally with one failure in it.
    ///
    /// Boxing the future is enough on its own: every one of the 66 `sdk::`
    /// tests passes on an unmodified libtest thread with it, and overflows
    /// without it. The builder-level `thread_stack_size` that rescued
    /// `sdk_unit` and `sdk_integration` (bd-79qxb) cannot help here, and
    /// neither can moving the work to a reserved thread: several of these
    /// futures hold an `asupersync::sync::MutexGuard` across an await and so
    /// are not `Send`. `RUST_MIN_STACK` in `.cargo/config.toml` also covers
    /// this, but only for a process cargo launches; boxing additionally covers
    /// running the built test binary directly, which cargo's `[env]` never
    /// reaches.
    fn run_async<F>(future: F) -> F::Output
    where
        F: std::future::Future,
    {
        let reactor = create_reactor().expect("create reactor");
        let runtime = RuntimeBuilder::current_thread()
            .with_reactor(reactor)
            .build()
            .expect("build runtime");
        runtime.block_on(Box::pin(future))
    }

    /// `run_async` with a blocking pool, as the CLI runtime has
    /// (`blocking_threads(1, 2)` in `src/main.rs`). Without a pool,
    /// asupersync's `spawn_blocking` runs the closure inline, so a test that
    /// holds the session persistence lock while polling a save would block
    /// its own thread in `flock` and never get to release the lock.
    fn run_async_with_blocking_pool<F>(future: F) -> F::Output
    where
        F: std::future::Future,
    {
        let reactor = create_reactor().expect("create reactor");
        let runtime = RuntimeBuilder::current_thread()
            .with_reactor(reactor)
            .blocking_threads(1, 2)
            .build()
            .expect("build runtime");
        runtime.block_on(Box::pin(future))
    }

    fn current_dir_lock() -> crate::TestCurrentDirLockGuard {
        crate::test_current_dir_lock()
    }

    struct RewindPrivacyProvider {
        requests: Arc<Mutex<Vec<String>>>,
    }

    #[async_trait::async_trait]
    #[allow(clippy::unnecessary_literal_bound)]
    impl crate::provider::Provider for RewindPrivacyProvider {
        fn name(&self) -> &str {
            "rewind-privacy"
        }

        fn api(&self) -> &str {
            "test-api"
        }

        fn model_id(&self) -> &str {
            "test-model"
        }

        async fn stream(
            &self,
            context: &crate::provider::Context<'_>,
            _options: &crate::provider::StreamOptions,
        ) -> crate::error::Result<
            std::pin::Pin<
                Box<
                    dyn futures::Stream<Item = crate::error::Result<crate::model::StreamEvent>>
                        + Send,
                >,
            >,
        > {
            let request = serde_json::to_string(context.messages.as_ref())?;
            self.requests
                .lock()
                .map_err(|_| Error::session("fixture request lock poisoned"))?
                .push(request);
            let message = crate::model::AssistantMessage {
                content: vec![crate::model::ContentBlock::Text(
                    crate::model::TextContent::new("privacy-aware rewind report"),
                )],
                stop_reason: crate::model::StopReason::Stop,
                ..Default::default()
            };
            Ok(Box::pin(futures::stream::iter(vec![Ok(
                crate::model::StreamEvent::Done {
                    reason: crate::model::StopReason::Stop,
                    message,
                },
            )])))
        }
    }

    #[derive(Clone, Copy)]
    enum RewindCallbackAction {
        Append,
        Header,
        Pending,
    }

    struct RewindCallbackProvider {
        delegate: RewindPrivacyProvider,
        store: Arc<AsyncMutex<Session>>,
        actions: crate::agent::SessionActionAdmissionGate,
        action: RewindCallbackAction,
        after_callback: Arc<Mutex<Option<SessionEditSnapshot>>>,
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl Provider for RewindCallbackProvider {
        fn name(&self) -> &str {
            self.delegate.name()
        }

        fn api(&self) -> &str {
            self.delegate.api()
        }

        fn model_id(&self) -> &str {
            self.delegate.model_id()
        }

        async fn stream(
            &self,
            context: &ProviderContext<'_>,
            options: &StreamOptions,
        ) -> Result<std::pin::Pin<Box<dyn futures::Stream<Item = Result<StreamEvent>> + Send>>>
        {
            self.calls.fetch_add(1, Ordering::SeqCst);
            {
                let cx = crate::agent_cx::AgentCx::for_current_or_request();
                let mut action = Box::pin(self.actions.acquire(cx.cx()));
                let std::task::Poll::Ready(Ok(_action_permit)) = futures::poll!(action.as_mut())
                else {
                    return Err(Error::session(
                        "rewind held Session-action authority across its provider callback",
                    ));
                };
                let mut session = self.store.try_lock().map_err(|_| {
                    Error::session("rewind held the Session lock across its provider callback")
                })?;
                match self.action {
                    RewindCallbackAction::Append => {
                        session.append_custom_entry("callback-mutation".to_string(), None);
                    }
                    RewindCallbackAction::Header => {
                        session.header.additional_roots = Some(vec!["/callback-root".to_string()]);
                    }
                    RewindCallbackAction::Pending => {}
                }
                *self.after_callback.lock().unwrap() =
                    Some(SessionEditSnapshot::capture(&session)?);
            }
            if matches!(self.action, RewindCallbackAction::Pending) {
                return futures::future::pending().await;
            }
            self.delegate.stream(context, options).await
        }
    }

    /// Fails its first `failures` calls with a retryable provider error, then
    /// answers normally. Counts calls so a test can prove how many were made.
    struct FlakyThenOkProvider {
        failures: usize,
        calls: Arc<std::sync::atomic::AtomicUsize>,
        /// Identity this double reports. The retry tests use a synthetic one;
        /// the restoration tests need a REAL provider id, because restoring
        /// reconstructs the primary through `providers::create_provider` and a
        /// synthetic id has no route to reconstruct.
        name: String,
        model: String,
        /// Provider-reported usage for silent context-overflow regressions.
        input_tokens: u64,
    }

    #[async_trait::async_trait]
    impl crate::provider::Provider for FlakyThenOkProvider {
        fn name(&self) -> &str {
            &self.name
        }

        #[allow(clippy::unnecessary_literal_bound)]
        fn api(&self) -> &str {
            "test-api"
        }

        fn model_id(&self) -> &str {
            &self.model
        }

        async fn stream(
            &self,
            _context: &crate::provider::Context<'_>,
            _options: &crate::provider::StreamOptions,
        ) -> crate::error::Result<
            std::pin::Pin<
                Box<
                    dyn futures::Stream<Item = crate::error::Result<crate::model::StreamEvent>>
                        + Send,
                >,
            >,
        > {
            let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut partial = crate::model::AssistantMessage {
                content: Vec::new(),
                api: self.api().to_string(),
                provider: self.name().to_string(),
                model: self.model_id().to_string(),
                usage: crate::model::Usage {
                    input: self.input_tokens,
                    ..crate::model::Usage::default()
                },
                stop_reason: crate::model::StopReason::Error,
                stop_details: None,
                error_message: Some("503 service unavailable".to_string()),
                timestamp: 0,
            };
            if call < self.failures {
                let events = vec![
                    Ok(crate::model::StreamEvent::Start {
                        partial: partial.clone(),
                    }),
                    Ok(crate::model::StreamEvent::Error {
                        reason: crate::model::StopReason::Error,
                        error: partial,
                    }),
                ];
                return Ok(Box::pin(futures::stream::iter(events)));
            }
            partial.content = vec![crate::model::ContentBlock::Text(
                crate::model::TextContent::new("ok"),
            )];
            partial.stop_reason = crate::model::StopReason::Stop;
            partial.error_message = None;
            let events = vec![
                Ok(crate::model::StreamEvent::Start {
                    partial: partial.clone(),
                }),
                Ok(crate::model::StreamEvent::Done {
                    reason: crate::model::StopReason::Stop,
                    message: partial,
                }),
            ];
            Ok(Box::pin(futures::stream::iter(events)))
        }
    }

    fn flaky_handle(failures: usize) -> (AgentSessionHandle, Arc<std::sync::atomic::AtomicUsize>) {
        flaky_handle_as(failures, "test-provider", "test-model")
    }

    /// A handle over a SAVING, on-disk session, for tests that care what
    /// reaches the file rather than what reaches memory. The other helpers here
    /// build an in-memory session with saving off, which cannot distinguish a
    /// turn that persisted from one that did not.
    fn saving_handle(dir: &Path) -> AgentSessionHandle {
        saving_handle_with_store(dir, crate::session::SessionStoreKind::Jsonl)
    }

    fn saving_handle_with_store(
        dir: &Path,
        store_kind: crate::session::SessionStoreKind,
    ) -> AgentSessionHandle {
        let provider = Arc::new(FlakyThenOkProvider {
            failures: 0,
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            name: "test-provider".to_string(),
            model: "test-model".to_string(),
            input_tokens: 0,
        });
        let agent = crate::agent::Agent::new(
            provider,
            crate::tools::ToolRegistry::new(&[], Path::new("."), None),
            crate::agent::AgentConfig::default(),
        );
        let session = AgentSession::new(
            agent,
            Arc::new(AsyncMutex::new(
                crate::session::Session::create_with_dir_and_store(
                    Some(dir.to_path_buf()),
                    store_kind,
                ),
            )),
            true,
            crate::compaction::ResolvedCompactionSettings::default(),
        );
        AgentSessionHandle::from_session_with_listeners(session, EventListeners::default())
    }

    fn saved_cost_journal(saved: &Session) -> PathBuf {
        let receipt = saved
            .entries
            .iter()
            .rev()
            .find_map(|entry| match entry {
                crate::session::SessionEntry::Custom(entry)
                    if entry.custom_type == "cost_budget" =>
                {
                    entry.data.as_ref()
                }
                _ => None,
            })
            .expect("saved cost receipt");
        assert_eq!(
            receipt["lateRegistered"], true,
            "a prebuilt handle must save the registration receipt before handoff"
        );
        let account = receipt["account"].as_str().expect("saved cost account");
        let source = &receipt["lateSources"][account];
        PathBuf::from(source["directory"].as_str().expect("journal directory"))
            .join(source["journal"].as_str().expect("journal filename"))
    }

    fn workspace_handle_with_store(
        root: &Path,
        store_kind: crate::session::SessionStoreKind,
    ) -> AgentSessionHandle {
        let cwd = root.join("primary");
        std::fs::create_dir(&cwd).expect("primary workspace");
        let workspace = crate::workspace::WorkspaceHandle::single(&cwd);
        let provider = Arc::new(FlakyThenOkProvider {
            failures: 0,
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            name: "test-provider".to_string(),
            model: "test-model".to_string(),
            input_tokens: 0,
        });
        let tools = ToolRegistry::with_mutation_recorder(
            &["read", "write"],
            &cwd,
            None,
            None,
            Some(&workspace),
        );
        let mut store = Session::create_with_dir_and_store(Some(root.join("sessions")), store_kind);
        store.header.cwd = cwd.display().to_string();
        let session = AgentSession::new(
            Agent::new(provider, tools, AgentConfig::default()),
            Arc::new(AsyncMutex::new(store)),
            true,
            ResolvedCompactionSettings::default(),
        );
        let mut handle =
            AgentSessionHandle::from_session_with_listeners(session, EventListeners::default());
        handle.workspace = Some(workspace);
        handle
    }

    #[test]
    fn workspace_root_changes_reopen_durably_and_revoke_existing_tool_handles() {
        for store_kind in [
            crate::session::SessionStoreKind::Jsonl,
            #[cfg(feature = "sqlite-sessions")]
            crate::session::SessionStoreKind::Sqlite,
        ] {
            let root = tempdir().unwrap();
            let mut handle = workspace_handle_with_store(root.path(), store_kind);
            let extra = root.path().join("additional");
            std::fs::create_dir(&extra).unwrap();
            let canonical = extra.canonicalize().unwrap();
            let probe = extra.join("probe.txt");
            std::fs::write(&probe, "before grant").unwrap();
            let tools = handle.session.agent.shared_tools().snapshot();
            let write = tools.get("write").unwrap();
            run_async(async {
                assert!(
                    write
                        .execute(
                            "before-grant",
                            serde_json::json!({"path": probe, "content": "denied"}),
                            None,
                        )
                        .await
                        .is_err()
                );
                handle.add_workspace_root(&extra).await.unwrap();
                let path = handle
                    .session_store()
                    .try_lock()
                    .unwrap()
                    .path
                    .clone()
                    .unwrap();
                let reopened = Session::open(&path.display().to_string()).await.unwrap();
                assert_eq!(reopened.additional_roots(), vec![canonical.clone()]);
                let output = write
                    .execute(
                        "after-grant",
                        serde_json::json!({"path": probe, "content": "allowed"}),
                        None,
                    )
                    .await
                    .unwrap();
                assert!(!output.is_error);

                let nested = extra.join("nested");
                std::fs::create_dir(&nested).unwrap();
                assert!(
                    handle
                        .add_workspace_root(&nested)
                        .await
                        .unwrap()
                        .starts_with("Already")
                );
                assert_eq!(
                    Session::open(&path.display().to_string())
                        .await
                        .unwrap()
                        .additional_roots(),
                    vec![canonical]
                );
                handle.remove_workspace_root(&extra).await.unwrap();
                assert!(
                    Session::open(&path.display().to_string())
                        .await
                        .unwrap()
                        .additional_roots()
                        .is_empty()
                );
                assert!(handle.workspace().unwrap().additional_roots().is_empty());
                assert!(
                    write
                        .execute(
                            "after-revocation",
                            serde_json::json!({"path": probe, "content": "must stay denied"}),
                            None,
                        )
                        .await
                        .is_err()
                );
                assert_eq!(std::fs::read_to_string(&probe).unwrap(), "allowed");
            });
        }
    }

    #[test]
    fn workspace_root_save_failures_do_not_grant_access_or_undo_revocation() {
        for store_kind in [
            crate::session::SessionStoreKind::Jsonl,
            #[cfg(feature = "sqlite-sessions")]
            crate::session::SessionStoreKind::Sqlite,
        ] {
            for remove in [false, true] {
                let root = tempdir().unwrap();
                let mut handle = workspace_handle_with_store(root.path(), store_kind);
                let extra = root.path().join("additional");
                std::fs::create_dir(&extra).unwrap();
                let probe = extra.join("probe.txt");
                std::fs::write(&probe, "must remain untouched").unwrap();
                let tools = handle.session.agent.shared_tools().snapshot();
                run_async(async {
                    handle
                        .mark_checkpoint("before root change", None)
                        .await
                        .unwrap();
                    if remove {
                        handle.add_workspace_root(&extra).await.unwrap();
                    }
                    let store = handle.session_store();
                    let original_path = store.try_lock().unwrap().path.clone().unwrap();
                    let original_bytes = std::fs::read(&original_path).unwrap();
                    let blocked_path = root
                        .path()
                        .join("directory-not-session")
                        .with_extension(original_path.extension().unwrap());
                    std::fs::create_dir(&blocked_path).unwrap();
                    store.try_lock().unwrap().path = Some(blocked_path);
                    let result = if remove {
                        handle.remove_workspace_root(&extra).await
                    } else {
                        handle.add_workspace_root(&extra).await
                    };
                    assert!(result.unwrap_err().is_session_persistence());
                    assert!(handle.workspace().unwrap().additional_roots().is_empty());
                    assert!(store.try_lock().unwrap().additional_roots().is_empty());
                    assert_eq!(std::fs::read(&original_path).unwrap(), original_bytes);
                    assert!(
                        tools
                            .get("write")
                            .unwrap()
                            .execute(
                                "failed-root-change",
                                serde_json::json!({"path": probe, "content": "denied"}),
                                None,
                            )
                            .await
                            .is_err()
                    );
                    assert_eq!(
                        std::fs::read_to_string(&probe).unwrap(),
                        "must remain untouched"
                    );
                    store.try_lock().unwrap().path = Some(original_path.clone());
                    assert!(
                        handle
                            .prompt("must remain fenced", |_| {})
                            .await
                            .unwrap_err()
                            .is_session_persistence()
                    );
                    assert!(
                        handle
                            .add_workspace_root(&extra)
                            .await
                            .unwrap_err()
                            .is_session_persistence()
                    );
                    // A later explicit flush must not revive a removed root.
                    handle.session.persist_session().await.unwrap();
                    assert!(
                        Session::open(&original_path.display().to_string())
                            .await
                            .unwrap()
                            .additional_roots()
                            .is_empty()
                    );
                    assert!(
                        handle
                            .session
                            .ensure_provider_reentry_allowed()
                            .unwrap_err()
                            .is_session_persistence()
                    );
                });
            }
        }
    }

    #[test]
    fn workspace_root_paths_use_a_resumed_workdir_attachment() {
        let _lock = current_dir_lock();
        let root = tempdir().unwrap();
        let process_cwd = root.path().join("process/workspace");
        let attached = root.path().join("attached/workspace");
        let extra = root.path().join("attached/additional");
        let decoy = root.path().join("process/additional");
        for dir in [&process_cwd, &attached, &extra, &decoy] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let _cwd = CurrentDirGuard::new(&process_cwd);
        let path = root.path().join("resumed.jsonl");
        let mut source = Session::in_memory();
        source.header.cwd = root
            .path()
            .join("original-moved-away")
            .display()
            .to_string();
        source.path = Some(path.clone());
        source.session_dir = Some(root.path().join("sessions"));
        crate::session_workdir::attach_session_workdir(&mut source, &attached).unwrap();
        run_async(async {
            source.save().await.unwrap();
            let mut handle = create_agent_session(SessionOptions {
                provider: Some("openai".to_string()),
                model: Some("gpt-4o".to_string()),
                api_key: Some("dummy-key".to_string()),
                session_path: Some(path.clone()),
                session_dir: Some(root.path().join("sessions")),
                no_session: false,
                no_context_files: true,
                enabled_tools: Some(vec!["read".to_string(), "write".to_string()]),
                workspace: Some(crate::workspace::WorkspaceHandle::single(&attached)),
                ..SessionOptions::default()
            })
            .await
            .unwrap();
            handle.add_workspace_root("../additional").await.unwrap();
            let expected = vec![extra.canonicalize().unwrap()];
            assert_eq!(handle.workspace().unwrap().additional_roots(), expected);
            assert_eq!(
                Session::open(&path.display().to_string())
                    .await
                    .unwrap()
                    .additional_roots(),
                expected
            );
            assert!(!handle.workspace().unwrap().is_within(&decoy));
            handle.remove_workspace_root("../additional").await.unwrap();
            let reopened = Session::open(&path.display().to_string()).await.unwrap();
            assert!(reopened.additional_roots().is_empty());
            assert_eq!(
                crate::session_workdir::require_session_workdir(&reopened).unwrap(),
                attached.canonicalize().unwrap()
            );
            assert_eq!(reopened.header.cwd, source.header.cwd);
        });
    }

    #[test]
    fn waiting_workspace_root_changes_cancel_without_mutation_or_quarantine() {
        for remove in [false, true] {
            let root = tempdir().unwrap();
            let mut handle =
                workspace_handle_with_store(root.path(), crate::session::SessionStoreKind::Jsonl);
            let extra = root.path().join("additional");
            std::fs::create_dir(&extra).unwrap();
            run_async(async {
                handle
                    .mark_checkpoint("before root change", None)
                    .await
                    .unwrap();
                if remove {
                    handle.add_workspace_root(&extra).await.unwrap();
                }
                let store = handle.session_store();
                let workspace = handle.workspace().unwrap();
                let before_roots = workspace.additional_roots();
                let before_session =
                    SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap();
                let admission = handle.session.provider_admission_gate();
                let actions = handle.session.session_action_admission_gate();
                let cx = crate::agent_cx::AgentCx::for_current_or_request();
                let provider_permit = admission.acquire(cx.cx()).await.unwrap();
                let mut change = Box::pin(async {
                    if remove {
                        handle.remove_workspace_root(&extra).await
                    } else {
                        handle.add_workspace_root(&extra).await
                    }
                });
                assert!(futures::poll!(change.as_mut()).is_pending());
                let mut callback_action = Box::pin(actions.acquire(cx.cx()));
                let std::task::Poll::Ready(Ok(action_permit)) =
                    futures::poll!(callback_action.as_mut())
                else {
                    panic!("a waiting root change must not hold Session-action authority");
                };
                assert_eq!(workspace.additional_roots(), before_roots);
                assert_eq!(
                    SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap(),
                    before_session
                );
                drop(change);
                drop(action_permit);
                drop(provider_permit);
                admission.ensure_allowed().unwrap();
                if remove {
                    handle.remove_workspace_root(&extra).await.unwrap();
                } else {
                    handle.add_workspace_root(&extra).await.unwrap();
                }
                admission.ensure_allowed().unwrap();
            });
        }
    }

    #[test]
    fn workspace_root_grant_stays_private_and_preserves_host_edits_during_save() {
        let root = tempdir().unwrap();
        let mut handle =
            workspace_handle_with_store(root.path(), crate::session::SessionStoreKind::Jsonl);
        let previous = root.path().join("previous");
        let proposed = root.path().join("proposed");
        std::fs::create_dir(&previous).unwrap();
        std::fs::create_dir(&proposed).unwrap();
        run_async_with_blocking_pool(async {
            handle.add_workspace_root(&previous).await.unwrap();
            let store = handle.session_store();
            let path = store.try_lock().unwrap().path.clone().unwrap();
            let admission = handle.session.provider_admission_gate();
            let mut host_workspace = handle.workspace().unwrap();
            let disk_lock = crate::session::lock_session_persistence(&path).unwrap();
            let mut change = Box::pin(handle.add_workspace_root(&proposed));
            assert!(futures::poll!(change.as_mut()).is_pending());
            assert!(
                admission
                    .ensure_allowed()
                    .unwrap_err()
                    .is_session_persistence()
            );
            assert_eq!(
                host_workspace.additional_roots(),
                vec![previous.canonicalize().unwrap()]
            );
            assert!(!host_workspace.is_within(&proposed));
            assert!(host_workspace.remove_root(&previous));
            drop(disk_lock);
            let result = asupersync::time::timeout(
                asupersync::time::wall_now(),
                Duration::from_secs(10),
                change,
            )
            .await
            .expect("root save must finish after releasing the persistence lock");
            assert!(result.unwrap_err().is_session_persistence());
            assert!(host_workspace.additional_roots().is_empty());
            assert!(store.try_lock().unwrap().additional_roots().is_empty());
            assert!(
                admission
                    .ensure_allowed()
                    .unwrap_err()
                    .is_session_persistence()
            );
            handle.session.persist_session().await.unwrap();
            assert!(
                Session::open(&path.display().to_string())
                    .await
                    .unwrap()
                    .additional_roots()
                    .is_empty()
            );
        });
    }

    #[test]
    fn workspace_root_removal_revokes_existing_tools_before_save_completes() {
        let root = tempdir().unwrap();
        let mut handle =
            workspace_handle_with_store(root.path(), crate::session::SessionStoreKind::Jsonl);
        let extra = root.path().join("additional");
        std::fs::create_dir(&extra).unwrap();
        let probe = extra.join("probe.txt");
        std::fs::write(&probe, "must remain untouched").unwrap();
        let tools = handle.session.agent.shared_tools().snapshot();
        run_async_with_blocking_pool(async {
            handle.add_workspace_root(&extra).await.unwrap();
            let store = handle.session_store();
            let path = store.try_lock().unwrap().path.clone().unwrap();
            let workspace = handle.workspace().unwrap();
            let admission = handle.session.provider_admission_gate();
            let disk_lock = crate::session::lock_session_persistence(&path).unwrap();
            let mut change = Box::pin(handle.remove_workspace_root(&extra));
            assert!(futures::poll!(change.as_mut()).is_pending());
            assert!(workspace.additional_roots().is_empty());
            assert!(
                admission
                    .ensure_allowed()
                    .unwrap_err()
                    .is_session_persistence()
            );
            assert!(
                tools
                    .get("write")
                    .unwrap()
                    .execute(
                        "revoked-before-save",
                        serde_json::json!({"path": probe, "content": "denied"}),
                        None,
                    )
                    .await
                    .is_err()
            );
            drop(disk_lock);
            asupersync::time::timeout(
                asupersync::time::wall_now(),
                Duration::from_secs(10),
                change,
            )
            .await
            .expect("root removal must finish after releasing the persistence lock")
            .unwrap();
            admission.ensure_allowed().unwrap();
            assert!(
                Session::open(&path.display().to_string())
                    .await
                    .unwrap()
                    .additional_roots()
                    .is_empty()
            );
            assert_eq!(
                std::fs::read_to_string(&probe).unwrap(),
                "must remain untouched"
            );
        });
    }

    fn flaky_handle_as(
        failures: usize,
        name: &str,
        model: &str,
    ) -> (AgentSessionHandle, Arc<std::sync::atomic::AtomicUsize>) {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let provider = Arc::new(FlakyThenOkProvider {
            failures,
            calls: Arc::clone(&calls),
            name: name.to_string(),
            model: model.to_string(),
            input_tokens: 0,
        });
        let agent = crate::agent::Agent::new(
            provider,
            crate::tools::ToolRegistry::new(&[], Path::new("."), None),
            crate::agent::AgentConfig::default(),
        );
        let session = AgentSession::new(
            agent,
            Arc::new(AsyncMutex::new(crate::session::Session::in_memory())),
            false,
            crate::compaction::ResolvedCompactionSettings::default(),
        );
        (
            AgentSessionHandle::from_session_with_listeners(session, EventListeners::default()),
            calls,
        )
    }

    /// Install a failover policy whose chain names `spec`, with no credential
    /// requirement, so the walk reaches provider construction.
    fn with_chain(handle: AgentSessionHandle, spec: &str) -> AgentSessionHandle {
        with_chain_cooldown(handle, spec, 300)
    }

    #[cfg(unix)]
    #[test]
    fn auth_reload_and_failover_keep_the_active_workspace() {
        let root = tempdir().expect("fixture root");
        let workspace = root.path().join("workspace");
        let other = root.path().join("other");
        std::fs::create_dir(&workspace).expect("runtime workspace");
        std::fs::create_dir(&other).expect("other workspace");
        std::fs::write(workspace.join("credential.txt"), "runtime-key\n")
            .expect("runtime credential");
        std::fs::write(other.join("credential.txt"), "other-key\n").expect("other credential");
        let auth_path = root.path().join("auth.json");
        let fresh_auth = || {
            let mut auth = AuthStorage::empty_at(auth_path.clone());
            auth.set(
                "test-provider",
                crate::auth::AuthCredential::ApiKey {
                    key: "$CMD:cat credential.txt".to_string(),
                },
            );
            auth
        };
        let (mut handle, _) = flaky_handle(0);
        let mut initial = AuthStorage::empty_at(auth_path.clone());
        initial
            .set_command_working_directory(&workspace)
            .expect("scope active runtime");
        handle.session_mut().set_auth_storage(initial);
        let mut incoming = fresh_auth();
        incoming
            .set_command_working_directory(&other)
            .expect("incoming context must not replace runtime workspace");
        handle = handle.with_failover(Some(FailoverOptions {
            chains: std::collections::HashMap::new(),
            available_models: Vec::new(),
            auth: incoming.clone(),
            cli_api_key: None,
            cooldown_secs: 0,
        }));
        assert_eq!(
            handle
                .failover
                .as_ref()
                .expect("installed failover")
                .auth
                .api_key("test-provider")
                .as_deref(),
            Some("runtime-key"),
            "caller-supplied fallback credentials use the active runtime cwd"
        );

        handle.adopt_auth_storage(incoming);
        assert_eq!(
            handle.session().agent.stream_options().api_key.as_deref(),
            Some("runtime-key"),
            "login adoption resolves the running model in its original workspace"
        );
        assert_eq!(
            handle
                .failover
                .as_ref()
                .expect("retained failover")
                .auth
                .api_key("test-provider")
                .as_deref(),
            Some("runtime-key"),
            "future fallback candidates keep the same scoped credentials"
        );

        handle
            .session_mut()
            .adopt_auth_storage(AuthStorage::empty_at(auth_path.clone()));
        assert!(handle.session().agent.stream_options().api_key.is_none());
        handle.session_mut().adopt_auth_storage(fresh_auth());
        assert_eq!(
            handle.session().agent.stream_options().api_key.as_deref(),
            Some("runtime-key"),
            "direct session adoption retains cwd through logout and another login"
        );
    }

    /// A loopback HTTP endpoint that answers every request with a 401, the
    /// non-retryable response a real provider gives the tests' fake key.
    fn spawn_unauthorized_stub() -> String {
        use std::io::{Read as _, Write as _};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub");
        let address = listener.local_addr().expect("stub address");
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut request = [0_u8; 8192];
                let _ = stream.read(&mut request);
                let body = r#"{"error":{"message":"Incorrect API key provided","type":"invalid_request_error","code":"invalid_api_key"}}"#;
                let _ = write!(
                    stream,
                    "HTTP/1.1 401 Unauthorized\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        format!("http://{address}/v1")
    }

    /// [`with_chain`] with an explicit cooldown. Zero means the primary is
    /// restorable the moment it is captured, which is how the restoration path
    /// is exercised without a sleep.
    fn with_chain_cooldown(
        handle: AgentSessionHandle,
        spec: &str,
        cooldown_secs: u64,
    ) -> AgentSessionHandle {
        let auth_path = tempdir().expect("tempdir").path().join("auth.json");
        let auth = crate::auth::AuthStorage::load(auth_path).expect("auth load");
        // The fallback must not reach the real provider: with `test-key` the
        // live endpoint answers 401 on a networked host but a firewalled or
        // saturated one gets a retryable connection error instead, which adds
        // a retry cycle and makes the event order host-dependent. Serve the
        // same deterministic 401 locally.
        let (provider, model_id) =
            crate::provider_metadata::split_provider_model_spec(spec).expect("chain spec");
        let mut fallback =
            crate::models::ad_hoc_model_entry(provider, model_id).expect("fallback entry");
        fallback.model.base_url = spawn_unauthorized_stub();
        handle.with_failover(Some(FailoverOptions {
            chains: std::collections::HashMap::from([(
                "default".to_string(),
                vec![spec.to_string()],
            )]),
            available_models: vec![fallback],
            auth,
            cli_api_key: Some("test-key".to_string()),
            cooldown_secs,
        }))
    }

    /// Run one turn that fails over, and report the handle sitting on the
    /// fallback with the primary captured.
    fn handle_after_one_failover(cooldown_secs: u64) -> AgentSessionHandle {
        // A real primary identity: restoring RECONSTRUCTS it through
        // `providers::create_provider`, so a synthetic id would decline there
        // and the test would pass for the wrong reason.
        let (handle, _calls) = flaky_handle_as(usize::MAX, "anthropic", "claude-3-5-haiku-latest");
        let mut handle = with_chain_cooldown(
            handle.with_retry(Some(crate::failover::RetryPolicy {
                max_retries: 1,
                max_failovers_per_turn: 1,
                model_fallback: true,
                fallback_on: crate::failover::FallbackOn::Any,
                base_delay_ms: 1,
                max_delay_ms: 1,
            })),
            "openai/gpt-4o-mini",
            cooldown_secs,
        );
        let (_abort_handle, abort_signal) = AgentSessionHandle::new_abort_handle();
        let _ = run_async(handle.prompt_with_abort("hello", abort_signal, |_| {}));
        assert_eq!(
            handle.session.agent.provider().model_id(),
            "gpt-4o-mini",
            "the setup turn must have installed the fallback"
        );
        handle
    }

    /// Record every `FailoverEnd` as `(restored_primary, model)`.
    type RestoreLog = Arc<Mutex<Vec<(bool, String)>>>;
    fn restore_recorder() -> (RestoreLog, Arc<dyn Fn(AgentEvent) + Send + Sync>) {
        let seen: RestoreLog = Arc::new(Mutex::new(Vec::new()));
        let recorder = Arc::clone(&seen);
        let shared: Arc<dyn Fn(AgentEvent) + Send + Sync> = Arc::new(move |event| {
            if let AgentEvent::FailoverEnd {
                restored_primary,
                model,
                ..
            } = event
            {
                recorder
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push((restored_primary, model));
            }
        });
        (seen, shared)
    }

    fn fast_retry_policy(max_retries: u32) -> crate::failover::RetryPolicy {
        crate::failover::RetryPolicy {
            max_retries,
            max_failovers_per_turn: 0,
            model_fallback: true,
            fallback_on: crate::failover::FallbackOn::Any,
            base_delay_ms: 1,
            max_delay_ms: 1,
        }
    }

    #[test]
    fn changing_retry_policy_controls_subsequent_turns_without_rebuilding_the_session() {
        let (mut handle, calls) = flaky_handle(2);
        let store = handle.session_store();
        let policy = fast_retry_policy(3);
        handle.set_retry_policy(None);
        let first = run_async(handle.prompt("first", |_| {})).expect("first turn");
        assert_eq!(first.stop_reason, crate::model::StopReason::Error);
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        handle.set_retry_policy(Some(policy));
        let second = run_async(handle.prompt("second", |_| {})).expect("recovered turn");
        assert_eq!(second.stop_reason, crate::model::StopReason::Stop);
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 3);
        assert!(Arc::ptr_eq(&store, &handle.session_store()));
    }

    #[test]
    fn toggling_retry_preserves_the_active_fallback_and_primary_cooldown() {
        let mut handle = handle_after_one_failover(3600);
        let policy = handle.retry_policy().expect("recovery policy");
        let fallback = Arc::clone(handle.failover.as_ref().expect("fallback configuration"));
        let before = format!("{:?}", handle.failover_state);
        let model = handle.model();
        handle.set_retry_policy(None);
        assert_eq!(handle.model(), model);
        assert_eq!(format!("{:?}", handle.failover_state), before);
        handle.set_retry_policy(Some(policy));
        assert!(Arc::ptr_eq(
            handle.failover.as_ref().expect("same fallback"),
            &fallback
        ));
        assert_eq!(format!("{:?}", handle.failover_state), before);
    }

    /// The gap bd-u2qv4 names: a transient provider failure is a hard error on
    /// the surfaces most people use, while print mode and RPC retry and finish.
    /// With a policy installed, the SDK path — which the default FTUI drives —
    /// now resumes the turn and completes it.
    #[test]
    fn a_configured_retry_policy_resumes_a_transient_failure() {
        let (handle, calls) = flaky_handle(1);
        let mut handle = handle.with_retry(Some(fast_retry_policy(3)));
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorder = Arc::clone(&seen);

        let (_abort_handle, abort_signal) = AgentSessionHandle::new_abort_handle();
        let message = run_async(
            handle.prompt_with_abort("hello", abort_signal, move |event| {
                let name = match &event {
                    AgentEvent::AutoRetryStart { .. } => Some("auto_retry_start"),
                    AgentEvent::AutoRetryEnd { .. } => Some("auto_retry_end"),
                    _ => None,
                };
                if let Some(name) = name {
                    recorder
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(name.to_string());
                }
            }),
        )
        .expect("the retried turn must complete");

        assert_eq!(
            message.stop_reason,
            crate::model::StopReason::Stop,
            "the turn must finish on the retry, not surface the 503"
        );
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "one failed attempt plus one retry"
        );
        let events = seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let start = events.iter().position(|name| name == "auto_retry_start");
        let end = events.iter().position(|name| name == "auto_retry_end");
        assert!(
            start.is_some() && end.is_some() && start < end,
            "the host must see the retry, in order: {events:?}"
        );
    }

    /// The planted negative, and the compatibility guarantee: with no policy —
    /// the default for every embedder that existed before this — the identical
    /// failure comes straight back, unretried.
    #[test]
    fn without_a_policy_a_transient_failure_is_returned_unchanged() {
        let (mut handle, calls) = flaky_handle(1);
        let (_abort_handle, abort_signal) = AgentSessionHandle::new_abort_handle();
        let message = run_async(handle.prompt_with_abort("hello", abort_signal, |_| {}))
            .expect("the turn returns its errored message rather than failing the call");

        assert_eq!(
            message.stop_reason,
            crate::model::StopReason::Error,
            "no policy means no retry"
        );
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "exactly one provider call"
        );
    }

    /// The other half of bd-u2qv4: a configured fallback CHAIN was inert on
    /// this surface. With one installed, a provider that never recovers is left
    /// behind for the next chain entry once the retry budget is spent, and the
    /// host sees the failover lifecycle it already knows how to render.
    #[test]
    fn a_configured_chain_is_walked_once_the_retry_budget_is_spent() {
        let (handle, calls) = flaky_handle(usize::MAX);
        let mut handle = with_chain(
            handle.with_retry(Some(crate::failover::RetryPolicy {
                max_retries: 1,
                max_failovers_per_turn: 1,
                model_fallback: true,
                fallback_on: crate::failover::FallbackOn::Any,
                base_delay_ms: 1,
                max_delay_ms: 1,
            })),
            "openai/gpt-4o-mini",
        );
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorder = Arc::clone(&seen);

        let (_abort_handle, abort_signal) = AgentSessionHandle::new_abort_handle();
        let _ = run_async(
            handle.prompt_with_abort("hello", abort_signal, move |event| {
                // Retry events are recorded too, because the ORDER of the two
                // lifecycles is the thing under test (bd-2vmu6): a host that
                // sees `FailoverStart` before the `AutoRetryEnd` it supersedes
                // cannot tell which lifecycle the later events belong to.
                let name = match &event {
                    AgentEvent::AutoRetryStart { attempt, .. } => {
                        Some(format!("auto_retry_start:{attempt}"))
                    }
                    AgentEvent::AutoRetryEnd { attempt, .. } => {
                        Some(format!("auto_retry_end:{attempt}"))
                    }
                    AgentEvent::FailoverStart { to_provider, .. } => {
                        Some(format!("failover_start:{to_provider}"))
                    }
                    AgentEvent::FailoverEnd { .. } => Some("failover_end".to_string()),
                    _ => None,
                };
                if let Some(name) = name {
                    recorder
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(name);
                }
            }),
        );

        let events = seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(
            events,
            vec![
                "auto_retry_start:1".to_string(),
                "auto_retry_end:1".to_string(),
                "failover_start:openai".to_string(),
                "failover_end".to_string()
            ],
            "every Start must be closed before the next opens, in this exact \
             order: {events:?}"
        );
        assert!(
            calls.load(std::sync::atomic::Ordering::SeqCst) >= 2,
            "the failing provider was called at least once before the swap"
        );
    }

    /// bd-9o9i2: `continue_turn_with_abort` drove the inner `Agent` directly,
    /// and the raw loop persists nothing — everything that writes a turn to the
    /// session lives on `AgentSession`. So a continuation ran a full turn,
    /// streamed its events, returned its assistant message, and wrote nothing.
    ///
    /// The asymmetry was inside one type and, after the retry work, inside one
    /// call: a turn that failed and was RETRIED persisted correctly, because
    /// the retry went through `AgentSession`, while the same turn succeeding
    /// first time did not.
    ///
    /// Asserted against the session REOPENED FROM DISK rather than the live
    /// handle, because the live `Session` would show the entry even if it were
    /// never flushed.
    #[test]
    fn a_continuation_persists_its_turn_to_the_reopened_session() {
        let dir = tempdir().expect("tempdir");
        let mut handle = saving_handle(dir.path());

        let message = run_async(handle.continue_turn(|_| {})).expect("continuation completes");
        assert_eq!(
            message.stop_reason,
            crate::model::StopReason::Stop,
            "the provider double completes on the first attempt"
        );

        let path = run_async(async {
            let store = handle.session_store();
            let cx = crate::agent_cx::AgentCx::for_request();
            let inner = store.lock(cx.cx()).await.expect("session lock");
            inner.path.clone()
        })
        .expect("a persisted continuation gives the session a path on disk");

        let reopened = run_async(crate::session::Session::open(&path.display().to_string()))
            .expect("reopen the session file");
        assert!(
            !reopened.to_messages_for_current_path().is_empty(),
            "a continuation must write its turn to the session file; the raw \
             Agent loop persists nothing (bd-9o9i2)"
        );
    }

    /// OMP `/fresh`: the stream is rebound to a new id each time (two calls
    /// never share one) and the reset is recorded in the session FILE, while
    /// the conversation itself is left alone.
    #[test]
    fn fresh_stream_state_rebinds_the_stream_and_records_the_reset_on_disk() {
        let dir = tempdir().expect("tempdir");
        let mut handle = saving_handle(dir.path());
        let before = handle.session.agent.stream_options().session_id.clone();

        let first = run_async(handle.fresh_stream_state()).expect("fresh");
        let second = run_async(handle.fresh_stream_state()).expect("fresh again");
        assert_ne!(first, second, "each /fresh gets its own id");
        assert_ne!(before.as_deref(), Some(second.as_str()));
        assert_eq!(
            handle.session.agent.stream_options().session_id.as_deref(),
            Some(second.as_str()),
            "the live stream options carry the newest id"
        );
        assert!(
            handle.session.agent.messages().is_empty(),
            "no transcript change"
        );

        let path = run_async(async {
            let store = handle.session_store();
            let cx = crate::agent_cx::AgentCx::for_request();
            let inner = store.lock(cx.cx()).await.expect("session lock");
            inner.path.clone()
        })
        .expect("the reset is persisted");
        let reopened = run_async(crate::session::Session::open(&path.display().to_string()))
            .expect("reopen the session file");
        let recorded: Vec<String> = reopened
            .entries
            .iter()
            .filter_map(|entry| match entry {
                crate::session::SessionEntry::Custom(custom) if custom.custom_type == "fresh" => {
                    custom
                        .data
                        .as_ref()
                        .and_then(|data| data["newSessionId"].as_str())
                        .map(str::to_string)
                }
                _ => None,
            })
            .collect();
        assert_eq!(recorded, vec![first, second]);
    }

    /// OMP `/shake`: the older span is compacted by dropping bulky content,
    /// recorded as a `shake` compaction, and the provider is never called.
    /// OMP's bash runner: a user `!` run is recorded, not prompted. The next
    /// prompt sends its output; a `!!` run is saved but never sent.
    #[test]
    fn recorded_bash_runs_reach_the_next_prompt_unless_excluded() {
        let dir = tempdir().expect("tempdir");
        let mut handle = saving_handle(dir.path());
        let requests = Arc::new(Mutex::new(Vec::new()));
        handle
            .session
            .agent
            .set_provider(Arc::new(RewindPrivacyProvider {
                requests: Arc::clone(&requests),
            }));
        let run = |command: &str, output: &str, exclude: bool| {
            let mut extra = HashMap::new();
            if exclude {
                extra.insert("excludeFromContext".to_string(), Value::Bool(true));
            }
            crate::session::SessionMessage::BashExecution {
                command: command.to_string(),
                output: output.to_string(),
                exit_code: 0,
                cancelled: Some(false),
                truncated: Some(false),
                full_output_path: None,
                timestamp: Some(1),
                extra,
            }
        };
        run_async(handle.record_bash_execution(run("echo a", "bang-shown", false))).expect("!");
        run_async(handle.record_bash_execution(run("echo b", "bang-hidden", true))).expect("!!");
        assert!(
            requests.lock().expect("requests").is_empty(),
            "recording a run starts no turn"
        );

        let (_abort, signal) = AgentSessionHandle::new_abort_handle();
        run_async(handle.prompt_with_abort("what did it print?", signal, |_| {})).expect("turn");
        let sent = requests.lock().expect("requests").clone();
        assert_eq!(sent.len(), 1, "{sent:?}");
        assert!(sent[0].contains("bang-shown"), "{}", sent[0]);
        assert!(!sent[0].contains("bang-hidden"), "{}", sent[0]);

        let path = run_async(handle.with_session(|session| session.path.clone()))
            .expect("session lock")
            .expect("persisted");
        let saved = std::fs::read_to_string(path).expect("read session file");
        assert!(saved.contains("bang-shown") && saved.contains("bang-hidden"));
    }

    /// Auto-compaction is off: it gates pi's own compaction, not the user's
    /// (turning it off used to make `/compact` and `/shake` no-ops).
    #[test]
    fn shake_compacts_without_a_provider_request() {
        let dir = tempdir().expect("tempdir");
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let provider = Arc::new(FlakyThenOkProvider {
            failures: 0,
            calls: Arc::clone(&calls),
            name: "test-provider".to_string(),
            model: "test-model".to_string(),
            input_tokens: 0,
        });
        let agent = crate::agent::Agent::new(
            provider,
            crate::tools::ToolRegistry::new(&[], Path::new("."), None),
            crate::agent::AgentConfig::default(),
        );
        let settings = crate::compaction::ResolvedCompactionSettings {
            enabled: false,
            context_window_tokens: 2_000,
            reserve_tokens: 1_000,
            keep_recent_tokens: 1,
            ..Default::default()
        };
        let session = AgentSession::new(
            agent,
            Arc::new(AsyncMutex::new(crate::session::Session::create_with_dir(
                Some(dir.path().to_path_buf()),
            ))),
            true,
            settings,
        );
        let mut handle =
            AgentSessionHandle::from_session_with_listeners(session, EventListeners::default());
        let bulky = "history ".repeat(200);
        run_async(async {
            let store = handle.session_store();
            let cx = crate::agent_cx::AgentCx::for_request();
            let mut session = store.lock(cx.cx()).await.expect("session lock");
            for i in 0..4 {
                session.append_message(crate::session::SessionMessage::User {
                    content: crate::model::UserContent::Text(format!("user-{i} {bulky}")),
                    timestamp: Some(i),
                });
                session.append_message(crate::session::SessionMessage::Assistant {
                    message: crate::model::AssistantMessage {
                        content: vec![crate::model::ContentBlock::Text(
                            crate::model::TextContent::new(format!("assistant-{i} {bulky}")),
                        )],
                        ..Default::default()
                    },
                });
            }
        });

        run_async(handle.shake(|_| {})).expect("shake");

        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "shake must not reach the provider"
        );
        let mode = run_async(handle.with_session(|session| {
            session.entries.iter().find_map(|entry| match entry {
                crate::session::SessionEntry::Compaction(compaction) => compaction
                    .details
                    .as_ref()
                    .and_then(|details| details["mode"].as_str().map(str::to_string)),
                _ => None,
            })
        }))
        .expect("session");
        assert_eq!(mode.as_deref(), Some("shake"));
    }

    /// `/checkpoint` then `/rewind`: the turn after the checkpoint collapses
    /// out of the agent's context, and the rewind is recorded in the file.
    /// Planted negatives: no checkpoint, a wrong name, and nothing to rewind.
    #[test]
    fn rewind_collapses_the_span_after_a_checkpoint() {
        let dir = tempdir().expect("tempdir");
        let mut handle = saving_handle(dir.path());
        let no_checkpoint = run_async(handle.rewind_to_checkpoint(None)).unwrap_err();
        assert!(no_checkpoint.to_string().contains("No checkpoints yet"));

        let checkpoint = run_async(handle.mark_checkpoint("start", None)).expect("mark");
        assert_eq!(
            (checkpoint.name.as_str(), checkpoint.message_count),
            ("start", 0)
        );
        let nothing = run_async(handle.rewind_to_checkpoint(None)).unwrap_err();
        assert!(
            nothing.to_string().contains("Nothing to rewind"),
            "{nothing}"
        );

        let (_abort, signal) = AgentSessionHandle::new_abort_handle();
        run_async(handle.prompt_with_abort("explore something", signal, |_| {})).expect("turn");
        let turn_len = handle.session.agent.messages().len();
        assert!(turn_len >= 2, "user + assistant");
        let wrong = run_async(handle.rewind_to_checkpoint(Some("nope"))).unwrap_err();
        assert!(wrong.to_string().contains("No checkpoint named 'nope'"));

        handle
            .session
            .agent
            .set_provider(Arc::new(RewindPrivacyProvider {
                requests: Arc::new(Mutex::new(Vec::new())),
            }));
        let outcome = run_async(handle.rewind_to_checkpoint(Some("start"))).expect("rewind");
        assert_eq!(outcome.collapsed_messages, turn_len);
        assert!(
            handle.session.agent.messages().len() <= 1,
            "at most the rewind report remains in context"
        );

        let path = run_async(async {
            let store = handle.session_store();
            let cx = crate::agent_cx::AgentCx::for_request();
            let inner = store.lock(cx.cx()).await.expect("session lock");
            inner.path.clone()
        })
        .expect("persisted");
        let reopened = run_async(crate::session::Session::open(&path.display().to_string()))
            .expect("reopen the session file");
        assert!(reopened.entries.iter().any(|entry| matches!(
            entry,
            crate::session::SessionEntry::Custom(custom) if custom.custom_type == "rewind"
        )));
    }

    #[test]
    #[allow(clippy::too_many_lines)] // One failure matrix covers the public checkpoint transitions.
    fn checkpoint_save_failures_preserve_live_state_and_fence_every_rewind() {
        for operation in ["mark", "checkpoint", "branch"] {
            let dir = tempdir().expect("tempdir");
            let mut handle = saving_handle(dir.path());
            run_async(async {
                handle
                    .prompt("keep this turn", |_| {})
                    .await
                    .expect("first turn");
                handle
                    .mark_checkpoint("kept", None)
                    .await
                    .expect("checkpoint");
                handle
                    .prompt("rewind this turn", |_| {})
                    .await
                    .expect("second turn");
            });
            let requests = Arc::new(Mutex::new(Vec::new()));
            handle
                .session
                .agent
                .set_provider(Arc::new(RewindPrivacyProvider {
                    requests: Arc::clone(&requests),
                }));
            let store = handle.session_store();
            let (original_path, target_id) = {
                let guard = store.try_lock().expect("session");
                let target_id = guard
                    .entries
                    .iter()
                    .rev()
                    .find_map(|entry| match entry {
                        crate::session::SessionEntry::Message(entry)
                            if matches!(
                                entry.message,
                                crate::session::SessionMessage::User { .. }
                            ) =>
                        {
                            entry.base.id.clone()
                        }
                        _ => None,
                    })
                    .expect("latest user entry");
                (guard.path.clone().expect("saved path"), target_id)
            };
            let original_bytes = std::fs::read(&original_path).expect("session bytes");
            let before_agent = serde_json::to_value(handle.session.agent.messages()).unwrap();
            let blocked_path = dir.path().join("directory-not-session.jsonl");
            std::fs::create_dir(&blocked_path).expect("block candidate save");
            let before_session = {
                let mut guard = store.try_lock().expect("session");
                guard.path = Some(blocked_path);
                SessionEditSnapshot::capture(&guard).expect("snapshot")
            };
            let result = run_async(async {
                match operation {
                    "mark" => handle
                        .mark_checkpoint("must-not-appear", None)
                        .await
                        .map(|_| ()),
                    "checkpoint" => handle.rewind_to_checkpoint(Some("kept")).await.map(|_| ()),
                    "branch" => handle.rewind_to_user_message(&target_id).await.map(|_| ()),
                    _ => unreachable!(),
                }
            });
            assert!(
                result.as_ref().is_err_and(Error::is_session_persistence),
                "{operation}"
            );
            assert_eq!(
                serde_json::to_value(handle.session.agent.messages()).unwrap(),
                before_agent
            );
            {
                let mut guard = store.try_lock().expect("live session");
                assert_eq!(
                    SessionEditSnapshot::capture(&guard).unwrap(),
                    before_session
                );
                guard.path = Some(original_path.clone());
            }
            let calls_before = requests.lock().unwrap().len();
            run_async(async {
                assert!(
                    handle
                        .mark_checkpoint("refused", None)
                        .await
                        .as_ref()
                        .is_err_and(Error::is_session_persistence)
                );
                assert!(
                    handle
                        .rewind_to_checkpoint(Some("kept"))
                        .await
                        .as_ref()
                        .is_err_and(Error::is_session_persistence)
                );
                assert!(
                    handle
                        .rewind_to_user_message(&target_id)
                        .await
                        .as_ref()
                        .is_err_and(Error::is_session_persistence)
                );
                assert!(
                    handle
                        .prompt("refused", |_| {})
                        .await
                        .as_ref()
                        .is_err_and(Error::is_session_persistence)
                );
            });
            assert_eq!(
                requests.lock().unwrap().len(),
                calls_before,
                "quarantine must prevent summary requests too"
            );
            assert_eq!(std::fs::read(&original_path).unwrap(), original_bytes);
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Root selection must survive both backends and all rewind forms.
    fn first_turn_rewind_and_retry_keep_root_selected_after_save_and_reopen() {
        for store_kind in [
            crate::session::SessionStoreKind::Jsonl,
            #[cfg(feature = "sqlite-sessions")]
            crate::session::SessionStoreKind::Sqlite,
        ] {
            for operation in ["branch", "retry", "native-retry"] {
                let dir = tempdir().expect("tempdir");
                let mut handle = saving_handle_with_store(dir.path(), store_kind);
                let store = handle.session_store();
                let (first_user, path) = run_async(async {
                    let cx = crate::agent_cx::AgentCx::for_request();
                    let mut session = store.lock(cx.cx()).await.expect("session");
                    let content = if operation == "native-retry" {
                        UserContent::Blocks(vec![ContentBlock::Text(TextContent::new(
                            "original first turn",
                        ))])
                    } else {
                        UserContent::Text("original first turn".to_string())
                    };
                    let first_user = session.append_message(crate::session::SessionMessage::User {
                        content,
                        timestamp: Some(0),
                    });
                    session.append_message(crate::session::SessionMessage::Assistant {
                        message: AssistantMessage {
                            content: vec![ContentBlock::Text(TextContent::new("original answer"))],
                            stop_reason: StopReason::Stop,
                            ..Default::default()
                        },
                    });
                    session.save().await.expect("original session");
                    handle
                        .session
                        .agent
                        .replace_messages(session.to_messages_for_current_path());
                    (first_user, session.path.clone().expect("saved path"))
                });
                assert_eq!(handle.session.agent.messages().len(), 2);
                run_async(async {
                    match operation {
                        "branch" => {
                            let prepared = handle
                                .rewind_to_user_message(&first_user)
                                .await
                                .expect("first-user rewind");
                            assert_eq!(prepared.text, "original first turn");
                        }
                        "retry" => {
                            assert_eq!(
                                handle.prepare_retry().await.expect("only-turn retry"),
                                "original first turn"
                            );
                        }
                        "native-retry" => {
                            let prepared =
                                handle.prepare_retry_content().await.expect("native retry");
                            assert!(matches!(prepared, UserContent::Blocks(_)));
                        }
                        _ => unreachable!(),
                    }
                });
                assert!(
                    handle.session.agent.messages().is_empty(),
                    "{operation}: live context"
                );
                {
                    let session = store.try_lock().expect("selected root");
                    assert!(session.leaf_id().is_none());
                    assert_eq!(session.header.current_leaf.as_deref(), Some(""));
                    assert!(session.to_messages_for_current_path().is_empty());
                    assert_eq!(session.entries.len(), 2, "history remains in the tree");
                }
                let reopened =
                    run_async(Session::open(&path.display().to_string())).expect("root reopen");
                assert!(reopened.leaf_id().is_none(), "{operation}: reopened root");
                assert!(reopened.to_messages_for_current_path().is_empty());
                assert_eq!(reopened.entries.len(), 2);
                run_async(handle.prompt("replacement first turn", |_| {})).expect("sibling turn");
                let live_context = checkpoint_context_value(handle.session.agent.messages());
                assert!(!live_context.to_string().contains("original first turn"));
                let reopened =
                    run_async(Session::open(&path.display().to_string())).expect("sibling reopen");
                assert_eq!(
                    checkpoint_context_value(&reopened.to_messages_for_current_path()),
                    live_context
                );
                assert!(
                    reopened.get_entry(&first_user).is_some(),
                    "abandoned branch survives"
                );
            }
        }
    }

    #[test]
    fn failed_checkpoint_summary_keeps_the_span_available_for_retry() {
        let dir = tempdir().expect("tempdir");
        let mut handle = saving_handle(dir.path());
        run_async(async {
            handle
                .mark_checkpoint("start", None)
                .await
                .expect("checkpoint");
            handle
                .prompt("valuable work must remain visible", |_| {})
                .await
                .expect("turn");
        });
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        handle
            .session
            .agent
            .set_provider(Arc::new(FlakyThenOkProvider {
                failures: usize::MAX,
                calls: Arc::clone(&calls),
                name: "test-provider".to_string(),
                model: "test-model".to_string(),
                input_tokens: 0,
            }));
        let store = handle.session_store();
        let before_session = SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap();
        let before_agent = serde_json::to_value(handle.session.agent.messages()).unwrap();
        let path = store.try_lock().unwrap().path.clone().unwrap();
        let before_file = std::fs::read(&path).unwrap();
        let error =
            run_async(handle.rewind_to_checkpoint(Some("start"))).expect_err("failed summary");
        assert!(error.to_string().contains("503"));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            serde_json::to_value(handle.session.agent.messages()).unwrap(),
            before_agent
        );
        assert_eq!(
            SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap(),
            before_session
        );
        assert_eq!(std::fs::read(&path).unwrap(), before_file);
        assert!(handle.session.ensure_provider_reentry_allowed().is_ok());

        handle
            .session
            .agent
            .set_provider(Arc::new(RewindPrivacyProvider {
                requests: Arc::new(Mutex::new(Vec::new())),
            }));
        let outcome = run_async(handle.rewind_to_checkpoint(Some("start"))).expect("retry summary");
        assert_eq!(outcome.collapsed_messages, 2);
        assert_eq!(handle.session.agent.messages().len(), 1);
    }

    /// Synthetic compaction summaries carry fresh timestamps on projection;
    /// every other message field must still agree between live and reopened
    /// context. Do not normalize content, tool calls, order or provider data.
    fn checkpoint_context_value(messages: &[Message]) -> Value {
        let mut value = serde_json::to_value(messages).expect("messages");
        for message in value.as_array_mut().expect("message array") {
            message
                .as_object_mut()
                .expect("message object")
                .remove("timestamp");
        }
        value
    }

    #[cfg(unix)]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn checkpoint_rewind_refreshes_command_credentials_after_previous_turn() {
        let dir = tempdir().expect("tempdir");
        let credential_path = dir.path().join("credential.txt");
        std::fs::write(&credential_path, "rewind-key-before").expect("initial credential");
        let provider_name = "rewind-command-credential";
        let mut auth = AuthStorage::empty_at(dir.path().join("auth.json"));
        auth.set_command_working_directory(dir.path())
            .expect("credential command workspace");
        auth.set(
            provider_name,
            crate::auth::AuthCredential::ApiKey {
                key: "$CMD:cat credential.txt".to_string(),
            },
        );
        let initial_key = auth.api_key(provider_name).expect("initial resolved key");
        let response = |text: &str| {
            format!(
                "data: {}\n\ndata: [DONE]\n\n",
                serde_json::json!({
                    "id": "sdk-rewind",
                    "object": "chat.completion.chunk",
                    "model": "rewind-model",
                    "choices": [{
                        "index": 0,
                        "delta": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }),
            )
            .into_bytes()
        };
        let (endpoint, peer) = crate::media_tools::test_peer_responses(vec![
            (200, "text/event-stream", response("experiment completed")),
            (
                200,
                "text/event-stream",
                response("preserved experiment summary"),
            ),
        ]);
        let provider = Arc::new(
            crate::providers::openai::OpenAIProvider::new("rewind-model")
                .with_provider_name(provider_name)
                .with_base_url(format!("{endpoint}chat/completions")),
        );
        let mut agent = Agent::new(
            provider,
            ToolRegistry::new(&[], dir.path(), None),
            AgentConfig::default(),
        );
        agent.stream_options_mut().api_key = Some(initial_key);
        let mut session = AgentSession::new(
            agent,
            Arc::new(AsyncMutex::new(Session::create_with_dir(Some(
                dir.path().to_path_buf(),
            )))),
            true,
            ResolvedCompactionSettings::default(),
        );
        session.set_auth_storage(auth);
        let mut handle =
            AgentSessionHandle::from_session_with_listeners(session, EventListeners::default());
        run_async(async {
            handle
                .mark_checkpoint("before-experiment", None)
                .await
                .expect("checkpoint");
            handle
                .prompt("experiment to summarize", |_| {})
                .await
                .expect("prior turn");
        });

        std::fs::write(&credential_path, "rewind-key-after").expect("rotate credential");
        assert_eq!(
            handle.session.agent.stream_options().api_key.as_deref(),
            Some("rewind-key-before"),
            "rewind must resolve the credential source instead of reusing the prior turn's key"
        );
        let outcome = run_async(handle.rewind_to_checkpoint(Some("before-experiment")))
            .expect("rewind with rotated credential");
        assert_eq!(outcome.collapsed_messages, 2);
        assert_eq!(outcome.summary, "preserved experiment summary");

        let requests = peer.join().expect("native provider HTTP peer");
        assert_eq!(requests.len(), 2);
        for (request, key) in requests
            .iter()
            .zip(["rewind-key-before", "rewind-key-after"])
        {
            let expected = format!("Authorization: Bearer {key}");
            assert!(
                request
                    .headers
                    .lines()
                    .any(|line| line.eq_ignore_ascii_case(&expected)),
                "each provider request must use the credential current at dispatch"
            );
        }
        assert!(
            requests[1]
                .body
                .to_string()
                .contains("experiment to summarize")
        );
        let live_context = checkpoint_context_value(handle.session.agent.messages());
        let store = handle.session_store();
        let path = {
            let guard = store.try_lock().expect("session");
            assert_eq!(
                checkpoint_context_value(&guard.to_messages_for_current_path()),
                live_context
            );
            guard.path.clone().expect("saved session")
        };
        let reopened =
            run_async(Session::open(&path.display().to_string())).expect("reopen rewind");
        assert_eq!(
            checkpoint_context_value(&reopened.to_messages_for_current_path()),
            live_context
        );
    }

    #[test]
    #[allow(clippy::significant_drop_tightening)]
    fn checkpoint_rewind_uses_compacted_boundary_and_reopens_identically() {
        let dir = tempdir().expect("tempdir");
        let mut handle = saving_handle(dir.path());
        run_async(async {
            for index in 0..4 {
                handle
                    .prompt(format!("retained history {index}"), |_| {})
                    .await
                    .expect("history turn");
            }
            let checkpoint = handle
                .mark_checkpoint("before-experiment", None)
                .await
                .expect("checkpoint");
            assert_eq!(checkpoint.message_count, 8);
            handle
                .prompt("experiment to summarize", |_| {})
                .await
                .expect("experiment turn");
            let store = handle.session_store();
            let cx = crate::agent_cx::AgentCx::for_request();
            let mut guard = store.lock(cx.cx()).await.expect("session");
            let retained_user = guard
                .entries
                .iter()
                .filter_map(|entry| match entry {
                    crate::session::SessionEntry::Message(entry)
                        if matches!(entry.message, crate::session::SessionMessage::User { .. }) =>
                    {
                        entry.base.id.clone()
                    }
                    _ => None,
                })
                .nth(3)
                .expect("last history turn");
            guard.append_compaction(
                "earlier history summary".to_string(),
                retained_user,
                10_000,
                None,
                None,
            );
            guard.save().await.expect("persist compaction");
            handle
                .session
                .agent
                .replace_messages(guard.to_messages_for_current_path());
        });
        assert_eq!(
            handle.session.agent.messages().len(),
            5,
            "compaction renumbers the checkpoint boundary"
        );
        let requests = Arc::new(Mutex::new(Vec::new()));
        handle
            .session
            .agent
            .set_provider(Arc::new(RewindPrivacyProvider {
                requests: Arc::clone(&requests),
            }));
        let store = handle.session_store();
        let entries_before = store.try_lock().unwrap().entries.len();
        let outcome = run_async(handle.rewind_to_checkpoint(Some("before-experiment")))
            .expect("rewind after compaction");
        assert_eq!(outcome.collapsed_messages, 2);
        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].contains("experiment to summarize"));
        assert!(
            !requests[0].contains("retained history 3"),
            "kept context must not enter the collapsed span"
        );
        let live_context = checkpoint_context_value(handle.session.agent.messages());
        let (path, entries_after) = {
            let guard = store.try_lock().unwrap();
            assert_eq!(
                checkpoint_context_value(&guard.to_messages_for_current_path()),
                live_context
            );
            (guard.path.clone().unwrap(), guard.entries.len())
        };
        assert_eq!(
            entries_after,
            entries_before + 1,
            "append the report without removing history"
        );
        let reopened =
            run_async(Session::open(&path.display().to_string())).expect("reopen rewind");
        assert_eq!(
            checkpoint_context_value(&reopened.to_messages_for_current_path()),
            live_context
        );
        assert_eq!(reopened.entries.len(), entries_after);
        assert_eq!(
            live_context.as_array().unwrap().len(),
            4,
            "summary, retained turn and rewind report"
        );
    }

    #[test]
    fn checkpoint_hidden_by_compaction_or_rewind_is_refused_before_summary() {
        for compacted in [false, true] {
            let dir = tempdir().expect("tempdir");
            let mut handle = saving_handle(dir.path());
            run_async(async {
                handle
                    .mark_checkpoint("outer", None)
                    .await
                    .expect("outer checkpoint");
                handle
                    .prompt("first span", |_| {})
                    .await
                    .expect("first turn");
                handle
                    .mark_checkpoint("inner", None)
                    .await
                    .expect("inner checkpoint");
                handle
                    .prompt("second span", |_| {})
                    .await
                    .expect("second turn");
            });
            let requests = Arc::new(Mutex::new(Vec::new()));
            handle
                .session
                .agent
                .set_provider(Arc::new(RewindPrivacyProvider {
                    requests: Arc::clone(&requests),
                }));
            let store = handle.session_store();
            run_async(async {
                if compacted {
                    let cx = crate::agent_cx::AgentCx::for_request();
                    let mut guard = store.lock(cx.cx()).await.expect("session");
                    let retained_user = guard
                        .entries
                        .iter()
                        .rev()
                        .find_map(|entry| match entry {
                            crate::session::SessionEntry::Message(entry)
                                if matches!(
                                    entry.message,
                                    crate::session::SessionMessage::User { .. }
                                ) =>
                            {
                                entry.base.id.clone()
                            }
                            _ => None,
                        })
                        .expect("last user entry");
                    guard.append_compaction(
                        "old context".to_string(),
                        retained_user,
                        10_000,
                        None,
                        None,
                    );
                    guard.save().await.expect("save compaction");
                    handle
                        .session
                        .agent
                        .replace_messages(guard.to_messages_for_current_path());
                } else {
                    handle
                        .rewind_to_checkpoint(Some("outer"))
                        .await
                        .expect("outer rewind");
                }
            });
            let before_agent = checkpoint_context_value(handle.session.agent.messages());
            let before_session = SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap();
            let calls_before = requests.lock().unwrap().len();
            let error = run_async(handle.rewind_to_checkpoint(Some("inner")))
                .expect_err("hidden checkpoint");
            assert!(
                error
                    .to_string()
                    .contains("no longer in the active context"),
                "{error}"
            );
            assert_eq!(requests.lock().unwrap().len(), calls_before);
            assert_eq!(
                checkpoint_context_value(handle.session.agent.messages()),
                before_agent
            );
            assert_eq!(
                SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap(),
                before_session
            );
            assert!(handle.session.ensure_provider_reentry_allowed().is_ok());
        }
    }

    #[test]
    fn checkpoint_rewind_does_not_overwrite_provider_callback_changes() {
        for action in [RewindCallbackAction::Append, RewindCallbackAction::Header] {
            let dir = tempdir().expect("tempdir");
            let mut handle = saving_handle(dir.path());
            run_async(async {
                handle
                    .mark_checkpoint("start", None)
                    .await
                    .expect("checkpoint");
                handle.prompt("source context", |_| {}).await.expect("turn");
            });
            let store = handle.session_store();
            let before_agent = serde_json::to_value(handle.session.agent.messages()).unwrap();
            let path = store.try_lock().unwrap().path.clone().unwrap();
            let before_file = std::fs::read(&path).unwrap();
            let after_callback = Arc::new(Mutex::new(None));
            let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let actions = handle.session.session_action_admission_gate();
            handle
                .session
                .agent
                .set_provider(Arc::new(RewindCallbackProvider {
                    delegate: RewindPrivacyProvider {
                        requests: Arc::new(Mutex::new(Vec::new())),
                    },
                    store: Arc::clone(&store),
                    actions,
                    action,
                    after_callback: Arc::clone(&after_callback),
                    calls: Arc::clone(&calls),
                }));
            let error =
                run_async(handle.rewind_to_checkpoint(Some("start"))).expect_err("stale summary");
            assert!(
                error.to_string().contains("Session changed while"),
                "{error}"
            );
            assert_eq!(calls.load(Ordering::SeqCst), 1);
            assert_eq!(
                serde_json::to_value(handle.session.agent.messages()).unwrap(),
                before_agent
            );
            let live = SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap();
            assert!(
                after_callback.lock().unwrap().as_ref() == Some(&live),
                "callback changes must survive the refused rewind"
            );
            assert_eq!(std::fs::read(&path).unwrap(), before_file);
            assert!(handle.session.ensure_provider_reentry_allowed().is_ok());
        }
    }

    #[test]
    fn dropping_checkpoint_summary_preserves_state_without_quarantining() {
        let dir = tempdir().expect("tempdir");
        let mut handle = saving_handle(dir.path());
        run_async(async {
            handle
                .mark_checkpoint("start", None)
                .await
                .expect("checkpoint");
            handle
                .prompt("context before cancelled summary", |_| {})
                .await
                .expect("turn");
        });
        let store = handle.session_store();
        let before_session = SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap();
        let before_agent = serde_json::to_value(handle.session.agent.messages()).unwrap();
        let path = store.try_lock().unwrap().path.clone().unwrap();
        let before_file = std::fs::read(&path).unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let actions = handle.session.session_action_admission_gate();
        handle
            .session
            .agent
            .set_provider(Arc::new(RewindCallbackProvider {
                delegate: RewindPrivacyProvider {
                    requests: Arc::new(Mutex::new(Vec::new())),
                },
                store: Arc::clone(&store),
                actions,
                action: RewindCallbackAction::Pending,
                after_callback: Arc::new(Mutex::new(None)),
                calls: Arc::clone(&calls),
            }));
        run_async(async {
            let mut rewind = Box::pin(handle.rewind_to_checkpoint(Some("start")));
            assert!(futures::poll!(rewind.as_mut()).is_pending());
            assert_eq!(
                calls.load(Ordering::SeqCst),
                1,
                "drop during the provider request"
            );
            drop(rewind);
        });
        assert!(handle.session.ensure_provider_reentry_allowed().is_ok());
        assert_eq!(
            serde_json::to_value(handle.session.agent.messages()).unwrap(),
            before_agent
        );
        assert_eq!(
            SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap(),
            before_session
        );
        assert_eq!(std::fs::read(&path).unwrap(), before_file);
        handle
            .session
            .agent
            .set_provider(Arc::new(RewindPrivacyProvider {
                requests: Arc::new(Mutex::new(Vec::new())),
            }));
        let result =
            run_async(handle.rewind_to_checkpoint(Some("start"))).expect("retry after drop");
        assert_eq!(result.collapsed_messages, 2);
    }

    #[allow(clippy::significant_drop_tightening)]
    fn assert_rewind_privacy(mode: &str) {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let provider = Arc::new(RewindPrivacyProvider {
            requests: Arc::clone(&requests),
        });
        let mut agent = crate::agent::Agent::new(
            provider,
            crate::tools::ToolRegistry::without_builtins(None),
            crate::agent::AgentConfig {
                secrets: Some(crate::secrets::SecretsSettings {
                    mode: Some(mode.to_string()),
                    extra_patterns: Some(vec!["ACME-[0-9]{6}".to_string()]),
                }),
                ..Default::default()
            },
        );
        let learned = "historicalValue482610";
        if mode == "obfuscate" {
            let masked =
                agent // ubs:ignore[rust.ownership.unwrap-expect] -- Seed a secret through the real live-vault API.
                    .secrets_transform_outbound_text(&format!("API_KEY={learned}"))
                    .expect("learn earlier credential");
            assert!(!masked.contains(learned)); // ubs:ignore[rust.panic.assert-macros] -- Fixture must learn the credential before its bare reuse.
        }
        let session = AgentSession::new(
            agent,
            Arc::new(AsyncMutex::new(crate::session::Session::in_memory())),
            false,
            crate::compaction::ResolvedCompactionSettings::default(),
        );
        let mut handle =
            AgentSessionHandle::from_session_with_listeners(session, EventListeners::default());
        let raw = format!("Explore customer ACME-123456 and prior reference {learned}.");
        let message = crate::model::Message::User(crate::model::UserMessage {
            content: crate::model::UserContent::Text(raw.clone()),
            timestamp: 0,
        });
        let outcome = run_async(async {
            handle // ubs:ignore[rust.ownership.unwrap-expect] -- Exercise public checkpoint/rewind operations.
                .mark_checkpoint("start", None)
                .await
                .expect("mark checkpoint");
            handle.session.agent.add_message(message.clone());
            let store = handle.session_store();
            let cx = crate::agent_cx::AgentCx::for_request();
            {
                let mut stored = store.lock(cx.cx()).await.expect("session lock"); // ubs:ignore[rust.ownership.unwrap-expect] -- Populate original durable history.
                stored.append_message(crate::session::SessionMessage::from(message));
            }
            let before_agent = serde_json::to_value(handle.session.agent.messages()).unwrap();
            let before_session = {
                let stored = store.lock(cx.cx()).await.expect("session snapshot");
                SessionEditSnapshot::capture(&stored).expect("snapshot")
            };
            let outcome = handle.rewind_to_checkpoint(Some("start")).await;
            let stored = store.lock(cx.cx()).await.expect("session lock"); // ubs:ignore[rust.ownership.unwrap-expect] -- Inspect original entries after context replacement.
            assert!(stored.entries.iter().any(
                |entry| matches!( // ubs:ignore[rust.panic.assert-macros] -- Privacy must not rewrite the session tree.
                    entry,
                    crate::session::SessionEntry::Message(entry)
                        if matches!(&entry.message,
                            crate::session::SessionMessage::User {
                                content: crate::model::UserContent::Text(text), ..
                            } if text == &raw)
                )
            ));
            if mode == "block" {
                assert_eq!(
                    serde_json::to_value(handle.session.agent.messages()).unwrap(),
                    before_agent,
                    "privacy refusal must retain the active span"
                );
                assert!(
                    SessionEditSnapshot::capture(&stored).unwrap() == before_session,
                    "privacy refusal must not append a replacement report"
                );
            }
            outcome
        });
        let requests = requests.lock().expect("recorded provider requests"); // ubs:ignore[rust.ownership.unwrap-expect] -- Observe what crossed the provider boundary.
        if mode == "block" {
            assert!(requests.is_empty()); // ubs:ignore[rust.panic.assert-macros] -- Configured blocking must prevent any provider dispatch.
            assert!(outcome.unwrap_err().to_string().contains("PI_SECRET_BLOCK")); // ubs:ignore[rust.panic.assert-macros] -- Refusal is returned without discarding the active span.
        } else {
            assert_eq!(requests.len(), 1); // ubs:ignore[rust.panic.assert-macros] -- One real summarization request.
            let request = requests.first().expect("summarization request"); // ubs:ignore[rust.ownership.unwrap-expect] -- Count was asserted above.
            assert!(request.contains("Explore customer")); // ubs:ignore[rust.panic.assert-macros] -- Useful non-secret context reaches the summarizer.
            assert!(!request.contains("ACME-123456")); // ubs:ignore[rust.panic.assert-macros] -- User-defined pattern is applied.
            assert!(!request.contains(learned)); // ubs:ignore[rust.panic.assert-macros] -- Bare reuse is protected by the live session vault.
            assert!(!request.contains("<pi-secret:000")); // ubs:ignore[rust.panic.assert-macros] -- Neither remembered nor newly allocated reversible IDs cross this fixture's provider boundary.
            assert!(
                outcome
                    .expect("rewind")
                    .summary
                    .contains("privacy-aware rewind report")
            ); // ubs:ignore[rust.panic.assert-macros] -- Successful model summary reaches the public result.
        }
    }

    #[test]
    fn rewind_screens_configured_patterns_and_live_vault_secrets() {
        assert_rewind_privacy("obfuscate");
    }

    #[test]
    fn rewind_block_mode_refuses_provider_dispatch_and_preserves_history() {
        assert_rewind_privacy("block");
    }

    /// OMP `/retry`: the re-sent turn is a sibling of the abandoned one. On
    /// disk both user entries exist; the active path holds only the retry.
    /// Planted negative: an empty session has nothing to retry.
    #[test]
    fn prepare_retry_branches_the_last_turn_and_the_file_keeps_both() {
        let dir = tempdir().expect("tempdir");
        let mut handle = saving_handle(dir.path());
        assert!(
            run_async(handle.prepare_retry()).is_err(),
            "nothing to retry yet"
        );

        let (_abort, signal) = AgentSessionHandle::new_abort_handle();
        run_async(handle.prompt_with_abort("hello", signal, |_| {})).expect("first turn");
        let text = run_async(handle.prepare_retry()).expect("retry plan");
        assert_eq!(text, "hello");
        assert!(
            handle.session.agent.messages().is_empty(),
            "the agent's context no longer holds the abandoned turn"
        );
        let (_abort, signal) = AgentSessionHandle::new_abort_handle();
        run_async(handle.prompt_with_abort(text, signal, |_| {})).expect("retried turn");

        let path = run_async(async {
            let store = handle.session_store();
            let cx = crate::agent_cx::AgentCx::for_request();
            let inner = store.lock(cx.cx()).await.expect("session lock");
            inner.path.clone()
        })
        .expect("persisted");
        let reopened = run_async(crate::session::Session::open(&path.display().to_string()))
            .expect("reopen the session file");
        let users_in_file = reopened
            .entries
            .iter()
            .filter(|entry| {
                matches!(
                    entry,
                    crate::session::SessionEntry::Message(message)
                        if matches!(message.message, crate::session::SessionMessage::User { .. })
                )
            })
            .count();
        assert_eq!(users_in_file, 2, "the abandoned turn stays in the tree");
        let users_on_path = reopened
            .to_messages_for_current_path()
            .iter()
            .filter(|message| matches!(message, crate::model::Message::User(_)))
            .count();
        assert_eq!(users_on_path, 1, "the active path holds only the retry");
    }

    #[test]
    fn prepare_retry_save_failure_preserves_live_context_and_fences_reentry() {
        for native in [false, true] {
            let dir = tempdir().expect("tempdir");
            let mut handle = saving_handle(dir.path());
            let content = vec![ContentBlock::Media(MediaContent {
                data: "YQ==".to_string(),
                mime_type: "audio/wav".to_string(),
                name: Some("voice.wav".to_string()),
            })];
            run_async(async {
                if native {
                    handle.prompt_with_content(content.clone(), |_| {}).await
                } else {
                    handle.prompt("original turn", |_| {}).await
                }
            })
            .expect("original turn");
            let before_agent = serde_json::to_value(handle.session.agent.messages()).unwrap();
            let store = handle.session_store();
            let (original_path, original_leaf, original_entries) = {
                let guard = store.try_lock().expect("original session");
                (
                    guard.path.clone().expect("saved path"),
                    guard.leaf_id().map(str::to_string),
                    serde_json::to_value(&guard.entries).unwrap(),
                )
            };
            let original_file = std::fs::read(&original_path).expect("saved session bytes");
            let blocked = dir.path().join("directory-not-session.jsonl");
            std::fs::create_dir(&blocked).expect("block persistence");
            store.try_lock().unwrap().path = Some(blocked);

            let result = run_async(async {
                if native {
                    handle.prepare_retry_content().await
                } else {
                    handle.prepare_retry().await.map(UserContent::Text)
                }
            });
            assert!(result.as_ref().is_err_and(Error::is_session_persistence));
            assert_eq!(
                serde_json::to_value(handle.session.agent.messages()).unwrap(),
                before_agent,
                "failed retry persistence must not rewind the live agent"
            );
            {
                let mut guard = store.try_lock().expect("unchanged live session");
                assert_eq!(guard.leaf_id(), original_leaf.as_deref());
                assert_eq!(
                    serde_json::to_value(&guard.entries).unwrap(),
                    original_entries
                );
                guard.path = Some(original_path.clone());
            }
            let blocked_prompt = run_async(handle.prompt_with_content(content, |_| {
                panic!("quarantined retry must not begin another provider turn");
            }));
            assert!(
                blocked_prompt
                    .as_ref()
                    .is_err_and(Error::is_session_persistence),
                "repairing the path alone must not clear uncertain transition state"
            );
            assert_eq!(
                std::fs::read(&original_path).unwrap(),
                original_file,
                "failed preparation and refused reentry must leave the durable branch intact"
            );
        }
    }

    #[test]
    fn prepare_retry_content_refuses_invalid_latest_input_without_rewinding() {
        let (mut handle, calls) = flaky_handle(0);
        let store = handle.session_store();
        let leaf = {
            let mut guard = store.try_lock().expect("session");
            guard.append_message(crate::session::SessionMessage::User {
                content: UserContent::Text("older valid input".to_string()),
                timestamp: Some(0),
            });
            let leaf = guard.append_message(crate::session::SessionMessage::User {
                content: UserContent::Blocks(Vec::new()),
                timestamp: Some(0),
            });
            handle
                .session
                .agent
                .replace_messages(guard.to_messages_for_current_path());
            leaf
        };
        let before = serde_json::to_value(handle.session.agent.messages()).unwrap();
        let error = run_async(handle.prepare_retry_content()).expect_err("invalid native input");
        assert!(error.to_string().contains("PI_INPUT_CONTENT"));
        assert_eq!(store.try_lock().unwrap().leaf_id(), Some(leaf.as_str()));
        assert_eq!(
            serde_json::to_value(handle.session.agent.messages()).unwrap(),
            before
        );
        assert!(
            handle
                .session
                .provider_admission_gate()
                .ensure_allowed()
                .is_ok()
        );
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[test]
    fn prepare_retry_waits_for_provider_before_session_locks_and_cancels_cleanly() {
        let (mut handle, calls) = flaky_handle(0);
        let store = handle.session_store();
        let original =
            store
                .try_lock()
                .unwrap()
                .append_message(crate::session::SessionMessage::User {
                    content: UserContent::Text("original input".to_string()),
                    timestamp: Some(0),
                });
        let provider_gate = handle.session.provider_admission_gate();
        let action_gate = handle.session.session_action_admission_gate();
        run_async(async {
            let cx = crate::agent_cx::AgentCx::for_current_or_request();
            let provider_call = provider_gate.acquire(cx.cx()).await.unwrap();
            let mut retry = Box::pin(handle.prepare_retry_content());
            assert!(futures::poll!(retry.as_mut()).is_pending());

            let mut callback_action = Box::pin(action_gate.acquire(cx.cx()));
            let std::task::Poll::Ready(Ok(action_permit)) =
                futures::poll!(callback_action.as_mut())
            else {
                panic!("provider callbacks must retain access to Session actions");
            };
            let callback_entry = store
                .try_lock()
                .expect("waiting retry must not hold the Session store")
                .append_message(crate::session::SessionMessage::User {
                    content: UserContent::Text("input from provider callback".to_string()),
                    timestamp: Some(0),
                });
            drop(action_permit);
            drop(retry);
            provider_gate.ensure_allowed().unwrap();
            assert_eq!(
                store.try_lock().unwrap().leaf_id(),
                Some(callback_entry.as_str())
            );
            drop(provider_call);

            let action_permit = action_gate.acquire(cx.cx()).await.unwrap();
            let mut retry = Box::pin(handle.prepare_retry_content());
            assert!(futures::poll!(retry.as_mut()).is_pending());
            assert!(store.try_lock().is_ok());
            provider_gate.ensure_allowed().unwrap();
            drop(retry);
            drop(action_permit);

            let prepared = asupersync::time::timeout(
                asupersync::time::wall_now(),
                std::time::Duration::from_secs(5),
                handle.prepare_retry_content(),
            )
            .await
            .expect("cancelled preparation must release every admission permit")
            .expect("retry after the callback finishes");
            assert!(matches!(
                prepared,
                UserContent::Text(text) if text == "input from provider callback"
            ));
            assert_eq!(store.try_lock().unwrap().leaf_id(), Some(original.as_str()));
            provider_gate.ensure_allowed().unwrap();
        });
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    /// bd-9o9i2 criterion 3, and the half that matters for safety rather than
    /// bookkeeping: the raw `Agent` loop does not consult the provider
    /// admission gate, so a continuation could issue against a provider that
    /// had been quarantined — re-billing work against a session record nobody
    /// can describe, which is the exact failure the gate exists to prevent.
    ///
    /// Asserted on the CALL COUNT, not just the error: a continuation that
    /// returned an error after reaching the provider would still have done the
    /// damage.
    #[test]
    fn a_continuation_cannot_issue_against_a_quarantined_provider() {
        let (handle, calls) = flaky_handle(0);
        let mut handle = handle;
        handle
            .session
            .provider_admission_gate()
            .block("quarantined for this test".to_string());

        let result = run_async(handle.continue_turn(|_| {}));

        assert!(
            result.is_err(),
            "a quarantined provider must refuse the continuation"
        );
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "the provider must never be reached at all"
        );
    }

    /// The half of the policy nothing on this stack had: going BACK. Print mode
    /// and RPC both reinstall the captured primary once its cooldown expires;
    /// without it a session that took a single 429 stays pinned to the fallback
    /// for as long as it runs, which on an interactive surface is hours
    /// (bd-gm481). With a zero cooldown the next prompt restores.
    #[test]
    fn the_captured_primary_is_restored_once_its_cooldown_expires() {
        let mut handle = handle_after_one_failover(0);
        let captured = handle
            .failover_state
            .primary()
            .cloned()
            .expect("a swap records the primary it left");
        assert_eq!(captured.model_id, "claude-3-5-haiku-latest");

        let (seen, shared) = restore_recorder();
        run_async(handle.maybe_restore_primary(&shared, None)).expect("restore primary");

        assert_eq!(
            handle.session.agent.provider().model_id(),
            "claude-3-5-haiku-latest",
            "the cooldown expired, so the primary must be live again"
        );
        assert!(
            handle.failover_state.primary().is_none(),
            "a restored primary clears the chain state, so a later failure walks the chain from \
             the top instead of resuming past entries it never used"
        );
        let events = seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(
            events,
            vec![(true, "claude-3-5-haiku-latest".to_string())],
            "the host must be told the primary is back, or the model indicator lies: {events:?}"
        );
    }

    /// The planted negative for the restoration half: while the cooldown is
    /// still live the fallback stays installed. Restoring early would send the
    /// next prompt straight back into the error that caused the failover, which
    /// is worse than running on a model that works.
    #[test]
    fn a_live_cooldown_keeps_the_fallback_installed() {
        let mut handle = handle_after_one_failover(300);

        let (seen, shared) = restore_recorder();
        run_async(handle.maybe_restore_primary(&shared, None)).expect("cooldown check");

        assert_eq!(
            handle.session.agent.provider().model_id(),
            "gpt-4o-mini",
            "the cooldown is live, so the fallback must stay installed"
        );
        assert!(
            handle.failover_state.primary().is_some(),
            "the primary must stay captured for a later restoration"
        );
        assert!(
            seen.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty(),
            "nothing was restored, so no restoration must be reported"
        );
    }

    /// The planted negative for the chain half: with no FailoverOptions the
    /// same failure never consults a chain, which is what every embedder had
    /// before and what both interactive stacks did.
    #[test]
    fn without_failover_options_no_chain_is_consulted() {
        let (handle, _calls) = flaky_handle(usize::MAX);
        let mut handle = handle.with_retry(Some(fast_retry_policy(1)));
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorder = Arc::clone(&seen);

        let (_abort_handle, abort_signal) = AgentSessionHandle::new_abort_handle();
        let _ = run_async(
            handle.prompt_with_abort("hello", abort_signal, move |event| {
                if matches!(event, AgentEvent::FailoverStart { .. }) {
                    recorder
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push("failover_start".to_string());
                }
            }),
        );

        assert!(
            seen.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty(),
            "no chain configured means no failover"
        );
    }

    /// A retry budget bounds the attempts rather than looping on a provider
    /// that never recovers.
    #[test]
    fn the_retry_budget_bounds_a_provider_that_never_recovers() {
        let (handle, calls) = flaky_handle(usize::MAX);
        let mut handle = handle.with_retry(Some(fast_retry_policy(2)));
        let (_abort_handle, abort_signal) = AgentSessionHandle::new_abort_handle();
        let message = run_async(handle.prompt_with_abort("hello", abort_signal, |_| {}))
            .expect("the exhausted turn still returns its message");

        assert_eq!(message.stop_reason, crate::model::StopReason::Error);
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            3,
            "the first attempt plus max_retries, and no more"
        );
    }

    struct CurrentDirGuard {
        previous: PathBuf,
        _lock: crate::TestCurrentDirLockGuard,
    }

    impl CurrentDirGuard {
        fn new(path: &Path) -> Self {
            let lock = current_dir_lock();
            let previous =
                env::current_dir().unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")));
            env::set_current_dir(path).expect("set current dir");
            Self {
                previous,
                _lock: lock,
            }
        }
    }

    impl Drop for CurrentDirGuard {
        fn drop(&mut self) {
            if env::set_current_dir(&self.previous).is_err() {
                let _ = env::set_current_dir(env!("CARGO_MANIFEST_DIR"));
            }
        }
    }

    fn hermetic_session_options(working_directory: &Path) -> SessionOptions {
        SessionOptions {
            provider: Some("openai".to_string()),
            model: Some("gpt-4o".to_string()),
            api_key: Some("dummy-key".to_string()),
            working_directory: Some(working_directory.to_path_buf()),
            no_session: true,
            ..SessionOptions::default()
        }
    }

    #[test]
    fn sdk_config_loader_uses_session_root_and_workspace_trust() {
        let tmp = tempdir().expect("tempdir");
        let cwd = tmp.path().join("workspace");
        let global_dir = tmp.path().join("global");
        std::fs::create_dir_all(cwd.join(".pi")).expect("create project config dir");
        std::fs::create_dir_all(&global_dir).expect("create global config dir");
        std::fs::write(
            global_dir.join("settings.json"),
            serde_json::json!({
                "defaultThinkingLevel": "low",
                "tools": {
                    "enableEval": false,
                    "enableGithub": false,
                    "enableSecurityScan": false,
                    "enableSubagent": false
                }
            })
            .to_string(),
        )
        .expect("write global settings");
        std::fs::write(
            cwd.join(".pi/settings.json"),
            serde_json::json!({
                "defaultThinkingLevel": "high",
                "tools": {
                    "enableEval": true,
                    "enableGithub": true,
                    "enableSecurityScan": true,
                    "enableSubagent": true
                }
            })
            .to_string(),
        )
        .expect("write project settings");

        let untrusted =
            load_session_config(&cwd, &global_dir, None, false).expect("load untrusted config");
        assert_eq!(untrusted.default_thinking_level.as_deref(), Some("low"));

        let trusted =
            load_session_config(&cwd, &global_dir, None, true).expect("load trusted config");
        assert_eq!(trusted.default_thinking_level.as_deref(), Some("high"));
        let cli = Cli::try_parse_from(["pi"]).expect("default CLI");
        let untrusted_registry =
            default_tool_registry(&cli.enabled_tools(&untrusted), &cwd, &untrusted);
        let trusted_registry = default_tool_registry(&cli.enabled_tools(&trusted), &cwd, &trusted);
        for name in ["eval", "github", "security_scan", "subagent"] {
            assert!(untrusted_registry.get(name).is_none(), "untrusted {name}");
            assert!(trusted_registry.get(name).is_some(), "trusted {name}");
        }
    }

    #[test]
    fn sdk_sessions_resolve_optional_tools_before_building_the_registry() {
        const OPTIONAL: [&str; 4] = ["eval", "github", "security_scan", "subagent"];
        let all_optional = OPTIONAL.iter().map(|name| (*name).to_string()).collect();
        let explicit_defaults = crate::xdev::default_enabled_tools()
            .into_iter()
            .map(str::to_string)
            .collect();
        for (configured, selected, expected, no_builtins) in [
            (true, None, true, false),
            (true, Some(vec!["read".to_string()]), false, false),
            (true, Some(explicit_defaults), false, false),
            (true, Some(Vec::new()), false, true),
            (true, Some(vec![String::new()]), false, true),
            (true, Some(vec![" , ".to_string()]), false, true),
            (false, Some(all_optional), true, false),
        ] {
            let tmp = tempdir().expect("tempdir");
            std::fs::create_dir_all(tmp.path().join(".pi")).expect("project settings directory");
            std::fs::write(
                tmp.path().join(".pi/settings.json"),
                serde_json::json!({
                    "tools": {
                        "enableEval": configured,
                        "enableGithub": configured,
                        "enableSecurityScan": configured,
                        "enableSubagent": configured
                    }
                })
                .to_string(),
            )
            .expect("write optional tool settings");
            let options = SessionOptions {
                workspace_trusted: true,
                enabled_tools: selected,
                no_context_files: true,
                ..hermetic_session_options(tmp.path())
            };
            let handle = run_async(create_agent_session(options)).expect("create SDK session");
            for name in OPTIONAL {
                assert_eq!(
                    handle.has_tool(name),
                    expected,
                    "{name}, config={configured}"
                );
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
            let shutdown = run_async(handle.shutdown_owned_resources());
            assert!(shutdown.completed_cleanly());
        }
    }

    #[test]
    fn sdk_default_tools_reloads_as_a_builtin_ceiling() {
        let mut settings = serde_json::json!({
            "defaultTools": ["read"],
            "tools": {
                "enableEval": true,
                "enableGithub": true,
                "enableSecurityScan": true,
                "enableSubagent": true,
                "loadMode": { "write": "off" }
            },
            "browser": { "enableBrowser": true },
            "computer": { "enableComputer": true },
            "media": { "enableMedia": true, "enableReadMedia": true },
            "memory": { "backend": "local" }
        });
        let (_tmp, options) = guarded_settings_fixture(true, &settings.to_string(), "{}");
        let settings_path = options
            .workspace_trust_guard
            .as_ref()
            .expect("fixture admission")
            .global_dir()
            .join("settings.json");
        let cases: &[(&[&str], &[&str])] = &[
            (&[" read ", "ast_grep", "read"], &["ast_grep", "read"]),
            (&[], &[]),
            (&["read", "write"], &["read"]),
            (&["eval", "todo"], &["eval", "todo"]),
            (&[" ", ""], &[]),
        ];
        for &(configured, expected) in cases {
            settings["defaultTools"] = serde_json::json!(configured);
            std::fs::write(&settings_path, settings.to_string()).expect("update global tools");
            let handle = run_async(create_agent_session(options.clone()))
                .expect("rebuild session with current defaultTools");
            let registry = handle.session().agent.shared_tools().snapshot();
            let mut actual = registry
                .tools()
                .iter()
                .map(|tool| tool.name())
                .filter(|name| *name != "xdev")
                .collect::<Vec<_>>();
            actual.sort_unstable();
            assert_eq!(actual, expected, "configured={configured:?}");
            assert!(
                registry
                    .discoverable_index()
                    .iter()
                    .all(|(name, _)| expected.contains(&name.as_str())),
                "excluded tools must not be callable through xdev"
            );
            if expected.is_empty() {
                assert!(registry.builtins_disabled());
                assert!(registry.tools().is_empty());
            }
            assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
        }
    }

    #[test]
    fn sdk_explicit_tool_selection_overrides_default_tools() {
        for selected in [vec!["read".to_string()], Vec::new()] {
            let (_tmp, mut options) = guarded_settings_fixture(
                true,
                r#"{
                    "defaultTools":["eval"],
                    "tools":{"enableGithub":true},
                    "media":{"enableMedia":true}
                }"#,
                "{}",
            );
            options.enabled_tools = Some(selected.clone());
            let handle = run_async(create_agent_session(options))
                .expect("explicit SDK selection overrides settings");
            assert!(!handle.has_tool("eval"));
            assert!(!handle.has_tool("github"));
            assert_eq!(handle.has_tool("read"), !selected.is_empty());
            // An explicit SDK list keeps its existing automatic-tool policy;
            // defaultTools must not silently turn it into a strict factory.
            assert_session_media_tools(
                &handle,
                if selected.is_empty() {
                    &[]
                } else {
                    &["inspect_image", "generate_image", "tts"]
                },
            );
            if selected.is_empty() {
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
            assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
        }
    }

    #[test]
    fn sdk_project_default_tools_follow_workspace_admission() {
        for trusted in [false, true] {
            let (_tmp, options) = guarded_settings_fixture(
                trusted,
                r#"{"defaultTools":["read"],"browser":{"enableBrowser":true}}"#,
                r#"{"default_tools":["bash","eval"]}"#,
            );
            let handle = run_async(create_agent_session(options))
                .expect("resolve admitted project tool selection");
            assert_eq!(handle.has_tool("read"), !trusted);
            assert_eq!(handle.has_tool("bash"), trusted);
            assert_eq!(handle.has_tool("eval"), trusted);
            assert!(!handle.has_tool("browser"));
            assert!(!handle.has_tool("manage_skill"));
            assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
        }
    }

    fn assert_session_media_tools(handle: &AgentSessionHandle, expected: &[&str]) {
        let registry = handle.session().agent.shared_tools().snapshot();
        let discoverable = registry.discoverable_index();
        for name in ["inspect_image", "generate_image", "tts", "read_media"] {
            let enabled = expected.contains(&name);
            assert_eq!(
                handle.has_tool(name),
                enabled,
                "{name}, expected={expected:?}"
            );
            if !enabled {
                assert!(
                    !discoverable.iter().any(|(candidate, _)| candidate == name),
                    "disabled {name} must not enter discovery"
                );
            }
        }
    }

    fn isolated_media_auth_test(name: &str, openai_pool: Option<&str>) -> bool {
        const CHILD: &str = "PI_SDK_MEDIA_AUTH_TEST_CHILD";
        if env::var(CHILD).as_deref() == Ok(name) {
            return false;
        }
        // Native adapters must not borrow credentials or mock settings from
        // the test runner. Isolate those variables without mutating the
        // environment of other libtest threads. Own and bound the child too:
        // an HTTP/runtime regression must not stall the whole test binary.
        let _guard = crate::jobs::process_test_guard();
        let directory = tempdir().expect("media auth subprocess logs");
        let log_path = directory.path().join("output.log");
        let log = std::fs::File::create(&log_path).expect("media auth subprocess log");
        let owner = crate::agent_cx::AgentCx::for_request();
        let mut command = owner
            .process()
            .command(env::current_exe().expect("test executable"));
        command
            .current_dir(directory.path())
            .args(["--exact", name, "--nocapture", "--test-threads=1"])
            .env(CHILD, name)
            .env("NO_PROXY", "127.0.0.1,localhost,::1")
            .env("no_proxy", "127.0.0.1,localhost,::1")
            .stdin(Stdio::null())
            .stdout(Stdio::from(log.try_clone().expect("clone log handle")))
            .stderr(Stdio::from(log));
        for variable in [
            "OPENAI_API_KEY",
            "OPENAI_API_KEYS",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_API_KEYS",
            "GOOGLE_API_KEY",
            "GOOGLE_API_KEYS",
            "GEMINI_API_KEY",
            "GEMINI_API_KEYS",
            "XAI_API_KEY",
            "XAI_API_KEYS",
            "PI_MEDIA_MOCK",
            "PI_TEST_MODE",
            "PI_CONFIG_PATH",
            "PI_VISION_PROVIDER",
            "PI_VISION_MODEL",
            "PI_IMAGE_GEN_PROVIDER",
            "PI_IMAGE_GEN_MODEL",
            "PI_TTS_PROVIDER",
            "PI_TTS_VOICE",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        ] {
            command.env_remove(variable);
        }
        if let Some(keys) = openai_pool {
            command.env("OPENAI_API_KEYS", keys);
        }
        let mut child = command.spawn().expect("isolated SDK media auth fixture");
        drop(command);
        let deadline = std::time::Instant::now() + Duration::from_secs(90);
        let status = loop {
            if let Some(status) = child.try_wait().expect("observe media auth fixture") {
                break Some(status);
            }
            if std::time::Instant::now() >= deadline {
                child
                    .kill()
                    .expect("terminate timed-out media auth fixture");
                break None;
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        let output = std::fs::read_to_string(&log_path).expect("read media auth fixture log");
        assert!(
            status.is_some_and(|status| status.success()),
            "SDK media auth fixture failed or timed out: {status:?}\n{output}"
        );
        assert!(output.contains("1 passed"), "fixture did not run: {output}");
        true
    }

    struct NativeMediaAuthFactory {
        name: &'static str,
        endpoint: String,
    }

    impl ToolFactory for NativeMediaAuthFactory {
        fn create_tool_registry(
            &self,
            enabled: &[&str],
            cwd: &Path,
            config: &Config,
        ) -> ToolRegistry {
            let mut registry = default_tool_registry(enabled, cwd, config);
            assert!(registry.get(self.name).is_some(), "media tool is enabled");
            // Override only the transport destination and mock switch. The
            // normal SDK startup must supply auth.json through the registry;
            // passing a key here would conceal the missing integration.
            let tool: Box<dyn Tool> = match self.name {
                "inspect_image" => Box::new(
                    crate::media_tools::InspectImageTool::new(cwd)
                        .with_base_url(&self.endpoint)
                        .with_mock(false),
                ),
                "generate_image" => Box::new(
                    crate::media_tools::GenerateImageTool::new(cwd)
                        .with_base_url(&self.endpoint)
                        .with_mock(false),
                ),
                "tts" => Box::new(
                    crate::media_tools::TtsTool::new(cwd)
                        .with_base_url(&self.endpoint)
                        .with_mock(false),
                ),
                _ => panic!("unknown media fixture tool"),
            };
            registry.extend([tool]);
            registry
        }
    }

    const MEDIA_CHAT_KEY: &str = "sdk-chat-key-not-a-media-credential";

    fn media_auth_fixture(name: &str) -> (tempfile::TempDir, SessionOptions, PathBuf) {
        let (directory, mut options) =
            guarded_settings_fixture(true, r#"{"media":{"enableMedia":true}}"#, "{}");
        options.enabled_tools = Some(vec![name.to_string()]);
        options.api_key = Some(MEDIA_CHAT_KEY.to_string());
        let auth_path = options
            .workspace_trust_guard
            .as_ref()
            .expect("fixture admission")
            .global_dir()
            .join("auth.json");
        (directory, options, auth_path)
    }

    fn media_audio_fixture() -> Vec<u8> {
        // PCM WAV with two real samples, rather than a header-only mock.
        vec![
            0x52, 0x49, 0x46, 0x46, 0x28, 0x00, 0x00, 0x00, 0x57, 0x41, 0x56, 0x45, 0x66, 0x6d,
            0x74, 0x20, 0x10, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x44, 0xac, 0x00, 0x00,
            0x88, 0x58, 0x01, 0x00, 0x02, 0x00, 0x10, 0x00, 0x64, 0x61, 0x74, 0x61, 0x04, 0x00,
            0x00, 0x00, 0x34, 0x12, 0xcd, 0xab,
        ]
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sdk_native_media_uses_provider_scoped_saved_api_keys() {
        use base64::Engine as _;

        if isolated_media_auth_test(
            "sdk::tests::sdk_native_media_uses_provider_scoped_saved_api_keys",
            None,
        ) {
            return;
        }
        let encoded_png = concat!(
            "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP8z8DAwMDA",
            "xMDAwMDAAAANHQEDasKb6QAAAABJRU5ErkJggg=="
        );
        let png = base64::engine::general_purpose::STANDARD
            .decode(encoded_png)
            .expect("PNG fixture");
        let audio = media_audio_fixture();
        for (name, provider, expected_header) in [
            (
                "inspect_image",
                "anthropic",
                "x-api-key: sdk-media-anthropic",
            ),
            (
                "generate_image",
                "gemini",
                "x-goog-api-key: sdk-media-google",
            ),
            ("tts", "xai", "authorization: Bearer sdk-media-xai"),
        ] {
            let (_directory, mut options, auth_path) = media_auth_fixture(name);
            let cwd = options
                .working_directory
                .clone()
                .expect("fixture workspace");
            let mut auth = AuthStorage::empty_at(auth_path);
            for (provider, key) in [
                ("openai", "sdk-media-openai"),
                ("anthropic", "sdk-media-anthropic"),
                ("google", "sdk-media-google"),
                ("xai", "sdk-media-xai"),
            ] {
                auth.set(
                    provider,
                    crate::auth::AuthCredential::ApiKey {
                        key: key.to_string(),
                    },
                );
            }
            auth.save().expect("persist media API keys");
            std::fs::write(cwd.join("input.png"), &png).expect("vision input");
            let (content_type, response, arguments) = match name {
                "inspect_image" => (
                    "application/json",
                    serde_json::to_vec(&serde_json::json!({
                        "stop_reason":"end_turn",
                        "content":[{"type":"text","text":"The fixture image is red."}]
                    }))
                    .unwrap(),
                    serde_json::json!({"path":"input.png","provider":provider,"timeout_ms":5000}),
                ),
                "generate_image" => (
                    "application/json",
                    serde_json::to_vec(&serde_json::json!({
                        "candidates":[{"finishReason":"STOP","content":{"parts":[
                            {"inlineData":{"mimeType":"image/png","data":encoded_png}}
                        ]}}]
                    }))
                    .unwrap(),
                    serde_json::json!({
                        "prompt":"Draw a red square","provider":provider,
                        "output_path":"generated.png","timeout_ms":5000
                    }),
                ),
                "tts" => (
                    "audio/wav",
                    audio.clone(),
                    serde_json::json!({
                        "text":"Speak this fixture","provider":provider,
                        "output_path":"spoken.wav","timeout_ms":5000
                    }),
                ),
                _ => unreachable!(),
            };
            let (endpoint, peer) = crate::media_tools::test_peer(200, content_type, response);
            options.tool_factory = Some(Arc::new(NativeMediaAuthFactory { name, endpoint }));
            let handle = run_async(create_agent_session(options)).expect("start native media SDK");
            assert_eq!(
                handle.session().agent.stream_options().api_key.as_deref(),
                Some(MEDIA_CHAT_KEY)
            );
            let registry = handle.session().agent.shared_tools().snapshot();
            let output = run_async(registry.get(name).expect("started media tool").execute(
                "saved-media-auth",
                arguments,
                None,
            ))
            .expect("saved media API key authorizes the native request");
            assert!(!output.is_error);
            assert_eq!(output.details.as_ref().unwrap()["mock"], false);
            assert_eq!(output.details.as_ref().unwrap()["provider"], provider);
            match name {
                "inspect_image" => assert!(
                    matches!(&output.content[0], ContentBlock::Text(text) if text.text == "The fixture image is red.")
                ),
                "generate_image" => {
                    assert_eq!(std::fs::read(cwd.join("generated.png")).unwrap(), png);
                }
                "tts" => assert_eq!(std::fs::read(cwd.join("spoken.wav")).unwrap(), audio),
                _ => unreachable!(),
            }
            let request = peer.join().expect("native media HTTP peer");
            assert!(
                request
                    .headers
                    .lines()
                    .any(|line| line.eq_ignore_ascii_case(expected_header)),
                "the request must use the selected media provider's saved key"
            );
            assert!(!request.headers.contains(MEDIA_CHAT_KEY));
            assert!(!request.body.to_string().contains(MEDIA_CHAT_KEY));
            assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sdk_retained_media_tool_observes_auth_replacement_and_logout() {
        if isolated_media_auth_test(
            "sdk::tests::sdk_retained_media_tool_observes_auth_replacement_and_logout",
            None,
        ) {
            return;
        }
        let (_directory, mut options, auth_path) = media_auth_fixture("tts");
        let cwd = options
            .working_directory
            .clone()
            .expect("fixture workspace");
        let mut auth = AuthStorage::empty_at(auth_path.clone());
        auth.set(
            "openai",
            crate::auth::AuthCredential::ApiKey {
                key: "sdk-media-before-login".to_string(),
            },
        );
        auth.save().expect("initial saved API key");
        let audio = media_audio_fixture();
        let sse = format!(
            "data: {}\n\ndata: {}\n\n",
            serde_json::json!({
                "type": "speech.audio.delta",
                "audio": base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &audio),
            }),
            serde_json::json!({
                "type": "speech.audio.done",
                "usage": {"input_tokens": 10, "output_tokens": 100, "total_tokens": 110},
            }),
        )
        .into_bytes();
        let (endpoint, peer) = crate::media_tools::test_peer_responses(vec![
            (200, "text/event-stream", sse.clone()),
            (200, "text/event-stream", sse),
        ]);
        options.tool_factory = Some(Arc::new(NativeMediaAuthFactory {
            name: "tts",
            endpoint,
        }));
        let mut handle =
            run_async(create_agent_session(options)).expect("native media SDK session");
        let registry = handle.session().agent.shared_tools().snapshot();
        let retained_tool = registry.get("tts").expect("retain original native tool");
        for (index, filename) in ["before.wav", "after.wav"].into_iter().enumerate() {
            if index == 1 {
                auth.set(
                    "openai",
                    crate::auth::AuthCredential::ApiKey {
                        key: "sdk-media-after-login".to_string(),
                    },
                );
                auth.save().expect("persist changed API key");
                handle.adopt_auth_storage(
                    AuthStorage::load(auth_path.clone()).expect("reload changed credentials"),
                );
            }
            let output = run_async(retained_tool.execute(
                "retained-media-auth",
                serde_json::json!({
                    "text":"Speak with the current API key","provider":"openai",
                    "output_path":filename,"timeout_ms":5000
                }),
                None,
            ))
            .expect("retained tool resolves the current session credential");
            assert!(!output.is_error);
            assert_eq!(std::fs::read(cwd.join(filename)).unwrap(), audio);
        }
        let requests = peer.join().expect("successive native media requests");
        assert_eq!(requests.len(), 2);
        for (request, key) in requests
            .iter()
            .zip(["sdk-media-before-login", "sdk-media-after-login"])
        {
            assert!(request.headers.lines().any(|line| {
                line.eq_ignore_ascii_case(&format!("authorization: Bearer {key}"))
            }));
            assert!(!request.headers.contains(MEDIA_CHAT_KEY));
        }

        assert!(auth.remove("openai"));
        for (oauth_only, filename) in [(false, "logged-out.wav"), (true, "oauth-only.wav")] {
            if oauth_only {
                auth.set(
                    "openai",
                    serde_json::from_value(serde_json::json!({
                        "type":"oauth","access":"sdk-chat-oauth-not-a-media-key",
                        "refresh":"unused-refresh-token","expires":i64::MAX
                    }))
                    .expect("chat OAuth credential"),
                );
            }
            auth.save().expect("persist logout or chat-only OAuth");
            handle.adopt_auth_storage(
                AuthStorage::load(auth_path.clone()).expect("reload credentials after logout"),
            );
            assert_eq!(
                handle.session().agent.stream_options().api_key.as_deref(),
                Some(MEDIA_CHAT_KEY),
                "the explicit chat credential remains available but is not a media credential"
            );
            let error = run_async(retained_tool.execute(
                "media-auth-denied",
                serde_json::json!({
                    "text":"Must not use chat credentials","provider":"openai",
                    "output_path":filename,"timeout_ms":5000
                }),
                None,
            ))
            .expect_err("removed API keys and chat OAuth must not authorize media");
            assert!(
                error.to_string().contains("missing API key"),
                "must refuse before reaching the closed HTTP peer: {error}"
            );
            assert!(!error.to_string().contains(MEDIA_CHAT_KEY));
            assert!(!error.to_string().contains("sdk-chat-oauth-not-a-media-key"));
            assert!(
                !cwd.join(filename).exists(),
                "denied requests write no artifact"
            );
        }
        assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sdk_native_media_pool_429s_do_not_retry_or_escape_exhaustion() {
        const POOL: &str = "sdk-media-pool-first,sdk-media-pool-second";
        const SAVED_KEY: &str = "sdk-media-saved-fallback";
        if isolated_media_auth_test(
            "sdk::tests::sdk_native_media_pool_429s_do_not_retry_or_escape_exhaustion",
            Some(POOL),
        ) {
            return;
        }
        let (_directory, mut options, auth_path) = media_auth_fixture("tts");
        let cwd = options
            .working_directory
            .clone()
            .expect("fixture workspace");
        let mut auth = AuthStorage::empty_at(auth_path);
        auth.set(
            "openai",
            crate::auth::AuthCredential::ApiKey {
                key: SAVED_KEY.to_string(),
            },
        );
        auth.save().expect("persist fallback API key");
        let (endpoint, peer) = crate::media_tools::test_peer_responses(vec![
            (
                429,
                "application/json",
                br#"{"error":{"message":"first-explicit-call-rate-limited"}}"#.to_vec(),
            ),
            (
                429,
                "application/json",
                br#"{"error":{"message":"second-explicit-call-rate-limited"}}"#.to_vec(),
            ),
        ]);
        options.tool_factory = Some(Arc::new(NativeMediaAuthFactory {
            name: "tts",
            endpoint,
        }));
        let handle = run_async(create_agent_session(options)).expect("native media SDK session");
        assert_eq!(
            handle.session().agent.stream_options().api_key.as_deref(),
            Some(MEDIA_CHAT_KEY)
        );
        let registry = handle.session().agent.shared_tools().snapshot();
        let retained_tool = registry.get("tts").expect("retain original native tool");
        for (filename, response_marker) in [
            ("first-limited.wav", "first-explicit-call-rate-limited"),
            ("second-limited.wav", "second-explicit-call-rate-limited"),
        ] {
            let error = run_async(retained_tool.execute(
                response_marker,
                serde_json::json!({
                    "text":"Speak once per explicit invocation","provider":"openai",
                    "output_path":filename,"timeout_ms":5000
                }),
                None,
            ))
            .expect_err("a media 429 must return without replaying the request");
            let message = error.to_string();
            assert!(message.contains("HTTP 429"), "{message}");
            assert!(
                message.contains(response_marker),
                "each explicit call must consume exactly its own response: {message}"
            );
            assert!(
                !cwd.join(filename).exists(),
                "failed requests write no artifact"
            );
        }
        let requests = peer.join().expect("two explicit native media requests");
        assert_eq!(requests.len(), 2);
        // Pool affinity may select either key first. Each key must appear
        // exactly once; a 429 rotates only the next explicit invocation.
        for key in POOL.split(',') {
            let expected = format!("authorization: Bearer {key}");
            assert_eq!(
                requests
                    .iter()
                    .filter(|request| request
                        .headers
                        .lines()
                        .any(|line| line.eq_ignore_ascii_case(&expected)))
                    .count(),
                1,
                "each pool credential must authorize exactly one request"
            );
        }
        for request in &requests {
            for forbidden in [SAVED_KEY, MEDIA_CHAT_KEY] {
                assert!(!request.headers.contains(forbidden));
                assert!(!request.body.to_string().contains(forbidden));
            }
        }
        let error = run_async(retained_tool.execute(
            "exhausted-media-pool",
            serde_json::json!({
                "text":"Must not escape the exhausted pool","provider":"openai",
                "output_path":"pool-exhausted.wav","timeout_ms":5000
            }),
            None,
        ))
        .expect_err("an exhausted pool must refuse before another HTTP request");
        let message = error.to_string();
        assert!(
            message.contains(crate::auth::CREDENTIAL_POOL_EXHAUSTED),
            "must refuse before reaching the closed HTTP peer: {message}"
        );
        for secret in POOL.split(',').chain([SAVED_KEY, MEDIA_CHAT_KEY]) {
            assert!(!message.contains(secret));
        }
        assert!(!cwd.join("pool-exhausted.wav").exists());
        assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
    }

    #[cfg(unix)]
    struct MediaCommandCleanup {
        root_pid_path: PathBuf,
        armed: bool,
    }

    #[cfg(unix)]
    impl Drop for MediaCommandCleanup {
        fn drop(&mut self) {
            if self.armed
                && let Ok(text) = std::fs::read_to_string(&self.root_pid_path)
                && let Ok(pid) = text.trim().parse::<u32>()
                && pid > 1
            {
                // A failed regression must not leave its fixture waiting for
                // release. Successful assertions disarm this fallback first.
                crate::tools::kill_process_group_tree(Some(pid));
            }
        }
    }

    #[cfg(unix)]
    fn media_command_fixture() -> (tempfile::TempDir, SessionOptions, std::net::TcpListener) {
        let (directory, mut options, auth_path) = media_auth_fixture("tts");
        let cwd = options
            .working_directory
            .as_ref()
            .expect("fixture workspace");
        std::fs::write(
            cwd.join("credential-helper.sh"),
            r#"#!/bin/sh
printf '%s\n' "$$" > credential-root.pid
sh -c '
  printf "%s\n" "$$" > credential-child.pid
  printf ready > credential-ready
  while [ ! -f credential-release ]; do sleep 0.01; done
  printf completed > credential-completed
' &
wait
printf sdk-owned-command-key
"#,
        )
        .expect("write gated credential helper");
        let mut auth = AuthStorage::empty_at(auth_path);
        auth.set(
            "openai",
            crate::auth::AuthCredential::ApiKey {
                key: "$CMD:exec sh credential-helper.sh".to_string(),
            },
        );
        auth.save().expect("save command-backed media key");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("loopback listener");
        listener
            .set_nonblocking(true)
            .expect("nonblocking listener");
        options.tool_factory = Some(Arc::new(NativeMediaAuthFactory {
            name: "tts",
            endpoint: format!("http://{}/v1/", listener.local_addr().unwrap()),
        }));
        (directory, options, listener)
    }

    #[cfg(unix)]
    async fn wait_for_media_command_marker(owner: &crate::agent_cx::AgentCx, path: &Path) {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !path.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "credential helper never became ready"
            );
            owner.time().sleep(Duration::from_millis(10)).await;
        }
    }

    #[cfg(unix)]
    async fn media_while_pending<F, T>(
        call: std::pin::Pin<&mut F>,
        observer: impl std::future::Future<Output = T>,
        stage: &str,
    ) -> T
    where
        F: std::future::Future<Output = Result<ToolOutput>> + ?Sized,
    {
        match futures::future::select(call, Box::pin(observer)).await {
            futures::future::Either::Left((result, _)) => {
                panic!("media request settled before {stage}: {result:?}");
            }
            futures::future::Either::Right((value, _)) => value,
        }
    }

    #[cfg(unix)]
    async fn assert_media_command_retired(owner: &crate::agent_cx::AgentCx, cwd: &Path) {
        let read_pid = |name: &str| {
            std::fs::read_to_string(cwd.join(name))
                .expect("credential fixture PID")
                .trim()
                .parse::<u32>()
                .expect("positive fixture PID")
        };
        let root = rustix::process::Pid::from_raw(
            i32::try_from(read_pid("credential-root.pid")).expect("root PID fits i32"),
        )
        .expect("nonzero root PID");
        assert!(
            rustix::process::test_kill_process(root).is_err(),
            "credential helper root must be reaped before the call settles"
        );
        let child = sysinfo::Pid::from_u32(read_pid("credential-child.pid"));
        let mut processes = sysinfo::System::new().expect("initialize sysinfo");
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            processes.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[child]), true);
            if processes.process(child).is_none_or(|process| {
                matches!(
                    process.status(),
                    sysinfo::ProcessStatus::Zombie | sysinfo::ProcessStatus::Dead
                )
            }) {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "credential descendant is still running"
            );
            owner.time().sleep(Duration::from_millis(10)).await;
        }
    }

    #[cfg(unix)]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn sdk_media_command_cancellation_and_drop_stop_owned_helpers_without_http() {
        if isolated_media_auth_test(
            "sdk::tests::sdk_media_command_cancellation_and_drop_stop_owned_helpers_without_http",
            None,
        ) {
            return;
        }
        for cancel in [true, false] {
            let (_directory, options, listener) = media_command_fixture();
            let cwd = options
                .working_directory
                .clone()
                .expect("fixture workspace");
            let mut cleanup = MediaCommandCleanup {
                root_pid_path: cwd.join("credential-root.pid"),
                armed: true,
            };
            let runtime = RuntimeBuilder::current_thread()
                .with_reactor(create_reactor().expect("reactor"))
                .build()
                .expect("current-thread runtime");
            let invocation = crate::agent_cx::AgentCx::from_cx(
                runtime.request_cx_with_budget(asupersync::Budget::new()),
            );
            runtime.block_on(Box::pin(async {
                let observer = crate::agent_cx::AgentCx::for_current_or_request();
                let handle = create_agent_session(options)
                    .await
                    .expect("native media SDK session");
                let registry = handle.session().agent.shared_tools().snapshot();
                let retained_tool = registry.get("tts").expect("retained native TTS tool");
                let mut call = Box::pin(invocation.with_current(retained_tool.execute(
                    "owned-media-command",
                    serde_json::json!({
                        "text":"Do not send this request","provider":"openai",
                        "output_path":"cancelled.wav","timeout_ms":30000
                    }),
                    None,
                )));
                media_while_pending(
                    call.as_mut(),
                    wait_for_media_command_marker(&observer, &cwd.join("credential-ready")),
                    "the helper readiness marker",
                )
                .await;
                // This timer runs on the same current-thread runtime while the
                // helper waits for a file only this test can create.
                media_while_pending(
                    call.as_mut(),
                    observer.time().sleep(Duration::from_millis(20)),
                    "current-thread timer progress",
                )
                .await;
                if cancel {
                    invocation.cancel_with(
                        asupersync::types::CancelKind::User,
                        Some("cancel media helper"),
                    );
                    let result = match futures::future::select(
                        call.as_mut(),
                        Box::pin(observer.time().sleep(Duration::from_secs(2))),
                    )
                    .await
                    {
                        futures::future::Either::Left((result, _)) => result,
                        futures::future::Either::Right(_) => {
                            panic!("media helper ignored owner cancellation")
                        }
                    };
                    let error =
                        result.expect_err("cancelled credential preparation cannot send HTTP");
                    assert!(
                        matches!(&error, Error::Aborted)
                            || error.to_string().to_ascii_lowercase().contains("cancel"),
                        "expected cancellation, got {error}"
                    );
                }
                drop(call);
                assert_media_command_retired(&observer, &cwd).await;
                std::fs::write(cwd.join("credential-release"), "release")
                    .expect("release any leaked descendant");
                observer.time().sleep(Duration::from_millis(100)).await;
                assert!(
                    !cwd.join("credential-completed").exists(),
                    "a cancelled/dropped helper must not finish after release"
                );
                assert!(
                    matches!(listener.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock)
                );
                assert!(!cwd.join("cancelled.wav").exists());
                cleanup.armed = false;
                assert!(handle.shutdown_owned_resources().await.completed_cleanly());
            }));
        }
    }

    #[cfg(unix)]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn sdk_media_command_preparation_shares_the_http_deadline() {
        if isolated_media_auth_test(
            "sdk::tests::sdk_media_command_preparation_shares_the_http_deadline",
            None,
        ) {
            return;
        }
        let (_directory, options, listener) = media_command_fixture();
        let cwd = options
            .working_directory
            .clone()
            .expect("fixture workspace");
        let mut cleanup = MediaCommandCleanup {
            root_pid_path: cwd.join("credential-root.pid"),
            armed: true,
        };
        let runtime = RuntimeBuilder::current_thread()
            .with_reactor(create_reactor().expect("reactor"))
            .build()
            .expect("current-thread runtime");
        let invocation = crate::agent_cx::AgentCx::from_cx(
            runtime.request_cx_with_budget(asupersync::Budget::new()),
        );
        runtime.block_on(Box::pin(async {
            let observer = crate::agent_cx::AgentCx::for_current_or_request();
            let handle = create_agent_session(options)
                .await
                .expect("native media SDK session");
            let registry = handle.session().agent.shared_tools().snapshot();
            let retained_tool = registry.get("tts").expect("retained native TTS tool");
            let mut call = Box::pin(invocation.with_current(retained_tool.execute(
                "media-command-deadline",
                serde_json::json!({
                    "text":"Bound credential preparation and HTTP together","provider":"openai",
                    "output_path":"deadline.wav","timeout_ms":4000
                }),
                None,
            )));
            media_while_pending(
                call.as_mut(),
                wait_for_media_command_marker(&observer, &cwd.join("credential-ready")),
                "the helper readiness marker",
            )
            .await;
            let helper_ready = std::time::Instant::now();
            media_while_pending(
                call.as_mut(),
                observer.time().sleep(Duration::from_secs(2)),
                "credential preparation consuming part of the request deadline",
            )
            .await;
            std::fs::write(cwd.join("credential-release"), "release")
                .expect("release successful credential helper");
            let connection = media_while_pending(
                call.as_mut(),
                async {
                    loop {
                        match listener.accept() {
                            Ok((socket, _)) => break socket,
                            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                                observer.time().sleep(Duration::from_millis(10)).await;
                            }
                            Err(error) => panic!("accept native media HTTP request: {error}"),
                        }
                    }
                },
                "HTTP connection after successful credential preparation",
            )
            .await;
            // Keep the real connection open without replying. A fresh four-second
            // HTTP allowance would exceed this guard after the two-second helper.
            // Measure after helper startup so output preflight is outside the oracle.
            let guard = Duration::from_secs(5).saturating_sub(helper_ready.elapsed());
            let result = match futures::future::select(
                call.as_mut(),
                Box::pin(observer.time().sleep(guard)),
            )
            .await
            {
                futures::future::Either::Left((result, _)) => result,
                futures::future::Either::Right(_) => {
                    panic!("HTTP received a fresh timeout after credential preparation")
                }
            };
            let error = result.expect_err("the shared media deadline must expire");
            let message = error.to_string().to_ascii_lowercase();
            assert!(
                message.contains("timed out") || message.contains("timeout"),
                "{error}"
            );
            drop(call);
            drop(connection);
            assert_media_command_retired(&observer, &cwd).await;
            assert!(cwd.join("credential-completed").exists());
            assert!(!cwd.join("deadline.wav").exists());
            cleanup.armed = false;
            assert!(handle.shutdown_owned_resources().await.completed_cleanly());
        }));
    }

    #[test]
    fn sdk_media_aggregate_aliases_respect_global_project_merge_and_trust() {
        for (global_key, project_key) in [
            ("enable_media", "enableMedia"),
            ("enableMedia", "enable_media"),
        ] {
            for global_enabled in [false, true] {
                for trusted in [false, true] {
                    let global = serde_json::json!({
                        "media": { (global_key): global_enabled }
                    })
                    .to_string();
                    let project = serde_json::json!({
                        "media": { (project_key): !global_enabled }
                    })
                    .to_string();
                    let (_tmp, options) = guarded_settings_fixture(trusted, &global, &project);
                    let handle = run_async(create_agent_session(options))
                        .expect("start session with admitted media settings");
                    let enabled = if trusted {
                        !global_enabled
                    } else {
                        global_enabled
                    };
                    let expected: &[&str] = if enabled {
                        &["inspect_image", "generate_image", "tts"]
                    } else {
                        &[]
                    };
                    assert_session_media_tools(&handle, expected);
                    assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
                }
            }
        }
    }

    #[test]
    fn sdk_media_individual_overrides_are_applied_after_layer_merging() {
        let cases: &[(&str, &str, &[&str])] = &[
            (
                r#"{"media":{"enable_media":true,"enable_tts":false}}"#,
                r#"{"media":{"enableMedia":true,"enableInspectImage":false}}"#,
                &["generate_image"],
            ),
            (
                r#"{"media":{"enableMedia":true,"enableGenerateImage":false}}"#,
                r#"{"media":{"enable_media":true,"enable_tts":false}}"#,
                &["inspect_image"],
            ),
            (
                r#"{"media":{"enableMedia":false,"enableInspectImage":true}}"#,
                r#"{"media":{"enable_media":false,"enable_generate_image":true}}"#,
                &["inspect_image", "generate_image"],
            ),
            (
                r#"{"media":{"enable_media":true,"enable_tts":false}}"#,
                r#"{"media":{"enableTts":true,"enableReadMedia":true}}"#,
                &["inspect_image", "generate_image", "tts", "read_media"],
            ),
        ];
        for &(global, project, expected) in cases {
            let (_tmp, options) = guarded_settings_fixture(true, global, project);
            let handle = run_async(create_agent_session(options))
                .expect("start session with merged media settings");
            assert_session_media_tools(&handle, expected);
            assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
        }
    }

    #[test]
    fn sdk_media_aggregate_preserves_explicit_and_strict_tool_selections() {
        let cases: &[(bool, Option<&[&str]>, &[&str])] = &[
            (
                false,
                Some(&["read"]),
                &["inspect_image", "generate_image", "tts"],
            ),
            (true, Some(&["read"]), &[]),
            (true, Some(&["read", "inspect_image"]), &["inspect_image"]),
            (true, None, &[]),
        ];
        for &(strict, selected, expected) in cases {
            let (_tmp, mut options) =
                guarded_settings_fixture(true, r#"{"media":{"enableMedia":true}}"#, "{}");
            options.tool_factory =
                strict.then(|| Arc::new(ExplicitBuiltinTools) as Arc<dyn ToolFactory>);
            options.enabled_tools =
                selected.map(|names| names.iter().map(|name| (*name).to_string()).collect());
            let handle = run_async(create_agent_session(options))
                .expect("start session with a selected tool list");
            assert_session_media_tools(&handle, expected);
            if let Some(selected) = selected {
                for name in selected {
                    assert!(handle.has_tool(name), "explicit {name}");
                }
            }
            assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
        }
    }

    #[test]
    fn sdk_media_aggregate_cannot_restore_disabled_builtins() {
        for strict in [false, true] {
            for selected in [Vec::new(), vec![String::new()], vec![" , ".to_string()]] {
                let (_tmp, mut options) = guarded_settings_fixture(
                    true,
                    r#"{"media":{"enable_media":true,"enable_read_media":true}}"#,
                    "{}",
                );
                options.tool_factory =
                    strict.then(|| Arc::new(ExplicitBuiltinTools) as Arc<dyn ToolFactory>);
                options.enabled_tools = Some(selected);
                let handle = run_async(create_agent_session(options))
                    .expect("start session with builtins disabled");
                assert_session_media_tools(&handle, &[]);
                let registry = handle.session().agent.shared_tools().snapshot();
                assert!(registry.tools().is_empty());
                assert!(registry.discoverable_index().is_empty());
                assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
            }
        }
    }

    #[test]
    fn sdk_media_load_modes_and_explicit_names_keep_their_precedence() {
        let cases: &[(&str, Option<&[&str]>, &[&str])] = &[
            (
                r#"{
                    "media":{"enableMedia":true},
                    "tools":{"loadMode":{
                        "inspect_image":"off","generate_image":"off","tts":"off"
                    }}
                }"#,
                None,
                &[],
            ),
            (
                r#"{
                    "media":{"enable_media":true},
                    "tools":{"load_mode":{
                        "inspect_image":"off","generate_image":"off","tts":"off"
                    }}
                }"#,
                Some(&["tts"]),
                &["tts"],
            ),
            (
                r#"{
                    "media":{
                        "enableMedia":false,"enableInspectImage":false,
                        "enableGenerateImage":false,"enableTts":false
                    },
                    "tools":{"loadMode":{
                        "inspect_image":"off","generate_image":"off","tts":"off"
                    }}
                }"#,
                Some(&["inspect_image", "generate_image", "tts"]),
                &["inspect_image", "generate_image", "tts"],
            ),
        ];
        for &(global, selected, expected) in cases {
            let (_tmp, mut options) = guarded_settings_fixture(true, global, "{}");
            options.enabled_tools =
                selected.map(|names| names.iter().map(|name| (*name).to_string()).collect());
            let handle = run_async(create_agent_session(options))
                .expect("start session with media exposure settings");
            assert_session_media_tools(&handle, expected);
            assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sdk_builtin_ceiling_survives_settings_driven_registry_construction() {
        const AUTOMATIC: [&str; 7] = [
            "browser",
            "computer",
            "inspect_image",
            "read_media",
            "generate_image",
            "tts",
            "manage_skill",
        ];
        let cases: &[(bool, Option<&[&str]>)] = &[
            (false, Some(&["read", "grep"])),
            (true, Some(&["read", "grep"])),
            (
                true,
                Some(&[
                    "read",
                    "browser",
                    "computer",
                    "inspect_image",
                    "read_media",
                    "generate_image",
                    "tts",
                    "eval",
                    "github",
                    "security_scan",
                    "subagent",
                ]),
            ),
            (true, Some(&[])),
            (true, None),
        ];
        for &(strict, selected) in cases {
            let (_tmp, mut options) = guarded_optional_tool_fixture(true);
            let global_dir = options
                .workspace_trust_guard
                .as_ref()
                .expect("fixture admission")
                .global_dir();
            std::fs::write(
                global_dir.join("settings.json"),
                serde_json::json!({
                    "browser": { "enableBrowser": true },
                    "computer": { "enableComputer": true },
                    "media": {
                        "enableInspectImage": true,
                        "enableReadMedia": true,
                        "enableGenerateImage": true,
                        "enableTts": true
                    }
                })
                .to_string(),
            )
            .expect("global automatic tool settings");
            options.tool_factory =
                strict.then(|| Arc::new(ExplicitBuiltinTools) as Arc<dyn ToolFactory>);
            options.enabled_tools =
                selected.map(|names| names.iter().map(|name| (*name).to_string()).collect());
            let handle = run_async(create_agent_session(options)).expect("create SDK session");
            if let Some(selected) = selected {
                for name in selected {
                    assert!(handle.has_tool(name), "explicit {name}");
                }
            }
            for name in AUTOMATIC {
                assert_eq!(
                    handle.has_tool(name),
                    !strict || selected.is_some_and(|names| names.contains(&name)),
                    "{name}, strict={strict}, selected={selected:?}"
                );
            }
            for name in ["eval", "github", "security_scan", "subagent"] {
                assert_eq!(
                    handle.has_tool(name),
                    selected.is_none_or(|names| names.contains(&name)),
                    "{name}"
                );
            }
            if strict {
                let registry = handle.session().agent.shared_tools().snapshot();
                if let Some(selected) = selected {
                    assert!(
                        registry.tools().iter().all(|tool| {
                            selected.contains(&tool.name()) || tool.name() == "xdev"
                        })
                    );
                    assert!(
                        registry
                            .discoverable_index()
                            .iter()
                            .all(|(name, _)| selected.contains(&name.as_str()))
                    );
                    assert_eq!(registry.builtins_disabled(), selected.is_empty());
                }
                assert_eq!(
                    handle.has_tool("xdev"),
                    !registry.discoverable_index().is_empty()
                );
            }
            let shutdown = run_async(handle.shutdown_owned_resources());
            assert!(shutdown.completed_cleanly());
        }
    }

    fn guarded_optional_tool_fixture(trusted: bool) -> (tempfile::TempDir, SessionOptions) {
        let settings = |enabled| {
            serde_json::json!({
                "tools": {
                    "enableEval": enabled,
                    "enableGithub": enabled,
                    "enableSecurityScan": enabled,
                    "enableSubagent": enabled
                }
            })
            .to_string()
        };
        guarded_settings_fixture(trusted, &settings(false), &settings(true))
    }

    fn guarded_settings_fixture(
        trusted: bool,
        global_settings: &str,
        project_settings: &str,
    ) -> (tempfile::TempDir, SessionOptions) {
        use crate::workspace_trust::{
            TRUST_STORE_FILE, TrustInputs, WorkspaceTrustGuard, establish,
        };

        let tmp = tempdir().expect("tempdir");
        let cwd = tmp.path().join("workspace");
        let global_dir = tmp.path().join("global");
        std::fs::create_dir_all(cwd.join(".pi/extensions")).expect("project resources");
        std::fs::create_dir_all(&global_dir).expect("global directory");
        std::fs::write(global_dir.join("settings.json"), global_settings).expect("global settings");
        std::fs::write(cwd.join(".pi/settings.json"), project_settings).expect("project settings");
        std::fs::write(
            cwd.join(".pi/extensions/trust_guard.js"),
            "export default function init() {}\n",
        )
        .expect("benign project extension");
        let inputs = TrustInputs {
            cli_trust: trusted,
            trust_all_workspaces: false,
            env_override: None,
            interactive: false,
        };
        let state = establish(&cwd, &global_dir.join(TRUST_STORE_FILE), &inputs, |_| {
            panic!("noninteractive fixture must not prompt")
        })
        .expect("establish workspace trust");
        assert_eq!(state.trusted, trusted);
        let options = SessionOptions {
            workspace_trusted: !trusted,
            workspace_trust_guard: Some(WorkspaceTrustGuard::from_established(
                &cwd,
                &state,
                &inputs,
                &global_dir,
                None,
            )),
            no_context_files: true,
            ..hermetic_session_options(&cwd)
        };
        (tmp, options)
    }

    #[test]
    fn sdk_guarded_sessions_reject_changed_project_resources_before_initialization() {
        const OPTIONAL: [&str; 4] = ["eval", "github", "security_scan", "subagent"];
        for changed_surface in ["settings", "extension"] {
            let (_tmp, mut options) = guarded_optional_tool_fixture(true);
            let cwd = options
                .working_directory
                .clone()
                .expect("fixture workspace");
            let extension_path = cwd.join(".pi/extensions/trust_guard.js");
            options.extension_paths = vec![extension_path.clone()];
            assert!(!options.workspace_trusted, "the captured grant must win");
            let probe = cwd.join("still_live.txt");
            std::fs::write(&probe, "the admitted session is still usable")
                .expect("write read probe");
            let handle = run_async(create_agent_session(options.clone()))
                .expect("construct originally admitted session");
            assert!(handle.extension_manager().is_some());
            for name in OPTIONAL {
                assert!(handle.has_tool(name), "captured grant enables {name}");
            }

            if changed_surface == "settings" {
                std::fs::write(
                    cwd.join(".pi/settings.json"),
                    r#"{"tools":{"enableEval":false}}"#,
                )
                .expect("change project settings");
            } else {
                std::fs::write(
                    &extension_path,
                    "throw new Error('STALE_TRUST_EXTENSION_EXECUTED');\n\
                     export default function init() {}\n",
                )
                .expect("poison the previously discovered extension");
            }
            let error = run_async(create_agent_session(options))
                .err()
                .expect("changed project resources must require renewed trust")
                .to_string();
            assert!(
                error.contains("PI_WORKSPACE_TRUST_RESTART_REQUIRED"),
                "{changed_surface}: {error}"
            );
            assert!(
                !error.contains("STALE_TRUST_EXTENSION_EXECUTED"),
                "the extension must not initialize before trust is checked: {error}"
            );
            for name in OPTIONAL {
                assert!(handle.has_tool(name), "the original session retains {name}");
            }
            let tools = handle.session().agent.shared_tools().snapshot();
            let output = run_async(tools.get("read").expect("live read tool").execute(
                "after-rejected-rebuild",
                serde_json::json!({"path": probe}),
                None,
            ))
            .expect("the original session can still execute tools");
            assert!(!output.is_error);
            assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
        }
    }

    #[test]
    fn sdk_guarded_denial_cannot_be_overridden_by_the_legacy_trust_boolean() {
        let (_tmp, options) = guarded_optional_tool_fixture(false);
        assert!(
            options.workspace_trusted,
            "the fixture supplies conflicting trust"
        );
        let handle = run_async(create_agent_session(options)).expect("create denied session");
        for name in ["eval", "github", "security_scan", "subagent"] {
            assert!(
                !handle.has_tool(name),
                "captured denial must exclude {name}"
            );
        }
        assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn explicit_builtin_factory_keeps_session_scope_recorder_and_admission() {
        use crate::workspace_trust::{
            TRUST_STORE_FILE, TrustInputs, WorkspaceTrustGuard, establish,
        };

        let (tmp, mut options) = guarded_optional_tool_fixture(true);
        let cwd = options
            .working_directory
            .clone()
            .expect("fixture workspace");
        let global_dir = tmp.path().join("global");
        let agents = cwd.join(".pi/agents");
        std::fs::create_dir_all(&agents).expect("project agent directory");
        let definition = "---\nname: factory-context-probe\ndescription: Discovery sentinel\ntools: read\n---\nProject instructions\n";
        for name in ["first.md", "second.md"] {
            std::fs::write(agents.join(name), definition).expect("duplicate project role");
        }
        let inputs = TrustInputs {
            cli_trust: true,
            trust_all_workspaces: false,
            env_override: None,
            interactive: false,
        };
        let state = establish(&cwd, &global_dir.join(TRUST_STORE_FILE), &inputs, |_| {
            panic!("noninteractive fixture must not prompt")
        })
        .expect("admit complete project surface");
        options.workspace_trust_guard = Some(WorkspaceTrustGuard::from_established(
            &cwd,
            &state,
            &inputs,
            &global_dir,
            None,
        ));
        assert!(!options.workspace_trusted, "the effective guard must win");

        let additional = tmp.path().join("additional");
        std::fs::create_dir(&additional).expect("additional root");
        let path = additional.join("probe.txt");
        std::fs::write(&path, "before").expect("original contents");
        let mut workspace = crate::workspace::WorkspaceHandle::single(&cwd);
        workspace.add_root(&additional);
        let recorder = Arc::new(crate::undo::FileMutationRecorder::default());
        options.workspace = Some(workspace.clone());
        options.mutation_recorder = Some(Arc::clone(&recorder));
        options.enabled_tools = Some(vec!["write".to_string(), "subagent".to_string()]);
        options.tool_factory = Some(Arc::new(ExplicitBuiltinTools));

        let handle = run_async(create_agent_session(options)).expect("strict SDK session");
        let tools = handle.session().agent.shared_tools().snapshot();
        assert!(Arc::ptr_eq(
            &tools.mutation_recorder().expect("session undo recorder"),
            &recorder,
        ));
        let write = tools.get("write").expect("selected write tool");
        let written = run_async(write.execute(
            "factory-context-write",
            serde_json::json!({"path": path, "content": "after"}),
            None,
        ))
        .expect("the factory must share the admitted additional root");
        assert!(!written.is_error);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "after");
        assert_eq!(recorder.undo(1, false).applied.len(), 1);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "before");
        assert!(workspace.remove_root(&additional));
        assert!(
            run_async(write.execute(
                "factory-context-revoked",
                serde_json::json!({"path": path, "content": "must stay denied"}),
                None,
            ))
            .is_err()
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "before");

        let subagent = tools.get("subagent").expect("selected subagent tool");
        let probe = || {
            run_async(subagent.execute(
                "factory-context-discovery",
                serde_json::json!({
                    "agent": "missing-factory-context-probe",
                    "task": "inspect discovery only",
                    "scope": "project"
                }),
                None,
            ))
        };
        let error = probe().expect_err("admitted duplicate profiles are parsed");
        assert!(error.to_string().contains("PI_AGENT_DEFINITION_DUPLICATE"));
        std::fs::write(agents.join("first.md"), format!("{definition}Changed\n"))
            .expect("change the admitted profile");
        let error = probe().expect_err("project admission must be revalidated");
        assert!(
            error
                .to_string()
                .contains("PI_WORKSPACE_TRUST_RESTART_REQUIRED")
        );
        assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
    }

    #[test]
    fn sdk_subagent_discovery_uses_the_session_admission_and_rechecks_project_changes() {
        use crate::workspace_trust::{
            TRUST_STORE_FILE, TrustInputs, WorkspaceTrustGuard, establish,
        };

        for trusted in [false, true] {
            let (tmp, mut options) = guarded_optional_tool_fixture(trusted);
            let cwd = options
                .working_directory
                .clone()
                .expect("fixture workspace");
            let global_dir = tmp.path().join("global");
            std::fs::write(
                global_dir.join("settings.json"),
                r#"{"tools":{"enableSubagent":true}}"#,
            )
            .expect("persistently enable native subagents");
            let agents = cwd.join(".pi/agents");
            std::fs::create_dir_all(&agents).expect("project agents directory");
            let definition = "---\nname: sdk-project-probe\ndescription: Discovery sentinel\ntools: bash,eval\n---\nProject instructions\n";
            for name in ["first.md", "second.md"] {
                std::fs::write(agents.join(name), definition).expect("duplicate project role");
            }
            let inputs = TrustInputs {
                cli_trust: trusted,
                trust_all_workspaces: false,
                env_override: None,
                interactive: false,
            };
            let state = establish(&cwd, &global_dir.join(TRUST_STORE_FILE), &inputs, |_| {
                Ok(false)
            })
            .expect("admit complete project surface");
            options.workspace_trust_guard = Some(WorkspaceTrustGuard::from_established(
                &cwd,
                &state,
                &inputs,
                &global_dir,
                None,
            ));
            let handle = run_async(create_agent_session(options)).expect("create guarded session");
            let tools = handle.session().agent.shared_tools().snapshot();
            let tool = tools.get("subagent").expect("settings-enabled subagent");
            // An unknown name exercises discovery without ever launching a child.
            let probe = |scope| {
                run_async(tool.execute(
                    "sdk-agent-trust-probe",
                    serde_json::json!({
                        "agent": "missing-sdk-trust-probe",
                        "task": "inspect discovery only",
                        "scope": scope
                    }),
                    None,
                ))
            };
            let user_only = probe("user").expect("global and bundled discovery remains usable");
            assert!(user_only.is_error);
            let discovered = probe("both");
            if trusted {
                let error = discovered.expect_err("trusted duplicate definitions are parsed");
                assert!(error.to_string().contains("PI_AGENT_DEFINITION_DUPLICATE"));
                std::fs::write(agents.join("first.md"), format!("{definition}Changed\n"))
                    .expect("mutate admitted project profile");
                let error = probe("both").expect_err("stale project admission must fail");
                assert!(
                    error
                        .to_string()
                        .contains("PI_WORKSPACE_TRUST_RESTART_REQUIRED")
                );
            } else {
                let output = discovered.expect("denied project files must not be parsed");
                assert!(output.is_error);
                assert_eq!(
                    output.details.expect("structured unknown-agent result")["results"][0]["error"],
                    "Unknown agent: missing-sdk-trust-probe"
                );
            }
            assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
        }
    }

    #[test]
    fn out_surface_default_respects_reloaded_workspace_settings_and_sdk_overrides() {
        let tmp = tempdir().expect("tempdir");
        let cwd = tmp.path().join("workspace");
        let global_dir = tmp.path().join("global");
        std::fs::create_dir_all(cwd.join(".pi")).unwrap();
        std::fs::create_dir_all(&global_dir).unwrap();
        let options = SessionOptions {
            out_default_enabled: true,
            ..SessionOptions::default()
        };

        let mut initial = load_session_config(&cwd, &global_dir, None, true).unwrap();
        apply_session_out_config(&mut initial, &options);
        assert_eq!(initial.out.as_ref().unwrap().enabled, Some(true));
        assert!(options.out_enabled.is_none());

        std::fs::write(
            cwd.join(".pi/settings.json"),
            r#"{"out":{"enabled":false}}"#,
        )
        .unwrap();
        let rebuilt_options = options.clone();
        assert!(options.out_enabled.is_none());
        let mut rebuilt = load_session_config(&cwd, &global_dir, None, true).unwrap();
        apply_session_out_config(&mut rebuilt, &rebuilt_options);
        assert_eq!(rebuilt.out.as_ref().unwrap().enabled, Some(false));

        let override_options = SessionOptions {
            out_enabled: Some(true),
            ..SessionOptions::default()
        };
        let mut overridden = load_session_config(&cwd, &global_dir, None, true).unwrap();
        apply_session_out_config(&mut overridden, &override_options);
        assert_eq!(overridden.out.as_ref().unwrap().enabled, Some(true));

        let mut sdk_default = Config::default();
        apply_session_out_config(&mut sdk_default, &SessionOptions::default());
        assert_eq!(sdk_default.out.as_ref().unwrap().enabled, Some(false));
        let mut explicit_disabled = initial;
        apply_session_out_config(
            &mut explicit_disabled,
            &SessionOptions {
                out_enabled: Some(false),
                out_default_enabled: true,
                ..SessionOptions::default()
            },
        );
        assert_eq!(explicit_disabled.out.as_ref().unwrap().enabled, Some(false));
    }

    /// Configured secrets settings govern an SDK-built session (the default
    /// FTUI stack): user patterns are obfuscated and block mode refuses,
    /// where the session used to run the built-in default regardless.
    #[test]
    fn sessions_apply_the_configured_secrets_settings() {
        let session_with = |settings: &str| {
            let tmp = tempdir().expect("tempdir");
            std::fs::create_dir_all(tmp.path().join(".pi")).expect("create project config dir");
            std::fs::write(tmp.path().join(".pi/settings.json"), settings)
                .expect("write project settings");
            let mut options = hermetic_session_options(tmp.path());
            options.workspace_trusted = true;
            (
                tmp,
                run_async(create_agent_session(options)).expect("create session"),
            )
        };

        let (_tmp, mut handle) =
            session_with(r#"{"secrets":{"extra_patterns":["ACME-[0-9]{6}"]}}"#);
        let out = handle
            .session_mut()
            .agent
            .secrets_transform_outbound_text("token ACME-123456 here")
            .expect("obfuscate mode");
        assert!(!out.contains("ACME-123456"), "user pattern applied: {out}");

        let (_tmp, mut handle) =
            session_with(r#"{"secrets":{"mode":"block","extra_patterns":["ACME-[0-9]{6}"]}}"#);
        assert!(
            handle
                .session_mut()
                .agent
                .secrets_transform_outbound_text("token ACME-123456 here")
                .is_err(),
            "block mode refuses"
        );
    }

    /// `--no-context-files` (gh #216) reaches SDK-built sessions: the
    /// project's AGENTS.md is left out when it is set and read when not.
    #[test]
    fn no_context_files_keeps_agents_md_out_of_the_prompt() {
        let prompt_with = |no_context_files: bool| {
            let tmp = tempdir().expect("tempdir");
            std::fs::write(
                tmp.path().join("AGENTS.md"),
                "gh216-context-marker: follow the house style",
            )
            .expect("write AGENTS.md");
            let mut options = hermetic_session_options(tmp.path());
            options.workspace_trusted = true;
            options.no_context_files = no_context_files;
            let handle = run_async(create_agent_session(options)).expect("create session");
            handle
                .session()
                .agent
                .system_prompt()
                .unwrap_or_default()
                .to_string()
        };
        if std::env::var_os("PI_TEST_MODE").is_none() {
            assert!(prompt_with(false).contains("gh216-context-marker"));
        }
        assert!(!prompt_with(true).contains("gh216-context-marker"));
    }

    /// The host's skills block reaches the session's system prompt; without
    /// one (an embedder that loads no skills) nothing is listed.
    #[test]
    fn sessions_list_the_host_provided_skills() {
        let block =
            "\n\n<available_skills>\n  <skill><name>demo-skill</name></skill>\n</available_skills>";
        let prompt_with = |skills_prompt: Option<String>| {
            let tmp = tempdir().expect("tempdir");
            let mut options = hermetic_session_options(tmp.path());
            options.skills_prompt = skills_prompt;
            let handle = run_async(create_agent_session(options)).expect("create session");
            handle
                .session()
                .agent
                .system_prompt()
                .unwrap_or_default()
                .to_string()
        };
        assert!(prompt_with(Some(block.to_string())).contains("demo-skill"));
        assert!(!prompt_with(None).contains("available_skills"));
    }

    #[test]
    fn sessions_use_the_configured_queue_modes() {
        let modes_for = |mode: &str| {
            let tmp = tempdir().expect("tempdir");
            std::fs::create_dir_all(tmp.path().join(".pi")).expect("create project config dir");
            std::fs::write(
                tmp.path().join(".pi/settings.json"),
                format!(r#"{{"steeringMode":"{mode}","followUpMode":"{mode}"}}"#),
            )
            .expect("write project settings");
            let mut options = hermetic_session_options(tmp.path());
            options.workspace_trusted = true;
            let handle = run_async(create_agent_session(options)).expect("create session");
            handle.session().agent.queue_modes()
        };
        assert_eq!(modes_for("all"), (QueueMode::All, QueueMode::All));
        assert_eq!(
            modes_for("one-at-a-time"),
            (QueueMode::OneAtATime, QueueMode::OneAtATime)
        );
    }

    /// A fixture extension that observes and does nothing else.
    fn observing_extension(dir: &Path) -> PathBuf {
        let path = dir.join("observe.mjs");
        std::fs::write(
            &path,
            "export default function (pi) {\n  pi.on(\"message_update\", async () => {});\n}\n",
        )
        .expect("write fixture extension");
        path
    }

    /// An embedder that loads extensions and supplies no runtime gets one
    /// built for the session (bd-8rvry).
    ///
    /// Without it the session works and its extensions observe nothing: the
    /// coalescer `make_combined_callback` installs has nothing to spawn onto,
    /// so `message_*` and `tool_execution_*` are never delivered, with no error
    /// anywhere. That is bd-82331's failure moved from the in-tree surfaces,
    /// which all supply a runtime now, to everyone outside this repo.
    #[test]
    fn extensions_without_a_supplied_runtime_get_one_built_for_them() {
        let tmp = tempdir().expect("tempdir");
        let mut options = hermetic_session_options(tmp.path());
        options.extension_paths = vec![observing_extension(tmp.path())];

        let handle = run_async(create_agent_session(options)).expect("create session");

        assert!(
            handle.session.extensions.is_some(),
            "the fixture extension must load, or this test is asserting nothing"
        );
        assert!(
            handle.event_runtime.is_some(),
            "a session that loads extensions and was given no runtime must build one and own it"
        );
        assert!(
            handle.session.runtime_handle().is_some(),
            "the built runtime must be installed on the session, not merely held: the coalescer \
             reads it from there"
        );
    }

    /// A supplied runtime is used as-is; no second one appears (bd-8rvry).
    #[test]
    fn a_supplied_runtime_is_not_replaced_by_a_built_one() {
        let tmp = tempdir().expect("tempdir");
        let runtime = asupersync::runtime::RuntimeBuilder::new()
            .build()
            .expect("runtime for handle");
        let mut options = hermetic_session_options(tmp.path());
        options.extension_paths = vec![observing_extension(tmp.path())];
        options.runtime_handle = Some(runtime.handle());

        let handle = run_async(create_agent_session(options)).expect("create session");

        assert!(
            handle.event_runtime.is_none(),
            "an embedder that supplied a runtime must not have a second one started behind its \
             back: four worker threads appearing unasked is worse than the problem it solves"
        );
        assert!(
            handle.session.runtime_handle().is_some(),
            "the supplied handle must still be installed"
        );
    }

    /// No extensions, no runtime, nothing allocated (bd-8rvry).
    #[test]
    fn a_session_without_extensions_builds_no_runtime() {
        let tmp = tempdir().expect("tempdir");
        let handle = run_async(create_agent_session(hermetic_session_options(tmp.path())))
            .expect("create session");

        assert!(
            handle.session.extensions.is_none(),
            "the hermetic options must not load extensions, or this test asserts nothing"
        );
        assert!(
            handle.event_runtime.is_none(),
            "a session with nothing to observe must not start worker threads for observation"
        );
    }

    #[test]
    fn create_agent_session_with_explicit_test_provider_succeeds() {
        let tmp = tempdir().expect("tempdir");
        let options = hermetic_session_options(tmp.path());

        let handle = run_async(create_agent_session(options)).expect("create session");
        let provider = handle.session().agent.provider();
        assert!(!provider.name().is_empty());
        assert!(!provider.model_id().is_empty());
        assert_eq!(handle.model().0, provider.name());
        assert_eq!(handle.model().1, provider.model_id());
    }

    /// bd-jtehj: a RELATIVE `SessionOptions::package_dir` must resolve
    /// against the SESSION's working directory rather than the ambient
    /// process cwd, so prompt-advertised paths are the same absolute
    /// locations the session tools read. Mutation-sensitive: before the fix,
    /// prompt discovery ran from the process cwd — where `relpkgs` does not
    /// exist — and the docs block was silently omitted.
    #[test]
    fn create_agent_session_resolves_relative_package_dir_against_working_directory() {
        let _lock = current_dir_lock();
        // Ambient process cwd differs from the session root on purpose.
        let process_cwd = tempdir().expect("process cwd");
        let sdk_cwd = tempdir().expect("sdk cwd");
        let _guard = CurrentDirGuard::new(process_cwd.path());

        let pkg_root = sdk_cwd.path().join("relpkgs");
        std::fs::create_dir_all(pkg_root.join("docs")).expect("mkdir relpkgs/docs");
        std::fs::write(pkg_root.join("README.md"), "# pi\n").expect("write readme");
        std::fs::write(pkg_root.join("docs").join("extensions.md"), "#\n")
            .expect("write extensions.md");

        let handle = run_async(create_agent_session(SessionOptions {
            provider: Some("openai".to_string()),
            model: Some("gpt-4o".to_string()),
            api_key: Some("dummy-key".to_string()),
            working_directory: Some(sdk_cwd.path().to_path_buf()),
            no_session: true,
            // Deliberately relative: stabilization must anchor it to sdk_cwd.
            package_dir: Some(PathBuf::from("relpkgs")),
            ..SessionOptions::default()
        }))
        .expect("create session");
        let system_prompt = handle
            .session()
            .agent
            .system_prompt()
            .expect("default system prompt present")
            .to_string();
        assert!(system_prompt.contains("Pi documentation"));
        let advertised_readme = pkg_root.join("README.md");
        assert!(
            system_prompt.contains(&advertised_readme.display().to_string()),
            "prompt must advertise the session-root-resolved README: {system_prompt}"
        );
        // The prompt's marker paths must be real files reachable through the
        // same root the tools read from.
        assert!(advertised_readme.is_file());
        assert!(pkg_root.join("docs").join("extensions.md").is_file());
        assert!(system_prompt.contains("extensions (docs/extensions.md)"));
    }

    #[test]
    fn create_agent_session_respects_provider_model_and_clamps_thinking() {
        let tmp = tempdir().expect("tempdir");
        let options = SessionOptions {
            provider: Some("openai".to_string()),
            model: Some("gpt-4o".to_string()),
            api_key: Some("dummy-key".to_string()),
            thinking: Some(crate::model::ThinkingLevel::Low),
            working_directory: Some(tmp.path().to_path_buf()),
            no_session: true,
            ..SessionOptions::default()
        };

        let handle = run_async(create_agent_session(options)).expect("create session");
        let provider = handle.session().agent.provider();
        assert_eq!(provider.name(), "openai");
        assert_eq!(provider.model_id(), "gpt-4o");
        assert_eq!(
            handle.session().agent.stream_options().thinking_level,
            Some(crate::model::ThinkingLevel::Off)
        );
    }

    #[test]
    fn create_agent_session_no_session_keeps_ephemeral_state() {
        let tmp = tempdir().expect("tempdir");
        let options = hermetic_session_options(tmp.path());

        let handle = run_async(create_agent_session(options)).expect("create session");
        assert!(!handle.session().save_enabled());

        let path_is_none = run_async(async {
            let cx = crate::agent_cx::AgentCx::for_request();
            let guard = handle
                .session()
                .session
                .lock(cx.cx())
                .await
                .expect("lock session");
            guard.path.is_none()
        });
        assert!(path_is_none);
    }

    #[test]
    fn create_agent_session_uses_working_directory_for_new_session_header_and_path() {
        let _lock = current_dir_lock();
        let process_cwd = tempdir().expect("process cwd");
        let sdk_cwd = tempdir().expect("sdk cwd");
        let session_root = tempdir().expect("session root");
        let _guard = CurrentDirGuard::new(process_cwd.path());

        let handle = run_async(create_agent_session(SessionOptions {
            provider: Some("openai".to_string()),
            model: Some("gpt-4o".to_string()),
            api_key: Some("dummy-key".to_string()),
            working_directory: Some(sdk_cwd.path().to_path_buf()),
            no_session: false,
            session_dir: Some(session_root.path().to_path_buf()),
            ..SessionOptions::default()
        }))
        .expect("create session");

        let (header_cwd, path) = run_async(async {
            let cx = crate::agent_cx::AgentCx::for_request();
            let mut guard = handle
                .session()
                .session
                .lock(cx.cx())
                .await
                .expect("lock session");
            guard.save().await.expect("save sdk session");
            (
                guard.header.cwd.clone(),
                guard.path.clone().expect("saved session path"),
            )
        });

        let expected_dir = session_root
            .path()
            .join(crate::session::encode_cwd(sdk_cwd.path()));
        let process_dir = session_root
            .path()
            .join(crate::session::encode_cwd(process_cwd.path()));

        assert_eq!(header_cwd, sdk_cwd.path().display().to_string());
        assert_eq!(path.parent(), Some(expected_dir.as_path()));
        assert_ne!(path.parent(), Some(process_dir.as_path()));
    }

    #[test]
    fn create_agent_session_resolves_relative_session_dir_against_working_directory() {
        let _lock = current_dir_lock();
        let process_cwd = tempdir().expect("process cwd");
        let sdk_cwd = tempdir().expect("sdk cwd");
        let _guard = CurrentDirGuard::new(process_cwd.path());

        let handle = run_async(create_agent_session(SessionOptions {
            provider: Some("openai".to_string()),
            model: Some("gpt-4o".to_string()),
            api_key: Some("dummy-key".to_string()),
            working_directory: Some(sdk_cwd.path().to_path_buf()),
            no_session: false,
            session_dir: Some(PathBuf::from("sessions")),
            ..SessionOptions::default()
        }))
        .expect("create session");

        let path = run_async(async {
            let cx = crate::agent_cx::AgentCx::for_request();
            let mut guard = handle
                .session()
                .session
                .lock(cx.cx())
                .await
                .expect("lock session");
            guard.save().await.expect("save sdk session");
            guard.path.clone().expect("saved session path")
        });

        let expected_dir = sdk_cwd
            .path()
            .join("sessions")
            .join(crate::session::encode_cwd(sdk_cwd.path()));
        let process_dir = process_cwd
            .path()
            .join("sessions")
            .join(crate::session::encode_cwd(sdk_cwd.path()));

        assert_eq!(path.parent(), Some(expected_dir.as_path()));
        assert_ne!(path.parent(), Some(process_dir.as_path()));
    }

    #[test]
    fn create_agent_session_resolves_relative_session_path_against_working_directory() {
        let _lock = current_dir_lock();
        let process_cwd = tempdir().expect("process cwd");
        let sdk_cwd = tempdir().expect("sdk cwd");
        let _guard = CurrentDirGuard::new(process_cwd.path());

        let session_path = sdk_cwd.path().join("relative").join("existing.jsonl");
        std::fs::create_dir_all(session_path.parent().expect("session parent"))
            .expect("create session parent");
        let mut header = crate::session::SessionHeader::new();
        header.cwd = sdk_cwd.path().display().to_string();
        let header_json = serde_json::to_string(&header).expect("serialize session header");
        std::fs::write(&session_path, format!("{header_json}\n")).expect("write session");

        let handle = run_async(create_agent_session(SessionOptions {
            provider: Some("openai".to_string()),
            model: Some("gpt-4o".to_string()),
            api_key: Some("dummy-key".to_string()),
            working_directory: Some(sdk_cwd.path().to_path_buf()),
            no_session: false,
            session_path: Some(PathBuf::from("relative/existing.jsonl")),
            ..SessionOptions::default()
        }))
        .expect("create session");

        let opened_path = run_async(async {
            let cx = crate::agent_cx::AgentCx::for_request();
            let guard = handle
                .session()
                .session
                .lock(cx.cx())
                .await
                .expect("lock session");
            guard.path.clone().expect("opened session path")
        });

        assert_eq!(opened_path, session_path);
    }

    #[test]
    fn from_session_with_listeners_set_model_switches_provider_model() {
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
        let tools = crate::tools::ToolRegistry::new(&[], std::path::Path::new("."), None);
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

        let mut agent_session = AgentSession::new(
            agent,
            Arc::new(AsyncMutex::new(session)),
            false,
            ResolvedCompactionSettings::default(),
        );
        agent_session.set_model_registry(registry);
        agent_session.set_auth_storage(auth);

        let mut handle =
            AgentSessionHandle::from_session_with_listeners(agent_session, EventListeners::new());
        run_async(handle.set_model("openai", "gpt-4o")).expect("set model");
        let provider = handle.session().agent.provider();
        assert_eq!(provider.name(), "openai");
        assert_eq!(provider.model_id(), "gpt-4o");
    }

    #[test]
    fn create_agent_session_set_thinking_level_clamps_and_dedupes_history() {
        let tmp = tempdir().expect("tempdir");
        let options = SessionOptions {
            provider: Some("openai".to_string()),
            model: Some("gpt-4o".to_string()),
            api_key: Some("dummy-key".to_string()),
            working_directory: Some(tmp.path().to_path_buf()),
            no_session: true,
            ..SessionOptions::default()
        };

        let mut handle = run_async(create_agent_session(options)).expect("create session");
        run_async(handle.set_thinking_level(crate::model::ThinkingLevel::High))
            .expect("set thinking");
        run_async(handle.set_thinking_level(crate::model::ThinkingLevel::High))
            .expect("reapply thinking");

        assert_eq!(
            handle.session().agent.stream_options().thinking_level,
            Some(crate::model::ThinkingLevel::Off)
        );

        let thinking_changes = run_async(async {
            let cx = crate::agent_cx::AgentCx::for_request();
            let guard = handle
                .session()
                .session
                .lock(cx.cx())
                .await
                .expect("lock session");
            assert_eq!(guard.header.thinking_level.as_deref(), Some("off"));
            guard
                .entries_for_current_path()
                .iter()
                .filter(|entry| {
                    matches!(entry, crate::session::SessionEntry::ThinkingLevelChange(_))
                })
                .count()
        });
        assert_eq!(thinking_changes, 1);
    }

    #[test]
    fn cycle_thinking_level_walks_the_models_own_levels_and_wraps() {
        let tmp = tempdir().expect("tempdir");
        let options = SessionOptions {
            provider: Some("anthropic".to_string()),
            model: Some("claude-sonnet-4-6".to_string()),
            api_key: Some("dummy-key".to_string()),
            working_directory: Some(tmp.path().to_path_buf()),
            no_session: true,
            ..SessionOptions::default()
        };
        let mut handle = run_async(create_agent_session(options)).expect("create session");
        let levels = handle
            .session()
            .current_model_entry()
            .expect("registry resolves the fixture model")
            .available_thinking_levels();
        assert!(
            levels.len() > 1,
            "fixture must be a reasoning model, got {levels:?}"
        );

        let start = handle.thinking_level().unwrap_or_default();
        let start_index = levels
            .iter()
            .position(|level| *level == start)
            .expect("starting level is one the model offers");

        // The levels a full lap should visit, in order, starting one past the
        // current one and wrapping back around to it.
        let lap = levels
            .iter()
            .copied()
            .cycle()
            .skip(start_index + 1)
            .take(levels.len())
            .collect::<Vec<_>>();
        assert_eq!(lap.len(), levels.len());

        // Every step lands on the next level in the model's own list, the last
        // wraps to the first, and the runtime agrees each time.
        for (step, expected) in lap.into_iter().enumerate() {
            let reported = run_async(handle.cycle_thinking_level()).expect("cycle");
            assert_eq!(reported, Some(expected), "step {step}");
            assert_eq!(handle.thinking_level(), Some(expected), "step {step}");
        }
        assert_eq!(
            handle.thinking_level(),
            Some(start),
            "a full lap must return to where it started"
        );
    }

    #[test]
    fn cycle_thinking_level_reports_nothing_to_cycle_rather_than_moving() {
        // gpt-4o does not reason, so `Off` is the only level it offers. The
        // caller has to be able to tell that apart from a successful cycle —
        // the UI prints "does not support thinking" on `None` — so this must
        // not silently no-op and report a level.
        let tmp = tempdir().expect("tempdir");
        let options = SessionOptions {
            provider: Some("openai".to_string()),
            model: Some("gpt-4o".to_string()),
            api_key: Some("dummy-key".to_string()),
            working_directory: Some(tmp.path().to_path_buf()),
            no_session: true,
            ..SessionOptions::default()
        };
        let mut handle = run_async(create_agent_session(options)).expect("create session");

        assert_eq!(
            run_async(handle.cycle_thinking_level()).expect("cycle"),
            None
        );
        assert_eq!(
            handle.session().agent.stream_options().thinking_level,
            Some(crate::model::ThinkingLevel::Off),
            "a model with nothing to cycle must be left where it was"
        );
    }

    #[test]
    fn sdk_stream_options_enable_prompt_caching_by_default() {
        let config = crate::config::Config::default();
        let session = crate::session::Session::in_memory();
        let selection = app::ModelSelection {
            model_entry: ModelEntry {
                model: Model {
                    id: "plain-model".to_string(),
                    name: "Plain Model".to_string(),
                    api: "anthropic-messages".to_string(),
                    provider: "anthropic".to_string(),
                    base_url: "https://api.anthropic.com/v1/messages".to_string(),
                    reasoning: false,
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
                auth_header: false,
                compat: None,
                oauth_config: None,
            },
            thinking_level: crate::model::ThinkingLevel::Off,
            scoped_models: Vec::new(),
            fallback_message: None,
        };

        let options = build_stream_options_with_optional_key(&config, None, &selection, &session);

        // SDK embedders must get the same prompt-caching default as the CLI
        // path (`app::build_stream_options`); the assertion tracks the pure
        // env resolver so it stays correct if PI_CACHE_RETENTION is set in
        // the environment running the tests.
        assert_eq!(
            options.cache_retention,
            app::cache_retention_from_env(std::env::var("PI_CACHE_RETENTION").ok().as_deref())
        );
        if std::env::var("PI_CACHE_RETENTION").is_err() {
            assert_eq!(
                options.cache_retention,
                crate::provider::CacheRetention::Short
            );
        }
    }

    #[test]
    fn from_session_with_listeners_set_thinking_level_uses_session_header_target() {
        let dir = tempdir().expect("tempdir");
        let auth_path = dir.path().join("auth.json");
        let auth = crate::auth::AuthStorage::load(auth_path).expect("load auth");
        let mut registry = ModelRegistry::load(&auth, None);
        registry.merge_entries(vec![ModelEntry {
            model: Model {
                id: "plain-model".to_string(),
                name: "Plain Model".to_string(),
                api: "openai-completions".to_string(),
                provider: "acme".to_string(),
                base_url: "https://example.invalid/v1".to_string(),
                reasoning: false,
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
            auth_header: false,
            compat: None,
            oauth_config: None,
        }]);
        let entry = registry
            .find("anthropic", "claude-sonnet-4-5")
            .expect("anthropic model in registry");
        let provider = providers::create_provider(&entry, None).expect("create anthropic provider");
        let tools = crate::tools::ToolRegistry::new(&[], std::path::Path::new("."), None);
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
        session.header.provider = Some("acme".to_string());
        session.header.model_id = Some("plain-model".to_string());

        let mut agent_session = AgentSession::new(
            agent,
            Arc::new(AsyncMutex::new(session)),
            false,
            ResolvedCompactionSettings::default(),
        );
        agent_session.set_model_registry(registry);

        let mut handle =
            AgentSessionHandle::from_session_with_listeners(agent_session, EventListeners::new());
        run_async(handle.set_thinking_level(crate::model::ThinkingLevel::High))
            .expect("set thinking");

        assert_eq!(
            handle.session().agent.stream_options().thinking_level,
            Some(crate::model::ThinkingLevel::Off)
        );
        assert_eq!(handle.model().0, "anthropic");
        assert_eq!(handle.model().1, "claude-sonnet-4-5");
    }

    #[test]
    fn a_rebuilt_session_keeps_the_hosts_undo_history() {
        // FTUI rebuilds the handle on /new, /resume, /reload and /fork from
        // one template; a fresh recorder per handle dropped every undo unit.
        let tmp = tempdir().expect("tempdir");
        let options = SessionOptions {
            mutation_recorder: Some(Arc::default()),
            ..hermetic_session_options(tmp.path())
        };
        let shared = options.mutation_recorder.clone().expect("recorder");
        for _ in 0..2 {
            let handle = run_async(create_agent_session(options.clone())).expect("create session");
            let recorder = handle
                .session()
                .agent
                .mutation_recorder()
                .expect("recorder");
            assert!(Arc::ptr_eq(&recorder, &shared)); // ubs:ignore[rust.panic.assert-macros] -- pointer identity is a bool
        }
        let handle = run_async(create_agent_session(hermetic_session_options(tmp.path())))
            .expect("create session");
        let own = handle
            .session()
            .agent
            .mutation_recorder()
            .expect("recorder");
        assert!(!Arc::ptr_eq(&own, &shared)); // ubs:ignore[rust.panic.assert-macros] -- pointer identity is a bool
    }

    #[test]
    fn compact_without_history_is_noop() {
        let tmp = tempdir().expect("tempdir");
        let options = hermetic_session_options(tmp.path());

        let mut handle = run_async(create_agent_session(options)).expect("create session");
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_for_callback = Arc::clone(&events);
        let changed = run_async(handle.compact(None, move |event| {
            events_for_callback
                .lock()
                .expect("compact callback lock")
                .push(event);
        }))
        .expect("compact");
        assert!(!changed, "an empty session reports no change"); // ubs:ignore[rust.panic.assert-macros] -- boolean result; assert_eq! on a bool fails clippy

        let events = events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(events.len(), 2);
        assert!(matches!(
            events[0],
            AgentEvent::ManualCompactionStart { mode: None }
        ));
        assert!(matches!(
            events[1],
            AgentEvent::ManualCompactionEnd {
                result: None,
                aborted: false,
                skipped: Some(true),
                ..
            }
        ));
    }

    /// `/compact <focus>`: the focus text reaches the summary request.
    #[test]
    fn compact_instructions_reach_the_summary_request() {
        run_async(async {
            let requests = Arc::new(Mutex::new(Vec::new()));
            let provider = Arc::new(RewindPrivacyProvider {
                requests: Arc::clone(&requests),
            });
            let mut stored = Session::in_memory();
            for i in 0..3 {
                stored.append_message(crate::session::SessionMessage::User {
                    content: UserContent::Text(format!("question {i} ").repeat(100)),
                    timestamp: Some(i),
                });
                stored.append_message(crate::session::SessionMessage::Assistant {
                    message: AssistantMessage {
                        content: vec![ContentBlock::Text(TextContent::new(format!("answer {i}")))],
                        stop_reason: StopReason::Stop,
                        ..AssistantMessage::default()
                    },
                });
            }
            let mut agent = Agent::new(
                provider,
                ToolRegistry::new(&[], Path::new("."), None),
                AgentConfig::default(),
            );
            agent.replace_messages(stored.to_messages_for_current_path());
            let mut handle = AgentSessionHandle::from_session_with_listeners(
                AgentSession::new(
                    agent,
                    Arc::new(AsyncMutex::new(stored)),
                    false,
                    ResolvedCompactionSettings {
                        keep_recent_tokens: 1,
                        ..ResolvedCompactionSettings::default()
                    },
                ),
                EventListeners::new(),
            );

            let subscribed = Arc::new(Mutex::new(Vec::new()));
            let subscriber = Arc::clone(&subscribed);
            handle.subscribe(move |event| {
                subscriber
                    .lock()
                    .unwrap()
                    .push(serde_json::to_value(event).unwrap());
            });
            let callbacks = Arc::new(Mutex::new(Vec::new()));
            let callback = Arc::clone(&callbacks);
            let changed = handle
                .compact(Some("keep the retry-count decision"), move |event| {
                    callback
                        .lock()
                        .unwrap()
                        .push(serde_json::to_value(event).unwrap());
                })
                .await
                .expect("compact");
            assert!(changed, "the history compacts"); // ubs:ignore[rust.panic.assert-macros] -- boolean result
            let events = callbacks.lock().unwrap();
            assert_eq!(*events, *subscribed.lock().unwrap());
            assert_eq!(events.len(), 2, "one pair reaches both SDK consumers");
            assert_eq!(events[0]["type"], "manual_compaction_start");
            assert_eq!(events[1]["type"], "manual_compaction_end");
            assert_eq!(events[1]["aborted"], false);
            assert!(events[1]["result"]["summary"].is_string());
            assert!(events[1].get("skipped").is_none());
            assert!(events[1].get("errorMessage").is_none());
            drop(events);
            let sent = requests.lock().expect("requests").clone();
            assert!(
                sent.iter()
                    .any(|request| request
                        .contains("Additional focus: keep the retry-count decision")),
                "{sent:?}"
            );
        });
    }

    fn cancellable_compaction_handle() -> AgentSessionHandle {
        let mut stored = Session::in_memory();
        for i in 0..3 {
            stored.append_message(crate::session::SessionMessage::User {
                content: UserContent::Text(format!("question {i} ").repeat(100)),
                timestamp: Some(i),
            });
            stored.append_message(crate::session::SessionMessage::Assistant {
                message: AssistantMessage {
                    content: vec![ContentBlock::Text(TextContent::new(format!("answer {i}")))],
                    stop_reason: StopReason::Stop,
                    ..AssistantMessage::default()
                },
            });
        }
        let mut agent = Agent::new(
            Arc::new(RewindPrivacyProvider {
                requests: Arc::new(Mutex::new(Vec::new())),
            }),
            ToolRegistry::new(&[], Path::new("."), None),
            AgentConfig::default(),
        );
        agent.replace_messages(stored.to_messages_for_current_path());
        AgentSessionHandle::from_session_with_listeners(
            AgentSession::new(
                agent,
                Arc::new(AsyncMutex::new(stored)),
                false,
                ResolvedCompactionSettings {
                    enabled: false,
                    keep_recent_tokens: 1,
                    ..ResolvedCompactionSettings::default()
                },
            ),
            EventListeners::new(),
        )
    }

    #[test]
    fn manual_compaction_abort_cancels_admission_and_summary_without_changing_history() {
        for phase in ["before", "session_lock", "summary"] {
            run_async(async {
                let mut handle = cancellable_compaction_handle();
                let store = handle.session_store();
                let before = SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap();
                let before_agent = serde_json::to_value(handle.session.agent.messages()).unwrap();
                let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let actions = handle.session.session_action_admission_gate();
                handle
                    .session
                    .agent
                    .set_provider(Arc::new(RewindCallbackProvider {
                        delegate: RewindPrivacyProvider {
                            requests: Arc::new(Mutex::new(Vec::new())),
                        },
                        store: Arc::clone(&store),
                        actions,
                        action: RewindCallbackAction::Pending,
                        after_callback: Arc::new(Mutex::new(None)),
                        calls: Arc::clone(&calls),
                    }));
                let (abort, signal) = AbortHandle::new();
                if phase == "before" {
                    abort.abort();
                }
                let held = (phase == "session_lock").then(|| store.try_lock().unwrap());
                let events = Arc::new(Mutex::new(Vec::new()));
                let output = Arc::clone(&events);
                let mut compact = Box::pin(handle.compact_with_abort(None, signal, move |event| {
                    output
                        .lock()
                        .unwrap()
                        .push(serde_json::to_value(event).unwrap());
                }));
                if phase != "before" {
                    assert!(futures::poll!(compact.as_mut()).is_pending(), "{phase}");
                    assert_eq!(
                        calls.load(Ordering::SeqCst),
                        usize::from(phase == "summary")
                    );
                    abort.abort();
                }
                assert!(matches!(compact.await, Err(Error::Aborted)), "{phase}");
                drop(held);
                assert_eq!(
                    calls.load(Ordering::SeqCst),
                    usize::from(phase == "summary")
                );
                assert_eq!(
                    SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap(),
                    before
                );
                assert_eq!(
                    serde_json::to_value(handle.session.agent.messages()).unwrap(),
                    before_agent
                );
                assert!(handle.session.ensure_provider_reentry_allowed().is_ok());
                let events = events.lock().unwrap();
                assert_eq!(
                    events.len(),
                    2,
                    "one completed manual progress pair: {phase}"
                );
                assert_eq!(events[0]["type"], "manual_compaction_start");
                assert_eq!(events[1]["type"], "manual_compaction_end");
                assert_eq!(events[1]["aborted"], true);
                assert!(events[1]["result"].is_null());
            });
        }
    }

    #[test]
    fn manual_compaction_refuses_source_changed_during_generation() {
        for action in [RewindCallbackAction::Append, RewindCallbackAction::Header] {
            run_async(async {
                let mut handle = cancellable_compaction_handle();
                let store = handle.session_store();
                let before_agent = serde_json::to_value(handle.session.agent.messages()).unwrap();
                let after_callback = Arc::new(Mutex::new(None));
                let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let actions = handle.session.session_action_admission_gate();
                handle
                    .session
                    .agent
                    .set_provider(Arc::new(RewindCallbackProvider {
                        delegate: RewindPrivacyProvider {
                            requests: Arc::new(Mutex::new(Vec::new())),
                        },
                        store: Arc::clone(&store),
                        actions,
                        action,
                        after_callback: Arc::clone(&after_callback),
                        calls: Arc::clone(&calls),
                    }));
                let (_, signal) = AbortHandle::new();
                let error = handle
                    .compact_with_abort(None, signal, |_| {})
                    .await
                    .unwrap_err();
                assert!(
                    error.to_string().contains("Compaction source changed"),
                    "{error}"
                );
                assert_eq!(calls.load(Ordering::SeqCst), 1);
                let live = SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap();
                assert_eq!(after_callback.lock().unwrap().as_ref(), Some(&live));
                assert_eq!(
                    serde_json::to_value(handle.session.agent.messages()).unwrap(),
                    before_agent
                );
                assert!(handle.session.ensure_provider_reentry_allowed().is_ok());
            });
        }
    }

    #[test]
    fn cancellable_shake_honors_abort_and_ignores_disabled_automatic_compaction() {
        run_async(async {
            let mut handle = cancellable_compaction_handle();
            let store = handle.session_store();
            let before = SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap();
            let (abort, signal) = AbortHandle::new();
            abort.abort();
            assert!(matches!(
                handle.shake_with_abort(signal, |_| {}).await,
                Err(Error::Aborted)
            ));
            assert_eq!(
                SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap(),
                before
            );
            let (_, signal) = AbortHandle::new();
            assert!(
                handle
                    .shake_with_abort(signal, |_| {})
                    .await
                    .expect("shake")
            );
            assert!(store.try_lock().unwrap().entries.iter().any(|entry| {
                matches!(entry, crate::session::SessionEntry::Compaction(compaction)
                    if compaction.details.as_ref().is_some_and(|details| details["mode"] == "shake"))
            }));
        });
    }

    #[test]
    fn native_handoff_fans_out_events_and_refreshes_live_history_after_installation() {
        run_async(async {
            let requests = Arc::new(Mutex::new(Vec::new()));
            let provider = Arc::new(RewindPrivacyProvider {
                requests: Arc::clone(&requests),
            });
            let mut stored = Session::in_memory();
            stored.append_message(crate::session::SessionMessage::User {
                content: UserContent::Text("older authored context ".repeat(100)),
                timestamp: Some(1),
            });
            stored.append_message(crate::session::SessionMessage::Assistant {
                message: AssistantMessage {
                    content: vec![ContentBlock::Text(TextContent::new("older answer"))],
                    stop_reason: StopReason::Stop,
                    ..AssistantMessage::default()
                },
            });
            stored.append_message(crate::session::SessionMessage::User {
                content: UserContent::Blocks(vec![
                    ContentBlock::Text(TextContent::new("keep this current request")),
                    ContentBlock::Image(ImageContent {
                        data: "aW1hZ2U=".to_string(),
                        mime_type: "image/png".to_string(),
                    }),
                ]),
                timestamp: Some(2),
            });
            let session_id = stored.header.id.clone();
            let before = serde_json::to_value(stored.to_messages_for_current_path()).unwrap();
            let mut agent = Agent::new(
                provider,
                ToolRegistry::new(&[], Path::new("."), None),
                AgentConfig::default(),
            );
            agent.replace_messages(stored.to_messages_for_current_path());
            let mut handle = AgentSessionHandle::from_session_with_listeners(
                AgentSession::new(
                    agent,
                    Arc::new(AsyncMutex::new(stored)),
                    false,
                    ResolvedCompactionSettings {
                        enabled: false,
                        keep_recent_tokens: 1,
                        ..ResolvedCompactionSettings::default()
                    },
                ),
                EventListeners::new(),
            );
            let subscriber_events = Arc::new(Mutex::new(Vec::new()));
            let subscriber = Arc::clone(&subscriber_events);
            handle.subscribe(move |event| {
                subscriber
                    .lock()
                    .unwrap()
                    .push(serde_json::to_value(event).unwrap());
            });

            let (cancelled, cancelled_signal) = AbortHandle::new();
            cancelled.abort();
            assert!(matches!(
                handle.handoff("", &cancelled_signal, |_| {}).await,
                Err(Error::Aborted)
            ));
            assert!(requests.lock().unwrap().is_empty());
            assert_eq!(
                serde_json::to_value(handle.session.agent.messages()).unwrap(),
                before,
            );

            let (_, signal) = AbortHandle::new();
            let callback_events = Arc::new(Mutex::new(Vec::new()));
            let callback = Arc::clone(&callback_events);
            handle
                .handoff("keep the native attachment", &signal, move |event| {
                    callback
                        .lock()
                        .unwrap()
                        .push(serde_json::to_value(event).unwrap());
                })
                .await
                .expect("manual handoff ignores disabled automatic compaction");
            let cx = crate::agent_cx::AgentCx::for_request();
            let stored = handle.session.session.lock(cx.cx()).await.unwrap();
            assert_eq!(stored.header.id, session_id);
            let projected = stored.to_messages_for_current_path();
            assert_eq!(
                serde_json::to_value(handle.session.agent.messages()).unwrap(),
                serde_json::to_value(&projected).unwrap(),
            );
            assert_eq!(serde_json::to_value(projected.last()).unwrap(), before[2]);
            let observed = subscriber_events.lock().unwrap();
            assert_eq!(*observed, *callback_events.lock().unwrap());
            assert_eq!(observed.len(), 2);
            assert_eq!(observed[0]["type"], "auto_compaction_start");
            assert_eq!(observed[0]["reason"], "handoff");
            assert_eq!(observed[1]["result"]["details"]["mode"], "handoff");
            assert_eq!(requests.lock().unwrap().len(), 1);
        });
    }

    #[test]
    fn resolve_path_for_cwd_uses_cwd_for_relative_paths() {
        let cwd = Path::new("/tmp/pi-sdk-cwd");
        assert_eq!(
            resolve_path_for_cwd(Path::new("relative/file.txt"), cwd),
            PathBuf::from("/tmp/pi-sdk-cwd/relative/file.txt")
        );
        assert_eq!(
            resolve_path_for_cwd(Path::new("/etc/hosts"), cwd),
            PathBuf::from("/etc/hosts")
        );
    }

    // =====================================================================
    // EventListeners tests
    // =====================================================================

    #[test]
    fn event_listeners_subscribe_and_notify() {
        let listeners = EventListeners::new();
        let received = Arc::new(Mutex::new(Vec::new()));

        let recv_clone = Arc::clone(&received);
        let id = listeners.subscribe(Arc::new(move |event| {
            recv_clone
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(event);
        }));

        let event = AgentEvent::AgentStart {
            session_id: "test-123".into(),
        };
        listeners.notify(&event);

        let events = received
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(events.len(), 1);

        // Verify unsubscribe
        drop(events);
        assert!(listeners.unsubscribe(id));
        listeners.notify(&AgentEvent::AgentStart {
            session_id: "test-456".into(),
        });
        assert_eq!(
            received
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len(),
            1
        );
    }

    #[test]
    fn event_listeners_unsubscribe_nonexistent_returns_false() {
        let listeners = EventListeners::new();
        assert!(!listeners.unsubscribe(SubscriptionId(999)));
    }

    #[test]
    fn event_listeners_multiple_subscribers() {
        let listeners = EventListeners::new();
        let count_a = Arc::new(Mutex::new(0u32));
        let count_b = Arc::new(Mutex::new(0u32));

        let ca = Arc::clone(&count_a);
        listeners.subscribe(Arc::new(move |_| {
            *ca.lock().unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
        }));

        let cb = Arc::clone(&count_b);
        listeners.subscribe(Arc::new(move |_| {
            *cb.lock().unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
        }));

        listeners.notify(&AgentEvent::AgentStart {
            session_id: "s".into(),
        });

        assert_eq!(
            *count_a
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            1
        );
        assert_eq!(
            *count_b
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            1
        );
    }

    #[test]
    fn event_listeners_tool_hooks_fire() {
        let listeners = EventListeners::new();
        let starts = Arc::new(Mutex::new(Vec::new()));
        let ends = Arc::new(Mutex::new(Vec::new()));

        let s = Arc::clone(&starts);
        let mut listeners = listeners;
        listeners.on_tool_start = Some(Arc::new(move |name, args| {
            s.lock()
                .expect("lock")
                .push((name.to_string(), args.clone()));
        }));

        let e = Arc::clone(&ends);
        listeners.on_tool_end = Some(Arc::new(move |name, _output, is_error| {
            e.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push((name.to_string(), is_error));
        }));

        let args = serde_json::json!({"path": "/foo"});
        listeners.notify_tool_start("bash", &args);
        let output = ToolOutput {
            content: vec![ContentBlock::Text(TextContent::new("ok"))],
            details: None,
            is_error: false,
        };
        listeners.notify_tool_end("bash", &output, false);

        {
            let s = starts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(s.len(), 1);
            assert_eq!(s[0].0, "bash");
            drop(s);
        }

        {
            let e = ends
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(e.len(), 1);
            assert_eq!(e[0].0, "bash");
            assert!(!e[0].1);
            drop(e);
        }
    }

    #[test]
    fn event_listeners_stream_event_hook_fires() {
        let mut listeners = EventListeners::new();
        let received = Arc::new(Mutex::new(Vec::new()));

        let r = Arc::clone(&received);
        listeners.on_stream_event = Some(Arc::new(move |ev| {
            r.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(format!("{ev:?}"));
        }));

        let event = StreamEvent::TextDelta {
            content_index: 0,
            delta: "hello".to_string(),
        };
        listeners.notify_stream_event(&event);

        assert_eq!(
            received
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len(),
            1
        );
    }

    #[test]
    fn session_options_on_event_wired_into_listeners() {
        let received = Arc::new(Mutex::new(Vec::new()));
        let r = Arc::clone(&received);
        let tmp = tempdir().expect("tempdir");

        let options = SessionOptions {
            on_event: Some(Arc::new(move |event| {
                r.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(format!("{event:?}"));
            })),
            ..hermetic_session_options(tmp.path())
        };

        let handle = run_async(create_agent_session(options)).expect("create session");
        // Verify the listener was registered
        let count = handle
            .listeners()
            .subscribers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        assert_eq!(
            count, 1,
            "on_event from SessionOptions should register one subscriber"
        );
    }

    #[test]
    fn subscribe_unsubscribe_on_handle() {
        let tmp = tempdir().expect("tempdir");
        let options = hermetic_session_options(tmp.path());

        let handle = run_async(create_agent_session(options)).expect("create session");
        let id = handle.subscribe(|_event| {});
        assert_eq!(
            handle
                .listeners()
                .subscribers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len(),
            1
        );

        assert!(handle.unsubscribe(id));
        assert_eq!(
            handle
                .listeners()
                .subscribers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len(),
            0
        );

        // Double unsubscribe returns false
        assert!(!handle.unsubscribe(id));
    }

    #[test]
    fn stream_event_from_assistant_message_event_converts_text_delta() {
        use crate::model::AssistantMessageEvent as AME;

        let partial = Arc::new(AssistantMessage {
            content: Vec::new(),
            api: String::new(),
            provider: String::new(),
            model: String::new(),
            usage: Usage::default(),
            stop_reason: StopReason::Stop,
            stop_details: None,
            error_message: None,
            timestamp: 0,
        });
        let ame = AME::TextDelta {
            content_index: 2,
            delta: "chunk".to_string(),
            partial,
        };
        let result = stream_event_from_assistant_message_event(&ame);
        assert!(result.is_some());
        match result.unwrap() {
            StreamEvent::TextDelta {
                content_index,
                delta,
            } => {
                assert_eq!(content_index, 2);
                assert_eq!(delta, "chunk");
            }
            other => unreachable!("expected TextDelta, got {other:?}"),
        }
    }

    #[test]
    fn stream_event_from_assistant_message_event_start_returns_none() {
        use crate::model::AssistantMessageEvent as AME;

        let partial = Arc::new(AssistantMessage {
            content: Vec::new(),
            api: String::new(),
            provider: String::new(),
            model: String::new(),
            usage: Usage::default(),
            stop_reason: StopReason::Stop,
            stop_details: None,
            error_message: None,
            timestamp: 0,
        });
        let ame = AME::Start { partial };
        assert!(stream_event_from_assistant_message_event(&ame).is_none());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn stream_projection_preserves_native_indexed_events_without_retaining_partials() {
        let mut projection = StreamEventProjection::default();
        let mut message = AssistantMessage {
            api: "test-api".to_string(),
            provider: "test-provider".to_string(),
            model: "test-model".to_string(),
            timestamp: 42,
            ..AssistantMessage::default()
        };
        assert!(
            projection
                .project(&AssistantMessageEvent::Start {
                    partial: Arc::new(message.clone()),
                })
                .is_none()
        );
        let mut events = Vec::new();
        let mut emit = |update: StreamUpdate, message: &AssistantMessage| {
            let partial = Arc::new(message.clone());
            let event = update.into_assistant_event(Arc::clone(&partial));
            let projected = projection.project(&event).expect("indexed event");
            assert!(
                !matches!(projected, StreamEvent::Snapshot { .. }),
                "ordinary native updates must retain their raw variants"
            );
            assert_eq!(
                Arc::strong_count(&partial),
                2,
                "projection must not force the agent to copy its next partial"
            );
            events.push(projected);
        };

        message
            .content
            .push(ContentBlock::Text(TextContent::new("")));
        emit(StreamUpdate::TextStart { content_index: 0 }, &message);
        message.content[0] = ContentBlock::Text(TextContent::new("visible"));
        emit(
            StreamUpdate::TextDelta {
                content_index: 0,
                delta: "visible".to_string(),
            },
            &message,
        );
        emit(
            StreamUpdate::TextEnd {
                content_index: 0,
                content: "visible".to_string(),
            },
            &message,
        );
        message
            .content
            .push(ContentBlock::Thinking(ThinkingContent {
                thinking: String::new(),
                thinking_signature: None,
            }));
        emit(StreamUpdate::ThinkingStart { content_index: 1 }, &message);
        message.content[1] = ContentBlock::Thinking(ThinkingContent {
            thinking: "reason".to_string(),
            thinking_signature: None,
        });
        emit(
            StreamUpdate::ThinkingDelta {
                content_index: 1,
                delta: "reason".to_string(),
            },
            &message,
        );
        emit(
            StreamUpdate::ThinkingEnd {
                content_index: 1,
                content: "reason".to_string(),
            },
            &message,
        );
        let mut tool_call = ToolCall {
            id: "call-native".to_string(),
            name: "read".to_string(),
            arguments: Value::Null,
            thought_signature: None,
        };
        message
            .content
            .push(ContentBlock::ToolCall(tool_call.clone()));
        emit(StreamUpdate::ToolCallStart { content_index: 2 }, &message);
        tool_call.arguments = serde_json::json!({"path": "src"});
        message.content[2] = ContentBlock::ToolCall(tool_call.clone());
        emit(
            StreamUpdate::ToolCallDelta {
                content_index: 2,
                delta: r#"{"path":"src"#.to_string(),
            },
            &message,
        );
        tool_call.arguments = serde_json::json!({"path": "src/main.rs"});
        message.content[2] = ContentBlock::ToolCall(tool_call.clone());
        emit(
            StreamUpdate::ToolCallDelta {
                content_index: 2,
                delta: r#"/main.rs"}"#.to_string(),
            },
            &message,
        );
        tool_call.thought_signature = Some("tool-signature".to_string());
        message.content[2] = ContentBlock::ToolCall(tool_call.clone());
        emit(
            StreamUpdate::ToolCallEnd {
                content_index: 2,
                tool_call: tool_call.clone(),
            },
            &message,
        );

        assert_eq!(events.len(), 10);
        assert!(matches!(
            events[0],
            StreamEvent::TextStart { content_index: 0 }
        ));
        assert!(matches!(&events[1], StreamEvent::TextDelta { delta, .. } if delta == "visible"));
        assert!(matches!(&events[2], StreamEvent::TextEnd { content, .. } if content == "visible"));
        assert!(matches!(
            events[3],
            StreamEvent::ThinkingStart { content_index: 1 }
        ));
        assert!(
            matches!(&events[4], StreamEvent::ThinkingDelta { delta, .. } if delta == "reason")
        );
        assert!(
            matches!(&events[5], StreamEvent::ThinkingEnd { content, .. } if content == "reason")
        );
        assert!(
            matches!(&events[6], StreamEvent::ToolCallStart { id, name, .. }
                if id == "call-native" && name == "read")
        );
        assert!(
            matches!(&events[7], StreamEvent::ToolCallDelta { delta, .. }
                if delta == r#"{"path":"src"#)
        );
        assert!(
            matches!(&events[8], StreamEvent::ToolCallDelta { delta, .. }
                if delta == r#"/main.rs"}"#)
        );
        assert!(
            matches!(&events[9], StreamEvent::ToolCallEnd { tool_call: actual, .. }
                if actual == &tool_call)
        );
    }

    #[test]
    fn stream_projection_does_not_treat_hidden_start_content_as_delivered() {
        let mut projection = StreamEventProjection::default();
        let mut message = AssistantMessage {
            content: vec![ContentBlock::Text(TextContent::new("seeded "))],
            ..AssistantMessage::default()
        };
        assert!(
            projection
                .project(&AssistantMessageEvent::Start {
                    partial: Arc::new(message.clone()),
                })
                .is_none()
        );
        message.content[0] = ContentBlock::Text(TextContent::new("seeded tail"));
        let partial = Arc::new(message);
        let event = StreamUpdate::TextDelta {
            content_index: 0,
            delta: "tail".to_string(),
        }
        .into_assistant_event(Arc::clone(&partial));
        assert!(matches!(
            projection.project(&event),
            Some(StreamEvent::Snapshot {
                partial: actual,
                update: StreamUpdate::TextDelta { content_index: 0, delta },
            }) if Arc::ptr_eq(&actual, &partial) && delta == "tail"
        ));
    }

    #[test]
    fn stream_projection_preserves_first_delta_metadata_without_start() {
        let mut projection = StreamEventProjection::default();
        let partial = Arc::new(AssistantMessage {
            content: vec![ContentBlock::Text(TextContent::new("x"))],
            provider: "snapshot-provider".to_string(),
            usage: Usage {
                input: 29,
                output: 1,
                ..Usage::default()
            },
            ..AssistantMessage::default()
        });
        let event = StreamUpdate::TextDelta {
            content_index: 0,
            delta: "x".to_string(),
        }
        .into_assistant_event(Arc::clone(&partial));
        assert!(matches!(
            projection.project(&event),
            Some(StreamEvent::Snapshot {
                partial: actual,
                update: StreamUpdate::TextDelta { content_index: 0, delta },
            }) if Arc::ptr_eq(&actual, &partial) && delta == "x"
        ));
    }

    #[test]
    fn stream_projection_keeps_native_deltas_raw_after_start_metadata_refresh() {
        let mut projection = StreamEventProjection::default();
        let mut message = AssistantMessage::default();
        assert!(
            projection
                .project(&AssistantMessageEvent::Start {
                    partial: Arc::new(message.clone()),
                })
                .is_none()
        );
        message
            .content
            .push(ContentBlock::Text(TextContent::new("first")));
        let first = StreamUpdate::TextDelta {
            content_index: 0,
            delta: "first".to_string(),
        }
        .into_assistant_event(Arc::new(message.clone()));
        assert!(matches!(
            projection.project(&first),
            Some(StreamEvent::TextDelta { .. })
        ));
        message.usage.input = 23;
        assert!(
            projection
                .project(&AssistantMessageEvent::Start {
                    partial: Arc::new(message.clone()),
                })
                .is_none()
        );
        message.content[0] = ContentBlock::Text(TextContent::new("first-next"));
        let next = StreamUpdate::TextDelta {
            content_index: 0,
            delta: "-next".to_string(),
        }
        .into_assistant_event(Arc::new(message));
        assert!(matches!(
            projection.project(&next),
            Some(StreamEvent::TextDelta { delta, .. }) if delta == "-next"
        ));
    }

    #[test]
    fn stream_projection_preserves_changes_outside_the_indexed_delta() {
        for changed_field in ["usage", "signature", "other-block"] {
            let mut projection = StreamEventProjection::default();
            assert!(
                projection
                    .project(&AssistantMessageEvent::Start {
                        partial: Arc::new(AssistantMessage::default()),
                    })
                    .is_none()
            );
            let mut message = AssistantMessage {
                content: vec![ContentBlock::Text(TextContent::new("first"))],
                ..AssistantMessage::default()
            };
            let first = StreamUpdate::TextEnd {
                content_index: 0,
                content: "first".to_string(),
            }
            .into_assistant_event(Arc::new(message.clone()));
            assert!(matches!(
                projection.project(&first),
                Some(StreamEvent::TextEnd { .. })
            ));
            message
                .content
                .push(ContentBlock::Text(TextContent::new("second")));
            let second = StreamUpdate::TextEnd {
                content_index: 1,
                content: "second".to_string(),
            }
            .into_assistant_event(Arc::new(message.clone()));
            assert!(matches!(
                projection.project(&second),
                Some(StreamEvent::TextEnd { .. })
            ));
            message.content[1] = ContentBlock::Text(TextContent::new("second-tail"));
            match changed_field {
                "usage" => message.usage.output = 17,
                "signature" => {
                    message.content[1] = ContentBlock::Text(TextContent {
                        text: "second-tail".to_string(),
                        text_signature: Some("signed".to_string()),
                    });
                }
                "other-block" => {
                    message.content[0] = ContentBlock::Text(TextContent::new("revised"));
                }
                _ => unreachable!(),
            }
            let partial = Arc::new(message);
            let update = StreamUpdate::TextDelta {
                content_index: 1,
                delta: "-tail".to_string(),
            }
            .into_assistant_event(Arc::clone(&partial));
            match projection.project(&update).expect("project delta") {
                StreamEvent::Snapshot {
                    partial: actual,
                    update:
                        StreamUpdate::TextDelta {
                            content_index,
                            delta,
                        },
                } => {
                    assert!(Arc::ptr_eq(&actual, &partial), "{changed_field}");
                    assert_eq!(content_index, 1);
                    assert_eq!(delta, "-tail");
                }
                other => panic!("{changed_field} was lost in {other:?}"),
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn typed_stream_hook_preserves_sparse_snapshots_resets_and_forwards_one_terminal() {
        let (mut handle, _) = flaky_handle(0);
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&events);
        handle.listeners.on_stream_event = Some(Arc::new(move |event| {
            captured.lock().unwrap().push(event.clone());
        }));
        let callback = handle.make_combined_callback(|_| {});
        let seed = Arc::new(AssistantMessage {
            content: vec![
                ContentBlock::Text(TextContent::new("seeded text")),
                ContentBlock::Thinking(ThinkingContent {
                    thinking: "seeded reasoning".to_string(),
                    thinking_signature: Some("reasoning-signature".to_string()),
                }),
            ],
            usage: Usage {
                input: 13,
                ..Usage::default()
            },
            ..AssistantMessage::default()
        });
        callback(AgentEvent::MessageStart {
            message: Message::Assistant(Arc::clone(&seed)),
        });
        callback(AgentEvent::MessageUpdate {
            message: Message::Assistant(Arc::clone(&seed)),
            assistant_message_event: AssistantMessageEvent::Start {
                partial: Arc::clone(&seed),
            },
        });
        let mut sparse = (*seed).clone();
        sparse.content.push(ContentBlock::Text(TextContent {
            text: "unseen prefix plus tail".to_string(),
            text_signature: Some("text-signature".to_string()),
        }));
        let sparse = Arc::new(sparse);
        callback(AgentEvent::MessageUpdate {
            message: Message::Assistant(Arc::clone(&sparse)),
            assistant_message_event: StreamUpdate::TextDelta {
                content_index: 2,
                delta: "tail".to_string(),
            }
            .into_assistant_event(Arc::clone(&sparse)),
        });
        let mut continued = (*sparse).clone();
        continued.content.push(ContentBlock::ToolCall(ToolCall {
            id: "sparse-call".to_string(),
            name: "read".to_string(),
            arguments: serde_json::json!({"path": "src/main.rs"}),
            thought_signature: Some("tool-signature".to_string()),
        }));
        let continued = Arc::new(continued);
        callback(AgentEvent::MessageUpdate {
            message: Message::Assistant(Arc::clone(&continued)),
            assistant_message_event: StreamUpdate::ToolCallDelta {
                content_index: 3,
                delta: r#"main.rs"}"#.to_string(),
            }
            .into_assistant_event(Arc::clone(&continued)),
        });
        // Even an otherwise reconstructible update must stay in snapshot mode:
        // consumers have replaced state and no longer own a raw JSON prefix.
        callback(AgentEvent::MessageUpdate {
            message: Message::Assistant(Arc::clone(&continued)),
            assistant_message_event: StreamUpdate::TextEnd {
                content_index: 2,
                content: "unseen prefix plus tail".to_string(),
            }
            .into_assistant_event(Arc::clone(&continued)),
        });
        callback(AgentEvent::MessageEnd {
            message: Message::Assistant(Arc::clone(&continued)),
        });

        let native_start = Arc::new(AssistantMessage::default());
        callback(AgentEvent::MessageStart {
            message: Message::Assistant(Arc::clone(&native_start)),
        });
        callback(AgentEvent::MessageUpdate {
            message: Message::Assistant(Arc::clone(&native_start)),
            assistant_message_event: AssistantMessageEvent::Start {
                partial: native_start,
            },
        });
        let native = Arc::new(AssistantMessage {
            content: vec![ContentBlock::Text(TextContent::new("next"))],
            ..AssistantMessage::default()
        });
        callback(AgentEvent::MessageUpdate {
            message: Message::Assistant(Arc::clone(&native)),
            assistant_message_event: StreamUpdate::TextDelta {
                content_index: 0,
                delta: "next".to_string(),
            }
            .into_assistant_event(Arc::clone(&native)),
        });
        callback(AgentEvent::MessageUpdate {
            message: Message::Assistant(Arc::clone(&native)),
            assistant_message_event: AssistantMessageEvent::Done {
                reason: StopReason::Stop,
                message: Arc::clone(&native),
            },
        });
        callback(AgentEvent::MessageEnd {
            message: Message::Assistant(native),
        });

        let observed = events.lock().unwrap();
        assert_eq!(
            observed.len(),
            6,
            "Start is hidden and terminals are unique"
        );
        match &observed[0] {
            StreamEvent::Snapshot {
                partial,
                update:
                    StreamUpdate::TextDelta {
                        content_index,
                        delta,
                    },
            } => {
                assert!(Arc::ptr_eq(partial, &sparse));
                assert_eq!(*content_index, 2);
                assert_eq!(delta, "tail");
            }
            other => panic!("seeded blocks were lost in {other:?}"),
        }
        match &observed[1] {
            StreamEvent::Snapshot {
                partial,
                update:
                    StreamUpdate::ToolCallDelta {
                        content_index,
                        delta,
                    },
            } => {
                assert!(Arc::ptr_eq(partial, &continued));
                assert_eq!(*content_index, 3);
                assert_eq!(delta, r#"main.rs"}"#);
            }
            other => panic!("sparse tool arguments were lost in {other:?}"),
        }
        assert!(matches!(
            &observed[2],
            StreamEvent::Snapshot {
                partial,
                update: StreamUpdate::TextEnd { .. },
            } if Arc::ptr_eq(partial, &continued)
        ));
        assert!(matches!(&observed[3], StreamEvent::Done { message, .. }
                if message == continued.as_ref()));
        assert!(matches!(&observed[4], StreamEvent::TextDelta { delta, .. } if delta == "next"));
        assert!(matches!(&observed[5], StreamEvent::Done { message, .. }
                if message.content.len() == 1));
    }

    #[test]
    fn event_listeners_debug_impl() {
        let listeners = EventListeners::new();
        let debug = format!("{listeners:?}");
        assert!(debug.contains("subscriber_count"));
        assert!(debug.contains("has_on_tool_start"));
    }

    // =====================================================================
    // Extension convenience method tests
    // =====================================================================

    #[test]
    fn has_extensions_false_by_default() {
        let tmp = tempdir().expect("tempdir");
        let options = hermetic_session_options(tmp.path());

        let handle = run_async(create_agent_session(options)).expect("create session");
        assert!(
            !handle.has_extensions(),
            "session without extension_paths should have no extensions"
        );
        assert!(handle.extension_manager().is_none());
        assert!(handle.extension_region().is_none());
    }

    #[test]
    fn session_options_new_fields_default_to_current_behavior() {
        let options = SessionOptions::default();
        assert!(options.extension_ui_handler.is_none());
        assert!(options.persist_extension_permissions);
        assert!(options.compaction_settings.is_none());
        assert!(options.mcp.is_none());
        assert!(options.extension_flags.is_empty());
    }

    #[test]
    fn create_agent_session_uses_compaction_override_verbatim() {
        let tmp = tempdir().expect("tempdir");
        let custom = ResolvedCompactionSettings {
            enabled: false,
            context_window_tokens: 55_555,
            reserve_tokens: 1_234,
            keep_recent_tokens: 4_321,
            threshold_tokens: Some(20_000),
            threshold_percent: Some(50.0),
            method_order: Some(vec![
                AutoCompactionMethod::Shake,
                AutoCompactionMethod::Soft,
            ]),
            mode: crate::compaction::AutoCompactionMode::default(),
            render_mode: crate::compaction::CompactionRenderMode::default(),
        };
        let options = SessionOptions {
            compaction_settings: Some(custom.clone()),
            ..hermetic_session_options(tmp.path())
        };

        let handle = run_async(create_agent_session(options)).expect("create session");
        let resolved = handle.compaction_settings();
        assert!(!resolved.enabled);
        assert_eq!(resolved.context_window_tokens, custom.context_window_tokens);
        assert_eq!(resolved.reserve_tokens, custom.reserve_tokens);
        assert_eq!(resolved.keep_recent_tokens, custom.keep_recent_tokens);
        assert_eq!(resolved.threshold_tokens, custom.threshold_tokens);
        assert_eq!(resolved.threshold_percent, custom.threshold_percent);
        assert_eq!(resolved.method_order, custom.method_order);
        assert_eq!(resolved.trigger_tokens(), 20_000);
    }

    #[test]
    fn create_agent_session_derives_compaction_without_override() {
        let tmp = tempdir().expect("tempdir");
        std::fs::create_dir_all(tmp.path().join(".pi")).expect("project config directory");
        std::fs::write(
            tmp.path().join(".pi/settings.json"),
            r#"{"compaction":{
                "enabled":true,"reserveTokens":1234,"keepRecentTokens":4321,
                "thresholdTokens":20000,"thresholdPercent":50,
                "methodOrder":["remote","shake","soft"]
            }}"#,
        )
        .expect("project compaction settings");
        let options = SessionOptions {
            workspace_trusted: true,
            ..hermetic_session_options(tmp.path())
        };

        let handle = run_async(create_agent_session(options)).expect("create session");
        let resolved = handle.compaction_settings();
        assert!(resolved.enabled);
        assert!(
            resolved.context_window_tokens > 0,
            "derived settings must resolve a context window"
        );
        assert_eq!(resolved.reserve_tokens, 1_234);
        assert_eq!(resolved.keep_recent_tokens, 4_321);
        assert_eq!(resolved.threshold_tokens, Some(20_000));
        assert_eq!(resolved.threshold_percent, Some(50.0));
        assert_eq!(
            resolved.method_order,
            Some(vec![
                AutoCompactionMethod::Remote,
                AutoCompactionMethod::Shake,
                AutoCompactionMethod::Soft,
            ])
        );
        assert_eq!(resolved.trigger_tokens(), 20_000);
    }

    #[test]
    fn replacement_mcp_activation_requires_proven_predecessor_release() {
        let no_predecessor_manager = SessionResourceShutdown::default();
        assert!(no_predecessor_manager.permits_replacement_mcp_activation());

        let released = SessionResourceShutdown {
            mcp: McpShutdownOutcome::Released,
            ..Default::default()
        };
        assert!(released.permits_replacement_mcp_activation());

        let mut indeterminate = SessionResourceShutdown {
            mcp: McpShutdownOutcome::Indeterminate,
            ..Default::default()
        };
        indeterminate.fail(String::from("MCP shutdown timed out"));
        assert!(!indeterminate.permits_replacement_mcp_activation());
        assert!(!indeterminate.completed_cleanly());
    }

    #[test]
    fn sdk_creation_and_deferred_disable_share_the_native_mcp_owner() {
        let directory = tempdir().expect("tempdir");
        let options = SessionOptions {
            mcp: Some(McpSessionOptions {
                config_paths: Vec::new(),
                global_dir: Some(directory.path().join("mcp-global")),
            }),
            ..hermetic_session_options(directory.path())
        };
        run_async(async {
            let mut handle = create_agent_session_deferred_mcp(options)
                .await
                .expect("deferred session");
            let manager = handle.mcp_manager().expect("SDK MCP manager");
            let native = handle.session().mcp_manager().expect("native MCP manager");
            assert!(Arc::ptr_eq(&manager, &native));

            // A refused deferred replacement has no alternate prompt-time
            // registry to rediscover. Detaching it does not retire a manager
            // retained by an independent owner.
            handle.disable_mcp();
            assert!(handle.mcp_manager().is_none());
            assert!(handle.session().mcp_manager().is_none());
            handle.activate_mcp().await;
            assert_eq!(handle.sync_extension_mcp_registrations().await, 0);
            assert!(handle.shutdown_owned_resources().await.completed_cleanly());
            let error = manager.test("absent").await.expect_err("unknown server");
            assert!(error.to_string().contains("MCP_UNKNOWN_SERVER"), "{error}");
            manager.shutdown_all().await;
        });
    }

    #[cfg(unix)]
    fn sdk_stdio_mcp_manager(directory: &Path) -> Arc<crate::mcp::McpManager> {
        let global = directory.join("global");
        std::fs::create_dir_all(&global).expect("MCP fixture directories");
        let peer = r#"
printf '%s\n' "$$" > sdk-mcp.pid
while IFS= read -r line; do
  case "$line" in
    *'"id":'*) id=${line#*'"id":'}; id=${id%%,*}; id=${id%%\}*} ;;
    *) continue ;;
  esac
  case "$line" in
    *'"method":"initialize"'*) result='{"protocolVersion":"2025-11-25","capabilities":{"tools":{}},"serverInfo":{"name":"sdk-peer","version":"1"}}' ;;
    *'"method":"tools/list"'*) result='{"tools":[{"name":"probe","inputSchema":{"type":"object"}}]}' ;;
    *'"method":"tools/call"'*) result='{"content":[{"type":"text","text":"still running"}]}' ;;
    *) continue ;;
  esac
  printf '{"jsonrpc":"2.0","id":%s,"result":%s}\n' "$id" "$result"
done
"#;
        Arc::new(crate::mcp::McpManager::new(
            directory,
            &global,
            crate::mcp::McpDiscovery {
                servers: vec![crate::mcp::ConfiguredServer {
                    name: "sdk-peer".to_string(),
                    command: Some("/bin/sh".to_string()),
                    args: vec!["-c".to_string(), peer.to_string()],
                    env: Vec::new(),
                    url: None,
                    headers: Vec::new(),
                    oauth: None,
                    transport_hint: Some("stdio".to_string()),
                    enabled: true,
                    cwd: None,
                    timeout_ms: Some(5000),
                    provenance: crate::mcp::Provenance::ProjectPi,
                    source_file: directory.join("mcp.json"),
                }],
                warnings: Vec::new(),
            },
        ))
    }

    #[cfg(unix)]
    #[test]
    fn prebuilt_mcp_catalog_and_all_shutdown_paths_follow_the_native_owner() {
        for teardown in ["final", "discard", "replacement"] {
            let directory = tempdir().expect("tempdir");
            let owned_dir = directory.path().join("owned");
            let peer_dir = directory.path().join("peer");
            let manager = sdk_stdio_mcp_manager(&owned_dir);
            let peer = sdk_stdio_mcp_manager(&peer_dir);
            let AgentSessionHandle { mut session, .. } = saving_handle(directory.path());
            session.set_mcp_manager(Arc::clone(&manager));
            let mut handle =
                AgentSessionHandle::from_session_with_listeners(session, EventListeners::new());

            run_async(async {
                manager.trust("sdk-peer").await.expect("start owned server");
                peer.trust("sdk-peer").await.expect("start independent peer");
                assert!(Arc::ptr_eq(
                    &manager,
                    &handle.mcp_manager().expect("prebuilt MCP owner")
                ));
                let mounted = crate::mcp::mounted_name("sdk-peer", "probe");
                assert!(!handle.has_tool(&mounted));
                assert!(handle.refresh_mcp_server_tools("sdk-peer") > 0);
                assert!(handle.has_tool(&mounted));
                assert_eq!(handle.refresh_mcp_server_tools("sdk-peer"), 0);
                let pid: i32 = std::fs::read_to_string(owned_dir.join("sdk-mcp.pid"))
                    .expect("live server identity")
                    .trim()
                    .parse()
                    .expect("server pid");
                let pid = rustix::process::Pid::from_raw(pid).expect("positive pid");
                assert!(rustix::process::test_kill_process(pid).is_ok());

                let report = match teardown {
                    "final" => handle.shutdown_owned_resources().await,
                    "discard" => handle.discard_uncommitted_resources().await,
                    "replacement" => {
                        let prepared = handle.preflight_replacement().await.unwrap();
                        handle.commit_resource_shutdown(prepared).await
                    }
                    _ => unreachable!("known teardown path"),
                };
                assert!(report.completed_cleanly(), "{teardown}: {report:?}");
                assert_eq!(report.mcp, McpShutdownOutcome::Released);
                assert!(report.permits_replacement_mcp_activation());
                assert!(
                    rustix::process::test_kill_process(pid).is_err(),
                    "{teardown} must reap the native session's MCP process"
                );
                let error = manager
                    .call_tool("sdk-peer", "probe", serde_json::json!({}))
                    .await
                    .expect_err("retained manager is terminal");
                assert!(error.to_string().contains("MCP_MANAGER_SHUTDOWN"), "{error}");
                let result = peer
                    .call_tool("sdk-peer", "probe", serde_json::json!({}))
                    .await
                    .expect("unrelated manager survives");
                assert_eq!(result["content"][0]["text"], "still running");
                peer.shutdown_all().await;
            });
        }
    }

    #[cfg(unix)]
    #[test]
    fn dropped_native_shutdown_seals_mcp_before_waiting_for_persistence() {
        let directory = tempdir().expect("tempdir");
        let owned_dir = directory.path().join("owned");
        let manager = sdk_stdio_mcp_manager(&owned_dir);
        let peer = sdk_stdio_mcp_manager(&directory.path().join("peer"));
        let mut handle = saving_handle(directory.path());
        handle.session_mut().set_mcp_manager(Arc::clone(&manager));
        let store = handle.session_store();
        let mut transport = SessionTransport::InProcess(Box::new(handle));

        run_async(async {
            manager.trust("sdk-peer").await.expect("start owned server");
            peer.trust("sdk-peer").await.expect("start independent peer");
            // Merely constructing an unpolled future must not retire anything.
            drop(transport.shutdown());
            manager
                .call_tool("sdk-peer", "probe", serde_json::json!({}))
                .await
                .expect("unpolled shutdown owns no cleanup");
            let raw_pid: i32 = std::fs::read_to_string(owned_dir.join("sdk-mcp.pid"))
                .expect("live server identity")
                .trim()
                .parse()
                .expect("server pid");
            let pid = rustix::process::Pid::from_raw(raw_pid).expect("positive pid");
            assert!(rustix::process::test_kill_process(pid).is_ok());

            let held_store = store.try_lock().expect("hold persistence admission");
            let mut shutdown = Box::pin(transport.shutdown());
            assert!(futures::poll!(shutdown.as_mut()).is_pending());
            drop(shutdown);
            let error = manager
                .call_tool("sdk-peer", "probe", serde_json::json!({}))
                .await
                .expect_err("shutdown revokes retained MCP callers before its first await");
            assert!(error.to_string().contains("MCP_MANAGER_SHUTDOWN"), "{error}");
            assert!(transport.as_in_process_mut().is_none());
            let error = transport
                .shutdown()
                .await
                .expect_err("abandoned cleanup has no successful receipt");
            assert!(error.to_string().contains("interrupted"), "{error}");

            // A flag alone would reject calls while leaving the server alive.
            // Observe process termination before invoking the awaited cleanup.
            let system_pid =
                sysinfo::Pid::from_u32(u32::try_from(raw_pid).expect("positive process id"));
            let mut processes = sysinfo::System::new().expect("process inspection");
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            let owner = crate::agent_cx::AgentCx::for_request();
            loop {
                processes.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[system_pid]), true);
                if processes.process(system_pid).is_none_or(|process| {
                    matches!(
                        process.status(),
                        sysinfo::ProcessStatus::Zombie | sysinfo::ProcessStatus::Dead
                    )
                }) {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "MCP process survived a dropped shutdown while the store was held"
                );
                owner.time().sleep(Duration::from_millis(10)).await;
            }

            // Repeated admission closure retains the generation for final
            // close/reaping instead of losing it in a detached collection.
            manager.begin_shutdown();
            assert_eq!(manager.shutdown_all().await, vec!["sdk-peer"]);
            assert!(rustix::process::test_kill_process(pid).is_err());
            assert!(manager.shutdown_all().await.is_empty());
            let result = peer
                .call_tool("sdk-peer", "probe", serde_json::json!({}))
                .await
                .expect("independent MCP owner survives cancellation");
            assert_eq!(result["content"][0]["text"], "still running");
            peer.shutdown_all().await;
            drop(held_store);
        });
    }

    #[test]
    fn replacement_preflight_preserves_balanced_session_after_failed_save() {
        let tmp = tempdir().expect("tempdir");
        let mut handle = saving_handle(tmp.path());
        let store = handle.session_store();
        run_async(async {
            handle
                .prompt("persisted before replacement", |_| {})
                .await
                .expect("baseline turn");
            let before_agent = serde_json::to_value(handle.session.agent.messages()).unwrap();
            let blocked = tmp.path().join("directory-not-session.jsonl");
            std::fs::create_dir(&blocked).expect("block replacement save");
            let (path, session_id, entry_count) = {
                let mut session = store.try_lock().expect("session");
                let path = session.path.clone().expect("saved session path");
                session
                    .set_autosave_durability_mode(crate::session::AutosaveDurabilityMode::Balanced);
                session.append_session_info(Some("pending replacement name".to_string()));
                session.path = Some(blocked.clone());
                (path, session.header.id.clone(), session.entries.len())
            };
            let before_disk = std::fs::read(&path).expect("baseline session");
            let failure = handle
                .preflight_replacement()
                .await
                .err()
                .expect("replacement must refuse an unsaved balanced session");
            assert!(!failure.completed_cleanly());
            assert!(
                failure
                    .messages()
                    .any(|message| message.contains("failed to flush"))
            );
            assert!(Arc::ptr_eq(&store, &handle.session_store()));
            assert_eq!(std::fs::read(&path).unwrap(), before_disk);
            assert_eq!(
                serde_json::to_value(handle.session.agent.messages()).unwrap(),
                before_agent
            );
            handle
                .session
                .ensure_provider_reentry_allowed()
                .expect("preflight did not retire the current session");
            {
                let mut session = store.try_lock().expect("live session after refusal");
                assert_eq!(session.header.id, session_id);
                assert_eq!(session.entries.len(), entry_count);
                assert_eq!(session.path.as_ref(), Some(&blocked));
                assert_eq!(session.autosave_metrics().pending_mutations, 1);
                assert_eq!(
                    session.get_name().as_deref(),
                    Some("pending replacement name")
                );
                session.path = Some(path.clone());
            }

            let prepared = handle
                .preflight_replacement()
                .await
                .expect("retry preflight after repairing persistence");
            assert!(store.try_lock().is_err(), "prepared snapshot stays locked");
            let reopened = Session::open(path.to_str().expect("session path"))
                .await
                .expect("reopen flushed session");
            assert_eq!(reopened.header.id, session_id);
            assert_eq!(
                reopened.get_name().as_deref(),
                Some("pending replacement name")
            );
            assert_eq!(reopened.entries.len(), entry_count);

            let next = saving_handle(tmp.path());
            let next_store = next.session_store();
            let old_handle = std::mem::replace(&mut handle, next);
            assert!(
                old_handle
                    .commit_resource_shutdown(prepared)
                    .await
                    .completed_cleanly()
            );
            assert!(Arc::ptr_eq(&next_store, &handle.session_store()));
            assert_eq!(
                store
                    .try_lock()
                    .unwrap()
                    .autosave_metrics()
                    .pending_mutations,
                0
            );
            assert!(handle.shutdown_owned_resources().await.completed_cleanly());
        });
    }

    #[test]
    fn replacement_preflight_fences_provider_after_interrupted_save() {
        let reactor = create_reactor().expect("create reactor");
        let runtime = RuntimeBuilder::current_thread()
            .with_reactor(reactor)
            .blocking_threads(1, 1)
            .build()
            .expect("build runtime");
        runtime.block_on(Box::pin(async {
            for with_budget in [false, true] {
                let tmp = tempdir().expect("tempdir");
                let mut handle = saving_handle(tmp.path());
                let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                handle
                    .session
                    .agent
                    .set_provider(Arc::new(FlakyThenOkProvider {
                        failures: 0,
                        calls: Arc::clone(&calls),
                        name: "test-provider".to_string(),
                        model: "test-model".to_string(),
                        input_tokens: 0,
                    }));
                handle
                    .prompt("saved before replacement", |_| {})
                    .await
                    .unwrap();
                assert_eq!(calls.load(Ordering::SeqCst), 1);
                let budget = with_budget
                    .then(|| crate::cost::CostBudget::new(None, Some(10.0), 0.0).unwrap());
                handle.session.agent.set_cost_budget(budget.clone());
                let store = handle.session_store();
                let actions = handle.session.session_action_admission_gate();
                let origin = actions.capture_origin();
                let admission = handle.session.provider_admission_gate();
                let before_agent = serde_json::to_value(handle.session.agent.messages()).unwrap();
                let path = {
                    let mut session = store.try_lock().unwrap();
                    session.set_autosave_durability_mode(
                        crate::session::AutosaveDurabilityMode::Balanced,
                    );
                    session.append_session_info(Some("pending during replacement".to_string()));
                    session.path.clone().unwrap()
                };
                let before_disk = std::fs::read(&path).unwrap();
                // A real worker is now unable to complete the write. Dropping
                // its future cannot prove whether that write will reach disk.
                let disk_lock = crate::session::lock_session_persistence(&path).unwrap();
                let mut preflight = Box::pin(handle.preflight_replacement());
                assert!(futures::poll!(preflight.as_mut()).is_pending());
                assert!(store.try_lock().is_err(), "preflight entered persistence");
                drop(preflight);
                assert!(
                    admission
                        .ensure_allowed()
                        .is_err_and(|error| error.is_session_persistence()),
                    "with_budget={with_budget}: an unobserved write must fence provider admission"
                );
                if let Some(budget) = &budget {
                    assert!(
                        budget.admit().is_err(),
                        "retained provider handles must share the interrupted-save fence"
                    );
                }
                assert!(actions.origin_source().accepts(&origin));
                let cx = crate::agent_cx::AgentCx::for_request();
                let mut action = Box::pin(actions.acquire(cx.cx()));
                let std::task::Poll::Ready(Ok(permit)) = futures::poll!(action.as_mut()) else {
                    panic!("an interrupted save must release Session-action admission");
                };
                drop(permit);
                {
                    let session = store
                        .try_lock()
                        .expect("interrupted preflight releases store");
                    assert_eq!(
                        session.get_name().as_deref(),
                        Some("pending during replacement")
                    );
                    assert!(session.autosave_metrics().pending_mutations > 0);
                }
                assert_eq!(std::fs::read(&path).unwrap(), before_disk);
                assert!(
                    handle
                        .prompt("must not dispatch after interrupted persistence", |_| {})
                        .await
                        .is_err_and(|error| error.is_session_persistence())
                );
                assert_eq!(calls.load(Ordering::SeqCst), 1);
                assert_eq!(
                    serde_json::to_value(handle.session.agent.messages()).unwrap(),
                    before_agent
                );
                drop(disk_lock);
                // Drain the single worker before the temporary store goes
                // away; the abandoned write may still finish successfully.
                asupersync::runtime::spawn_blocking(|| {}).await;
                assert!(
                    admission
                        .ensure_allowed()
                        .is_err_and(|error| error.is_session_persistence()),
                    "background completion is not an acknowledged durable result"
                );
            }
        }));
    }

    #[test]
    fn cancelled_replacement_releases_store_and_action_guards_without_retiring_session() {
        let tmp = tempdir().expect("tempdir");
        let mut handle = saving_handle(tmp.path());
        let store = handle.session_store();
        let actions = handle.session.session_action_admission_gate();
        let origin = actions.capture_origin();
        store
            .try_lock()
            .unwrap()
            .append_session_info(Some("retained pending history".to_string()));
        run_async(async {
            let cx = crate::agent_cx::AgentCx::for_request();
            let prepared = handle.preflight_replacement().await.expect("preflight");
            assert!(store.try_lock().is_err());
            let mut waiting_action = Box::pin(actions.acquire(cx.cx()));
            assert!(futures::poll!(waiting_action.as_mut()).is_pending());
            drop(prepared);
            drop(
                waiting_action
                    .await
                    .expect("cancelled preparation releases action admission"),
            );
            assert!(actions.origin_source().accepts(&origin));
            {
                let session = store
                    .try_lock()
                    .expect("cancelled preparation releases store");
                assert_eq!(
                    session.get_name().as_deref(),
                    Some("retained pending history")
                );
                assert_eq!(session.autosave_metrics().pending_mutations, 0);
            }

            // Cancellation while waiting for the store must release the
            // already-acquired action permit as well.
            let held_store = asupersync::sync::OwnedMutexGuard::lock(Arc::clone(&store), cx.cx())
                .await
                .expect("hold store");
            let mut preflight = Box::pin(handle.preflight_replacement());
            assert!(futures::poll!(preflight.as_mut()).is_pending());
            let mut waiting_action = Box::pin(actions.acquire(cx.cx()));
            assert!(futures::poll!(waiting_action.as_mut()).is_pending());
            drop(preflight);
            drop(
                waiting_action
                    .await
                    .expect("cancelled preflight releases action admission"),
            );
            drop(held_store);
            assert!(actions.origin_source().accepts(&origin));
            handle
                .prompt("continue after cancelled replacement", |_| {})
                .await
                .expect("the old session remains usable");
            assert_eq!(
                store.try_lock().unwrap().get_name().as_deref(),
                Some("retained pending history")
            );
            assert!(handle.shutdown_owned_resources().await.completed_cleanly());
        });
    }

    #[test]
    fn replacement_preserves_usage_after_checkpoint_and_after_handoff() {
        for store_kind in [
            crate::session::SessionStoreKind::Jsonl,
            #[cfg(feature = "sqlite-sessions")]
            crate::session::SessionStoreKind::Sqlite,
        ] {
            let tmp = tempdir().expect("tempdir");
            let mut handle = saving_handle_with_store(tmp.path(), store_kind);
            let budget = crate::cost::CostBudget::new(None, Some(10.0), 0.0).unwrap();
            budget.record(0.25).unwrap();
            handle.session.agent.set_cost_budget(Some(budget.clone()));
            run_async(async {
                assert!(handle.session.agent.messages().is_empty());
                assert!(handle.session_store().try_lock().unwrap().path.is_none());
                let prepared = handle.preflight_replacement().await.unwrap();
                let source_path = prepared.session.path.clone().unwrap();
                let source_bytes = std::fs::read(&source_path).unwrap();
                let saved = Session::open(source_path.to_str().unwrap()).await.unwrap();
                assert!(saved_cost_journal(&saved).is_file());

                // This charge races with candidate construction, after the
                // exact source checkpoint has already reached storage.
                budget.record(0.5).unwrap();
                assert!(
                    (crate::cost::recorded_spend(&saved).unwrap() - 0.75).abs() < f64::EPSILON,
                    "preflight must register a never-prompted source before retirement"
                );
                let mut next = saving_handle_with_store(tmp.path(), store_kind);
                prepared.retire_cost_for(&mut next).await.unwrap();
                let old = std::mem::replace(&mut handle, next);
                assert!(
                    old.commit_resource_shutdown(prepared)
                        .await
                        .completed_cleanly()
                );

                // A captured request keeps its original account after the
                // foreground has installed a different session.
                budget.record(0.75).unwrap();
                drop(budget);
                assert_eq!(std::fs::read(&source_path).unwrap(), source_bytes);
                let reopened = Session::open(source_path.to_str().unwrap()).await.unwrap();
                assert!(
                    (crate::cost::recorded_spend(&reopened).unwrap() - 1.5).abs() < f64::EPSILON
                );
                let resumed = crate::cost::resolve_budget(&reopened, None, None, Some(10.0), None)
                    .unwrap()
                    .unwrap();
                assert!((resumed.spent() - 1.5).abs() < f64::EPSILON);
                assert!(handle.shutdown_owned_resources().await.completed_cleanly());
            });
        }
    }

    #[test]
    // The cost-cap error carries the exact configured values, so `==` is intended.
    #[allow(clippy::float_cmp)]
    fn shared_replacement_recovers_late_bills_after_both_handles_are_closed() {
        for store_kind in [
            crate::session::SessionStoreKind::Jsonl,
            #[cfg(feature = "sqlite-sessions")]
            crate::session::SessionStoreKind::Sqlite,
        ] {
            let tmp = tempdir().unwrap();
            let mut handle = saving_handle_with_store(tmp.path(), store_kind);
            let budget = crate::cost::CostBudget::new(None, Some(2.0), 0.0).unwrap();
            budget.record(0.25).unwrap();
            let mut outstanding = budget.start_attempt().unwrap();
            outstanding.observe(0.5).unwrap();
            handle.session.agent.set_cost_budget(Some(budget.clone()));
            run_async(async {
                let prepared = handle.preflight_replacement().await.unwrap();
                assert!(prepared.prepared_cost_budget().unwrap().same_tree(&budget));
                let source_path = prepared.session.path.clone().unwrap();
                let source_bytes = std::fs::read(&source_path).unwrap();
                let mut next = saving_handle_with_store(tmp.path(), store_kind);
                // Use the original live account, as a candidate constructed
                // before preflight would. The commit seam must add ancestry.
                next.session.agent.set_cost_budget(Some(budget.clone()));
                prepared.retire_cost_for(&mut next).await.unwrap();
                let fork_path = next
                    .session_store()
                    .try_lock()
                    .unwrap()
                    .path
                    .clone()
                    .unwrap();
                let old = std::mem::replace(&mut handle, next);
                assert!(
                    old.commit_resource_shutdown(prepared)
                        .await
                        .completed_cleanly()
                );
                assert!(handle.shutdown_owned_resources().await.completed_cleanly());
                let fork_bytes = std::fs::read(&fork_path).unwrap();

                // All foreground handles are gone. Only the original request
                // remains, so no descendant can relay its eventual final bill.
                outstanding.finish(1.75).unwrap();
                drop(outstanding);
                drop(budget);
                assert_eq!(std::fs::read(&source_path).unwrap(), source_bytes);
                assert_eq!(std::fs::read(&fork_path).unwrap(), fork_bytes);
                let reopened = Session::open(fork_path.to_str().unwrap()).await.unwrap();
                let resumed = crate::cost::resolve_budget(&reopened, None, None, Some(2.0), None)
                    .unwrap()
                    .unwrap();
                assert_eq!(resumed.spent(), 2.0);
                assert!(matches!(resumed.admit(), Err(Error::CostCap { spent, cap })
                    if spent == 2.0 && cap == 2.0));
            });
        }
    }

    #[test]
    fn first_shutdown_keeps_original_billing_ancestry_in_a_copied_session() {
        let tmp = tempdir().unwrap();
        let mut handle = saving_handle(tmp.path());
        let store = handle.session_store();
        let budget = crate::cost::CostBudget::new(None, Some(1.0), 0.0).unwrap();
        budget.record(0.25).unwrap();
        let mut outstanding = budget.start_attempt().unwrap();
        outstanding.observe(0.5).unwrap();
        handle.session.agent.set_cost_budget(Some(budget.clone()));
        run_async(async {
            assert!(handle.session.agent.messages().is_empty());
            assert!(store.try_lock().unwrap().path.is_none());
            assert!(handle.shutdown_owned_resources().await.completed_cleanly());
            let source = store.try_lock().unwrap().path.clone().unwrap();
            let saved = Session::open(source.to_str().unwrap()).await.unwrap();
            assert!(saved_cost_journal(&saved).is_file());
            let copy = tmp.path().join("copied-session.jsonl");
            std::fs::copy(&source, &copy).unwrap();
            let bytes = std::fs::read(&copy).unwrap();
            outstanding.finish(0.75).unwrap();
            drop(outstanding);
            drop(budget);
            let copied = Session::open(copy.to_str().unwrap()).await.unwrap();
            let restored = crate::cost::resolve_budget(&copied, None, None, Some(1.0), None)
                .unwrap()
                .unwrap();
            assert_eq!(restored.spent(), 1.0);
            assert!(matches!(restored.admit(), Err(Error::CostCap { .. })));
            assert_eq!(std::fs::read(copy).unwrap(), bytes);
        });
    }

    #[test]
    fn fresh_shared_replacement_watches_late_writers_at_its_new_saved_path() {
        let tmp = tempdir().unwrap();
        let mut handle = saving_handle(tmp.path());
        let budget = crate::cost::CostBudget::new(None, Some(1.0), 0.0).unwrap();
        budget.record(0.25).unwrap();
        handle.session.agent.set_cost_budget(Some(budget.clone()));
        run_async(async {
            let prepared = handle.preflight_replacement().await.unwrap();
            let mut next = saving_handle(tmp.path());
            next.session.agent.set_cost_budget(Some(budget));
            prepared.retire_cost_for(&mut next).await.unwrap();
            let old = std::mem::replace(&mut handle, next);
            assert!(
                old.commit_resource_shutdown(prepared)
                    .await
                    .completed_cleanly()
            );
            let path = handle
                .session_store()
                .try_lock()
                .unwrap()
                .path
                .clone()
                .unwrap();
            let mut independent = Session::open(path.to_str().unwrap()).await.unwrap();
            let foreign = crate::cost::resolve_budget(&independent, None, None, Some(1.0), None)
                .unwrap()
                .unwrap();
            foreign.checkpoint(&mut independent).unwrap();
            independent.save().await.unwrap();
            let foreign = foreign.prepare_handoff(&independent).unwrap();
            foreign.checkpoint(&mut independent).unwrap();
            independent.save().await.unwrap();
            let owner = crate::agent_cx::AgentCx::for_testing_with_io();
            foreign.retire_session(&independent, owner.cx()).unwrap();

            // This writer registered at the new target after installation.
            // Reading only the account's original canonical sink misses it.
            foreign.record(0.75).unwrap();
            let active = handle.session.agent.cost_budget().unwrap();
            assert_eq!(active.refresh().unwrap().spent, 1.0);
            assert!(matches!(active.admit(), Err(Error::CostCap { .. })));
            assert_eq!(active.refresh().unwrap().spent, 1.0);
        });
    }

    #[test]
    fn failed_shared_candidate_save_does_not_activate_prepared_cost_ancestry() {
        let tmp = tempdir().unwrap();
        let mut handle = saving_handle(tmp.path());
        let budget = crate::cost::CostBudget::new(None, Some(2.0), 0.0).unwrap();
        budget.record(0.25).unwrap();
        handle.session.agent.set_cost_budget(Some(budget.clone()));
        run_async(async {
            let prepared = handle.preflight_replacement().await.unwrap();
            let source_path = prepared.session.path.clone().unwrap();
            let mut next = saving_handle(tmp.path());
            next.session.agent.set_cost_budget(Some(budget.clone()));
            let blocked = tmp.path().join("blocked-candidate.jsonl");
            std::fs::create_dir(&blocked).unwrap();
            next.session_store().try_lock().unwrap().path = Some(blocked);
            assert!(prepared.retire_cost_for(&mut next).await.is_err());
            drop(prepared);
            assert!(
                next.discard_uncommitted_resources()
                    .await
                    .completed_cleanly()
            );

            // The rejected target never activates, while the registered
            // source remains live and continues durably accepting charges.
            handle.session.ensure_provider_reentry_allowed().unwrap();
            budget.admit().unwrap();
            budget.record(0.5).unwrap();
            let reopened = Session::open(source_path.to_str().unwrap()).await.unwrap();
            assert_eq!(crate::cost::recorded_spend(&reopened).unwrap(), 0.75);
            assert_eq!(budget.spent(), 0.75);
            assert!(handle.shutdown_owned_resources().await.completed_cleanly());
        });
    }

    #[test]
    fn cancelled_preflight_and_same_file_reload_keep_foreground_spend_live() {
        let tmp = tempdir().expect("tempdir");
        let mut handle = saving_handle(tmp.path());
        let budget = crate::cost::CostBudget::new(None, Some(10.0), 0.0).unwrap();
        budget.record(0.25).unwrap();
        handle.session.agent.set_cost_budget(Some(budget.clone()));
        run_async(async {
            let prepared = handle.preflight_replacement().await.unwrap();
            let source_path = prepared.session.path.clone().unwrap();
            drop(prepared);
            budget.record(0.5).unwrap();
            let reopened = Session::open(source_path.to_str().unwrap()).await.unwrap();
            assert!((crate::cost::recorded_spend(&reopened).unwrap() - 0.75).abs() < f64::EPSILON);

            let prepared = handle.preflight_replacement().await.unwrap();
            let mut next = saving_handle(tmp.path());
            *next.session.session.try_lock().unwrap() = prepared.session.clone();
            next.session.agent.set_cost_budget(Some(budget.clone()));
            prepared.retire_cost_for(&mut next).await.unwrap();
            let old = std::mem::replace(&mut handle, next);
            assert!(
                old.commit_resource_shutdown(prepared)
                    .await
                    .completed_cleanly()
            );
            budget.record(0.25).unwrap();
            let reopened = Session::open(source_path.to_str().unwrap()).await.unwrap();
            assert!(
                (crate::cost::recorded_spend(&reopened).unwrap() - 1.0).abs() < f64::EPSILON,
                "same-file foreground usage must keep its registered journal"
            );

            assert!(handle.shutdown_owned_resources().await.completed_cleanly());
            budget.record(0.5).unwrap();
            let reopened = Session::open(source_path.to_str().unwrap()).await.unwrap();
            assert!((crate::cost::recorded_spend(&reopened).unwrap() - 1.5).abs() < f64::EPSILON);
        });
    }

    #[test]
    fn unified_transport_shutdown_flushes_pending_session_state_and_retires_access() {
        for store_kind in [
            crate::session::SessionStoreKind::Jsonl,
            #[cfg(feature = "sqlite-sessions")]
            crate::session::SessionStoreKind::Sqlite,
        ] {
            let directory = tempdir().expect("tempdir");
            let handle = saving_handle_with_store(directory.path(), store_kind);
            let store = handle.session_store();
            let mut transport = SessionTransport::InProcess(Box::new(handle));
            run_async(async {
                let path = {
                    let mut session = store.try_lock().unwrap();
                    session.save().await.expect("initial session save");
                    session.set_autosave_durability_mode(
                        crate::session::AutosaveDurabilityMode::Balanced,
                    );
                    session.append_session_info(Some("pending at driver exit".to_string()));
                    assert!(session.autosave_metrics().pending_mutations > 0);
                    session.path.clone().expect("saved path")
                };
                let before = Session::open(path.to_str().unwrap()).await.unwrap();
                assert_ne!(before.get_name().as_deref(), Some("pending at driver exit"));

                transport.shutdown().await.expect("complete native cleanup");

                let reopened = Session::open(path.to_str().unwrap()).await.unwrap();
                assert_eq!(reopened.get_name().as_deref(), Some("pending at driver exit"));
                assert_eq!(
                    store.try_lock().unwrap().autosave_metrics().pending_mutations,
                    0
                );
                assert!(transport.as_in_process_mut().is_none());
                assert!(transport.as_rpc_mut().is_none());
                for error in [
                    transport.state().await.err(),
                    transport.set_model("test-provider", "test-model").await.err(),
                    transport.prompt("must not restart", |_| {}).await.err(),
                    transport
                        .prompt_with_images("must not restart", Vec::new(), |_| {})
                        .await
                        .err(),
                    transport
                        .prompt_with_content(
                            vec![ContentBlock::Text(TextContent::new("must not restart"))],
                            |_| {},
                        )
                        .await
                        .err(),
                ] {
                    assert!(
                        error
                            .expect("closed transport must reject access")
                            .to_string()
                            .contains("closed")
                    );
                }
                let completed = std::fs::read(&path).unwrap();
                transport.shutdown().await.expect("shutdown is idempotent");
                assert_eq!(std::fs::read(&path).unwrap(), completed);
            });
        }
    }

    #[test]
    fn shutdown_skips_autosave_for_ephemeral_session() {
        let tmp = tempdir().expect("tempdir");
        let warnings = run_async(async {
            let mut handle = create_agent_session(hermetic_session_options(tmp.path()))
                .await
                .expect("create session");
            let budget = crate::cost::CostBudget::new(None, Some(1.0), 0.0).unwrap();
            budget.record(0.25).unwrap();
            handle.session.agent.set_cost_budget(Some(budget.clone()));
            let cx = crate::agent_cx::AgentCx::for_request();
            {
                let mut session = handle
                    .session
                    .session
                    .lock(cx.cx())
                    .await
                    .expect("lock session");
                session
                    .set_autosave_durability_mode(crate::session::AutosaveDurabilityMode::Strict);
                session.append_session_info(Some("ephemeral mutation".to_string()));
            }
            let report = handle.shutdown_owned_resources().await;
            budget.record(0.25).unwrap();
            assert!((budget.spent() - 0.5).abs() < f64::EPSILON);
            report
        });

        assert!(
            warnings.is_empty(),
            "ephemeral sessions have no persistence path and must not attempt autosave: {warnings:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn failed_cost_checkpoint_still_flushes_transcript_and_stops_owned_jobs() {
        let _guard = crate::jobs::process_test_guard();
        let tmp = tempdir().expect("tempdir");
        let mut handle = saving_handle(tmp.path());
        let budget = crate::cost::CostBudget::new(None, Some(1.0), 0.0).unwrap();
        handle.session.agent.set_cost_budget(Some(budget.clone()));
        run_async(async {
            handle.session.initialize_cost_journal().await.unwrap();
            let store = handle.session_store();
            let (path, owner) = {
                let session = store.try_lock().unwrap();
                (session.path.clone().unwrap(), session.header.id.clone())
            };
            let saved = Session::open(path.to_str().unwrap()).await.unwrap();
            let journal = saved_cost_journal(&saved);
            let evidence = tmp.path().join("unavailable-cost-journal.json");
            std::fs::rename(&journal, &evidence).unwrap();
            store
                .try_lock()
                .unwrap()
                .append_session_info(Some("pending despite accounting failure".to_string()));
            let hub = handle
                .session
                .agent
                .job_session_scope()
                .agent_hub_for_session(&owner)
                .expect("owned hub");
            let job = {
                let _scope = crate::agent_hub::enter_registry(Arc::clone(&hub));
                crate::jobs::spawn_background(
                    &owner,
                    tmp.path(),
                    None,
                    None,
                    "sleep 300",
                    Some(300),
                    None,
                )
                .expect("owned job before failed shutdown checkpoint")
            };

            let report = handle.shutdown_owned_resources().await;
            assert!(!report.completed_cleanly());
            assert!(
                report
                    .messages()
                    .any(|message| message.contains("failed to flush session autosave"))
            );
            let reopened = Session::open(path.to_str().unwrap()).await.unwrap();
            assert_eq!(
                reopened.get_name().as_deref(),
                Some("pending despite accounting failure")
            );
            assert_eq!(
                store
                    .try_lock()
                    .unwrap()
                    .autosave_metrics()
                    .pending_mutations,
                0
            );
            assert!(budget.admit().is_err());
            assert!(!journal.exists(), "failed accounting must not be recreated");
            assert!(evidence.is_file());
            let _scope = crate::agent_hub::enter_registry(hub);
            assert!(crate::jobs::list(&owner).unwrap().iter().any(|snapshot| {
                snapshot.id == job.id && snapshot.status == crate::jobs::JobStatus::Killed.as_str()
            }));
            let _ = crate::jobs::take_completion_notices(&owner);
        });
    }

    #[cfg(unix)]
    struct SdkHubOwnerCleanup(crate::hub::ServiceOwner);

    #[cfg(unix)]
    impl Drop for SdkHubOwnerCleanup {
        fn drop(&mut self) {
            // A failed assertion must still request cleanup of the fixture.
            let _ = crate::hub::begin_registry_shutdown(&self.0);
        }
    }

    #[cfg(unix)]
    fn sdk_service_spec(directory: &Path, name: &str) -> crate::hub::LaunchSpec {
        crate::hub::LaunchSpec {
            name: name.to_string(),
            program: "sleep".to_string(),
            args: vec!["300".to_string()],
            cwd: directory.to_path_buf(),
            env: Vec::new(),
            ready: None,
            detached: false,
        }
    }

    #[cfg(unix)]
    async fn wait_for_sdk_service_reap(owner: &crate::hub::ServiceOwner, name: &str, pid: u32) {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let snapshot = crate::hub::describe(owner, name).expect("retained service descriptor");
            if snapshot.status == "killed" {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "retired service did not finish cleanup: {snapshot:?}"
            );
            asupersync::time::sleep(asupersync::time::wall_now(), Duration::from_millis(10)).await;
        }
        let pid = rustix::process::Pid::from_raw(i32::try_from(pid).expect("pid fits i32"))
            .expect("positive child pid");
        assert!(
            rustix::process::test_kill_process(pid).is_err(),
            "service settlement must include actual child reap"
        );
    }

    #[cfg(unix)]
    #[test]
    fn dropped_sdk_shutdown_fences_services_before_waiting_for_session_lock() {
        let _lock = crate::hub::test_lock();
        for discard in [false, true] {
            let directory = tempdir().expect("tempdir");
            let handle = saving_handle(directory.path());
            let store = handle.session_store();
            let session_id = store.try_lock().unwrap().header.id.clone();
            let scope = handle
                .session
                .agent
                .shared_tools()
                .snapshot()
                .job_session_scope();
            let owner = scope.service_owner(session_id);
            let _cleanup = SdkHubOwnerCleanup(owner.clone());
            let launch = sdk_service_spec(directory.path(), "sdk-dropped-shutdown");
            let started = crate::hub::start(&owner, &launch).expect("start owned service");
            let pid = started.pid.expect("running child pid");

            run_async(async {
                let cx = crate::agent_cx::AgentCx::for_testing_with_io();
                let held_store =
                    asupersync::sync::OwnedMutexGuard::lock(Arc::clone(&store), cx.cx())
                        .await
                        .expect("hold session store");
                let mut closing: std::pin::Pin<
                    Box<dyn std::future::Future<Output = SessionResourceShutdown>>,
                > = if discard {
                    Box::pin(handle.discard_uncommitted_resources())
                } else {
                    Box::pin(handle.shutdown_owned_resources())
                };
                let first_poll = futures::poll!(closing.as_mut());
                if discard {
                    if let std::task::Poll::Ready(report) = first_poll {
                        assert!(report.completed_cleanly(), "{report:?}");
                    }
                } else {
                    assert!(first_poll.is_pending());
                }
                drop(closing);
                let stopped = crate::hub::describe(&owner, &launch.name).unwrap();
                assert!(
                    matches!(stopped.status.as_str(), "stopping" | "killed"),
                    "first poll must request stop before waiting for the store: {stopped:?}"
                );
                drop(held_store);

                let error = crate::hub::run_service_request(&scope, |_| Ok(()))
                    .await
                    .expect_err(
                        "retained registry scope must stay retired after shutdown is dropped",
                    );
                assert!(error.to_string().contains("PI_JOBS_SCOPE_CLOSED"));
                // Observe cleanup without issuing another stop, which would
                // conceal a missing retirement in the abandoned future.
                wait_for_sdk_service_reap(&owner, &launch.name, pid).await;
            });
        }
    }

    #[cfg(unix)]
    #[test]
    fn discarding_same_id_candidate_preserves_active_registry_services() {
        let _lock = crate::hub::test_lock();
        let directory = tempdir().expect("tempdir");
        let active = saving_handle(directory.path());
        let candidate = saving_handle(directory.path());
        run_async(async {
            let active_store = active.session_store();
            let path = {
                let mut session = active_store.try_lock().unwrap();
                session.save().await.expect("save original session");
                session.path.clone().expect("saved session path")
            };
            let reopened = Session::open(path.to_str().unwrap()).await.unwrap();
            let session_id = reopened.header.id.clone();
            *candidate.session_store().try_lock().unwrap() = reopened;
            let scope = active
                .session
                .agent
                .shared_tools()
                .snapshot()
                .job_session_scope();
            let active_owner = scope.service_owner(session_id.clone());
            let candidate_owner = candidate.session.agent.service_owner(session_id);
            assert_ne!(active_owner.instance_id(), candidate_owner.instance_id());
            let _active_cleanup = SdkHubOwnerCleanup(active_owner.clone());
            let _candidate_cleanup = SdkHubOwnerCleanup(candidate_owner.clone());
            let launch = sdk_service_spec(directory.path(), "sdk-same-session-service");
            let original = crate::hub::start(&active_owner, &launch).expect("active service");
            let prepared = crate::hub::start(&candidate_owner, &launch).expect("candidate service");

            assert!(
                candidate
                    .discard_uncommitted_resources()
                    .await
                    .completed_cleanly()
            );
            wait_for_sdk_service_reap(
                &candidate_owner,
                &launch.name,
                prepared.pid.expect("candidate child pid"),
            )
            .await;
            let retained = crate::hub::run_service_request(&scope, |request| {
                crate::hub::describe(request.service_owner(), "sdk-same-session-service")
            })
            .await
            .expect("original registry retains admission after same-ID candidate discard");
            assert_eq!(retained.pid, original.pid);
            assert_eq!(retained.status, "running");

            assert!(active.shutdown_owned_resources().await.completed_cleanly());
            wait_for_sdk_service_reap(
                &active_owner,
                &launch.name,
                original.pid.expect("original child pid"),
            )
            .await;
        });
    }

    #[cfg(unix)]
    struct SdkJobCleanup(String);

    #[cfg(unix)]
    impl Drop for SdkJobCleanup {
        fn drop(&mut self) {
            // Preserve a bounded cleanup path if a regression assertion fails.
            if let Ok(jobs) = crate::jobs::list(&self.0) {
                for job in jobs {
                    if job.status == crate::jobs::JobStatus::Running.as_str() {
                        let _ = crate::jobs::cancel(&self.0, &job.id);
                    }
                }
            }
            let _ = crate::jobs::take_completion_notices(&self.0);
        }
    }

    #[cfg(unix)]
    fn sdk_owned_test_jobs(
        scope: &crate::jobs::JobSessionScope,
        session_id: &str,
        directory: &Path,
    ) -> Vec<crate::jobs::JobSnapshot> {
        let hub = scope.agent_hub_for_session(session_id).expect("owned hub");
        let _scope = crate::agent_hub::enter_registry(hub);
        let shell = crate::jobs::spawn_background(
            session_id,
            directory,
            None,
            None,
            "sleep 300",
            Some(300),
            Some(directory),
        )
        .expect("owned shell job");
        let native = crate::jobs::spawn_owned_task(
            crate::jobs::admit_owned_task(session_id).expect("native admission"),
            "SDK native shutdown fixture",
            crate::agent_cx::AgentCx::for_testing_with_io(),
            Duration::from_secs(300),
            Some(directory),
            crate::text_completion::AuxiliaryPrivacySnapshot::from_privacy(
                crate::text_completion::AuxiliaryPrivacy::from_settings(None),
            ),
            futures::future::pending::<Result<crate::tools::ToolOutput>>(),
        )
        .expect("owned native job");
        vec![shell, native]
    }

    #[cfg(unix)]
    #[test]
    fn sdk_shutdown_and_discard_preserve_same_id_peer_jobs() {
        let _jobs = crate::jobs::process_test_guard();
        for discard in [false, true] {
            let directory = tempdir().expect("tempdir");
            let active = saving_handle(directory.path());
            let candidate = saving_handle(directory.path());
            run_async(async {
                let path = {
                    let store = active.session_store();
                    let mut session = store.try_lock().unwrap();
                    session.save().await.expect("save active session");
                    session.path.clone().expect("saved path")
                };
                let reopened = Session::open(path.to_str().unwrap()).await.unwrap();
                let session_id = reopened.header.id.clone();
                *candidate.session_store().try_lock().unwrap() = reopened;
                let _cleanup = SdkJobCleanup(session_id.clone());
                let active_scope = active.session.agent.job_session_scope();
                let candidate_scope = candidate.session.agent.job_session_scope();
                let candidate_hub = candidate_scope
                    .agent_hub_for_session(&session_id)
                    .expect("candidate hub");
                let active_jobs = sdk_owned_test_jobs(&active_scope, &session_id, directory.path());
                let candidate_jobs =
                    sdk_owned_test_jobs(&candidate_scope, &session_id, directory.path());

                let report = if discard {
                    // Discard has no persistence responsibility and must not
                    // wait on a same-file candidate's session store to retire it.
                    let candidate_store = candidate.session_store();
                    let held_store = candidate_store.try_lock().unwrap();
                    let report = asupersync::time::timeout(
                        asupersync::time::wall_now(),
                        Duration::from_secs(15),
                        candidate.discard_uncommitted_resources(),
                    )
                    .await
                    .expect("discard does not require a session lock");
                    drop(held_store);
                    report
                } else {
                    candidate.shutdown_owned_resources().await
                };
                assert!(report.completed_cleanly(), "{report:?}");
                for job in candidate_jobs {
                    let stopped = crate::jobs::wait(&session_id, &job.id, Duration::ZERO).unwrap();
                    assert_eq!(stopped.status, crate::jobs::JobStatus::Killed.as_str());
                }
                for job in &active_jobs {
                    let running = crate::jobs::wait(&session_id, &job.id, Duration::ZERO).unwrap();
                    assert_eq!(running.status, crate::jobs::JobStatus::Running.as_str());
                }
                {
                    let _scope = crate::agent_hub::enter_registry(candidate_hub);
                    assert!(crate::jobs::admit_owned_task(&session_id).is_err());
                    assert!(
                        crate::jobs::spawn_background(
                            &session_id,
                            directory.path(),
                            None,
                            None,
                            "printf must-not-launch",
                            Some(30),
                            Some(directory.path()),
                        )
                        .is_err()
                    );
                }
                assert!(active.shutdown_owned_resources().await.completed_cleanly());
                for job in active_jobs {
                    let stopped = crate::jobs::wait(&session_id, &job.id, Duration::ZERO).unwrap();
                    assert_eq!(stopped.status, crate::jobs::JobStatus::Killed.as_str());
                }
            });
        }
    }

    #[cfg(unix)]
    #[test]
    fn unified_transport_failed_save_still_stops_owned_jobs_and_retains_failure() {
        let _jobs = crate::jobs::process_test_guard();
        let directory = tempdir().expect("tempdir");
        let handle = saving_handle(directory.path());
        let peer = saving_handle(directory.path());
        let store = handle.session_store();
        let owner = store.try_lock().unwrap().header.id.clone();
        let peer_owner = peer.session_store().try_lock().unwrap().header.id.clone();
        let _cleanup = SdkJobCleanup(owner.clone());
        let _peer_cleanup = SdkJobCleanup(peer_owner.clone());
        let scope = handle.session.agent.job_session_scope();
        let peer_scope = peer.session.agent.job_session_scope();
        let hub = scope.agent_hub_for_session(&owner).unwrap();
        let owned_jobs = sdk_owned_test_jobs(&scope, &owner, directory.path());
        let peer_jobs = sdk_owned_test_jobs(&peer_scope, &peer_owner, directory.path());
        let mut transport = SessionTransport::InProcess(Box::new(handle));

        run_async(async {
            let path = {
                let mut session = store.try_lock().unwrap();
                session.save().await.expect("initial session save");
                let path = session.path.clone().unwrap();
                let blocked = directory.path().join("unwritable-session.jsonl");
                std::fs::create_dir(&blocked).expect("block later save");
                session.path = Some(blocked);
                session.set_autosave_durability_mode(
                    crate::session::AutosaveDurabilityMode::Strict,
                );
                session.append_session_info(Some("unsaved final mutation".to_string()));
                path
            };
            let before = std::fs::read(&path).unwrap();
            let failure = transport.shutdown().await.expect_err("save must fail");
            assert!(failure.to_string().contains("failed to flush session autosave"));
            assert!(transport.as_in_process_mut().is_none());
            assert!(transport.state().await.is_err());
            assert_eq!(std::fs::read(&path).unwrap(), before);
            for job in owned_jobs {
                let stopped = crate::jobs::wait(&owner, &job.id, Duration::ZERO).unwrap();
                assert_eq!(stopped.status, crate::jobs::JobStatus::Killed.as_str());
            }
            for job in &peer_jobs {
                let running = crate::jobs::wait(&peer_owner, &job.id, Duration::ZERO).unwrap();
                assert_eq!(running.status, crate::jobs::JobStatus::Running.as_str());
            }
            {
                let _scope = crate::agent_hub::enter_registry(hub);
                assert!(crate::jobs::admit_owned_task(&owner).is_err());
            }
            let repeated = transport.shutdown().await.expect_err("failure is retained");
            assert_eq!(repeated.to_string(), failure.to_string());

            assert!(peer.shutdown_owned_resources().await.completed_cleanly());
            for job in peer_jobs {
                let stopped = crate::jobs::wait(&peer_owner, &job.id, Duration::ZERO).unwrap();
                assert_eq!(stopped.status, crate::jobs::JobStatus::Killed.as_str());
            }
        });
    }

    #[cfg(unix)]
    #[test]
    fn dropped_sdk_shutdown_retires_jobs_before_waiting_for_the_store() {
        let _jobs = crate::jobs::process_test_guard();
        let directory = tempdir().expect("tempdir");
        let handle = saving_handle(directory.path());
        let store = handle.session_store();
        let session_id = store.try_lock().unwrap().header.id.clone();
        let _cleanup = SdkJobCleanup(session_id.clone());
        let scope = handle.session.agent.job_session_scope();
        let hub = scope.agent_hub_for_session(&session_id).unwrap();
        let jobs = sdk_owned_test_jobs(&scope, &session_id, directory.path());
        let mut transport = SessionTransport::InProcess(Box::new(handle));

        run_async(async {
            let held_store = store.try_lock().unwrap();
            let mut shutdown = Box::pin(transport.shutdown());
            assert!(futures::poll!(shutdown.as_mut()).is_pending());
            drop(shutdown);
            drop(held_store);
            assert!(transport.as_in_process_mut().is_none());
            assert!(transport.state().await.is_err());
            let failure = transport
                .shutdown()
                .await
                .expect_err("abandoned shutdown cannot claim completion");
            assert!(failure.to_string().contains("completion is unconfirmed"));
            for job in jobs {
                let stopped =
                    crate::jobs::wait_async(&session_id, &job.id, Duration::from_secs(10))
                        .await
                        .expect("shutdown cancellation continues after future drop");
                assert_eq!(stopped.status, crate::jobs::JobStatus::Killed.as_str());
            }
            let _scope = crate::agent_hub::enter_registry(hub);
            assert!(crate::jobs::admit_owned_task(&session_id).is_err());
            assert!(
                crate::jobs::spawn_background(
                    &session_id,
                    directory.path(),
                    None,
                    None,
                    "printf must-not-launch",
                    Some(30),
                    Some(directory.path()),
                )
                .is_err()
            );
        });
    }

    #[cfg(unix)]
    #[test]
    fn shutdown_stops_background_jobs_owned_by_the_session() {
        let _jobs = crate::jobs::process_test_guard();
        let tmp = tempdir().expect("tempdir");
        let (warnings, session_id, job_id) = run_async(async {
            let handle = create_agent_session(hermetic_session_options(tmp.path()))
                .await
                .expect("create session");
            let cx = crate::agent_cx::AgentCx::for_request();
            let session_id = handle
                .session
                .session
                .lock(cx.cx())
                .await
                .expect("lock session")
                .header
                .id
                .clone();
            let _cleanup = SdkJobCleanup(session_id.clone());
            let job = {
                let hub = handle
                    .session
                    .agent
                    .job_session_scope()
                    .agent_hub_for_session(&session_id)
                    .expect("owned hub");
                let _scope = crate::agent_hub::enter_registry(hub);
                crate::jobs::spawn_background(
                    &session_id,
                    tmp.path(),
                    None,
                    None,
                    "sleep 300",
                    Some(300),
                    Some(tmp.path()),
                )
                .expect("spawn session-owned background job")
            };
            let warnings = handle.shutdown_owned_resources().await;
            (warnings, session_id, job.id)
        });

        assert!(
            warnings.is_empty(),
            "clean session shutdown must not report warnings: {warnings:?}"
        );
        let jobs = crate::jobs::list(&session_id).expect("list session jobs");
        assert!(jobs.iter().any(|job| {
            job.id == job_id && job.status == crate::jobs::JobStatus::Killed.as_str()
        }));
        let _ = crate::jobs::take_completion_notices(&session_id);
    }

    struct SdkRecordingUiHandler {
        prompts: Mutex<Vec<ExtensionUiRequest>>,
    }

    #[async_trait::async_trait]
    impl ExtensionUiHandler for SdkRecordingUiHandler {
        async fn request_ui(
            &self,
            request: ExtensionUiRequest,
        ) -> Result<Option<ExtensionUiResponse>> {
            let id = request.id.clone();
            self.prompts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(request);
            Ok(Some(ExtensionUiResponse {
                id,
                value: Some(Value::Bool(true)),
                cancelled: false,
            }))
        }
    }

    struct StartupCostProbe {
        budget: crate::cost::CostBudget,
        observed: Mutex<Vec<PathBuf>>,
    }

    #[async_trait::async_trait]
    impl ExtensionUiHandler for StartupCostProbe {
        async fn request_ui(
            &self,
            request: ExtensionUiRequest,
        ) -> Result<Option<ExtensionUiResponse>> {
            let path = request.payload["message"]
                .as_str()
                .ok_or_else(|| Error::session("startup did not expose a saved session"))?;
            let saved = Session::open(path).await?;
            let before = crate::cost::recorded_spend(&saved)?;
            // Settle startup work through the actual shared account while no
            // user turn, shutdown, or explicit SDK save has occurred.
            self.budget.record(0.25)?;
            let after = crate::cost::recorded_spend(&saved)?;
            if (after - before - 0.25).abs() > f64::EPSILON {
                return Err(Error::session("startup bill has no durable cost journal"));
            }
            self.observed.lock().unwrap().push(PathBuf::from(path));
            Ok(Some(ExtensionUiResponse {
                id: request.id,
                value: Some(Value::Bool(true)),
                cancelled: false,
            }))
        }
    }

    #[test]
    fn saved_sdk_startup_activates_cost_journal_before_extensions_or_first_prompt() {
        for with_extension in [false, true] {
            let tmp = tempdir().expect("tempdir");
            let budget = crate::cost::CostBudget::new(None, Some(5.0), 0.0).unwrap();
            let probe = Arc::new(StartupCostProbe {
                budget: budget.clone(),
                observed: Mutex::new(Vec::new()),
            });
            let mut options = SessionOptions {
                no_session: false,
                session_dir: Some(tmp.path().join("sessions")),
                enabled_tools: Some(Vec::new()),
                no_context_files: true,
                cost_budget: Some(budget.clone()),
                ..hermetic_session_options(tmp.path())
            };
            if with_extension {
                let extension = tmp.path().join("startup-cost.mjs");
                std::fs::write(
                    &extension,
                    r#"
export default function init(pi) {
    pi.on("startup", async (_event, ctx) => {
        await ctx.ui.confirm("Inspect startup cost source", ctx.sessionManager.getSessionFile());
    });
}
"#,
                )
                .unwrap();
                options.extension_paths = vec![extension];
                options.extension_ui_handler = Some(probe.clone());
                options.persist_extension_permissions = false;
            }
            run_async(async {
                let handle = create_agent_session(options).await.unwrap();
                let store = handle.session_store();
                let (path, session_id, provider, model) = {
                    let stored = store.try_lock().unwrap();
                    assert!(stored.to_messages_for_current_path().is_empty());
                    (
                        stored.path.clone().expect("startup checkpoint path"),
                        stored.header.id.clone(),
                        stored.header.provider.clone(),
                        stored.header.model_id.clone(),
                    )
                };
                assert!(path.is_file());
                let checkpoint_bytes = std::fs::read(&path).unwrap();
                if with_extension {
                    assert_eq!(
                        probe.observed.lock().unwrap().as_slice(),
                        std::slice::from_ref(&path)
                    );
                } else {
                    budget.record(0.25).unwrap();
                }
                assert_eq!(std::fs::read(&path).unwrap(), checkpoint_bytes);
                let saved = Session::open(path.to_str().unwrap()).await.unwrap();
                assert!((crate::cost::recorded_spend(&saved).unwrap() - 0.25).abs() < f64::EPSILON);
                assert!(handle.shutdown_owned_resources().await.completed_cleanly());

                // A resumed handle installs its own writer without changing
                // the selected model or losing pre-prompt startup charges.
                let resumed = create_agent_session(SessionOptions {
                    no_session: false,
                    session_path: Some(path.clone()),
                    session_dir: Some(tmp.path().join("sessions")),
                    max_cost: Some(5.0),
                    no_context_files: true,
                    ..hermetic_session_options(tmp.path())
                })
                .await
                .unwrap();
                let resumed_budget = resumed.session().agent.cost_budget().unwrap();
                assert!(!resumed_budget.same_tree(&budget));
                resumed_budget.record(0.5).unwrap();
                let saved = Session::open(path.to_str().unwrap()).await.unwrap();
                assert!((crate::cost::recorded_spend(&saved).unwrap() - 0.75).abs() < f64::EPSILON);
                assert_eq!(saved.header.id, session_id);
                assert_eq!(saved.header.provider, provider);
                assert_eq!(saved.header.model_id, model);
                assert!(resumed.shutdown_owned_resources().await.completed_cleanly());
            });
        }
    }

    #[test]
    fn failed_sdk_startup_checkpoint_prevents_extension_dispatch() {
        let tmp = tempdir().expect("tempdir");
        let blocked = tmp.path().join("not-a-directory");
        std::fs::write(&blocked, "retain this file").unwrap();
        let extension = tmp.path().join("must-not-start.mjs");
        std::fs::write(
            &extension,
            r#"
export default function init(pi) {
    pi.on("startup", async (_event, ctx) => {
        await ctx.ui.confirm("Unexpected startup", "The initial checkpoint should fail first");
    });
}
"#,
        )
        .unwrap();
        for with_extension in [false, true] {
            let budget = crate::cost::CostBudget::new(None, Some(5.0), 0.0).unwrap();
            let handler = Arc::new(SdkRecordingUiHandler {
                prompts: Mutex::new(Vec::new()),
            });
            let options = SessionOptions {
                no_session: false,
                session_dir: Some(blocked.clone()),
                no_context_files: true,
                enabled_tools: Some(Vec::new()),
                cost_budget: Some(budget.clone()),
                extension_paths: if with_extension {
                    vec![extension.clone()]
                } else {
                    Vec::new()
                },
                extension_ui_handler: Some(handler.clone()),
                persist_extension_permissions: false,
                ..hermetic_session_options(tmp.path())
            };
            let result = run_async(create_agent_session(options));
            assert!(matches!(result, Err(ref error) if error.is_session_persistence()));
            assert!(handler.prompts.lock().unwrap().is_empty());
            assert!(matches!(budget.admit(), Err(Error::Session(_))));
            assert_eq!(
                std::fs::read_to_string(&blocked).unwrap(),
                "retain this file"
            );
        }
    }

    #[test]
    fn sdk_startup_keeps_unbudgeted_and_ephemeral_sessions_unsaved() {
        for (no_session, budgeted) in [(false, false), (true, true)] {
            let tmp = tempdir().expect("tempdir");
            let sessions = tmp.path().join("sessions");
            let options = SessionOptions {
                no_session,
                session_dir: Some(sessions.clone()),
                no_context_files: true,
                max_cost: budgeted.then_some(5.0),
                ..hermetic_session_options(tmp.path())
            };
            let handle = run_async(create_agent_session(options)).unwrap();
            assert!(handle.session_store().try_lock().unwrap().path.is_none());
            assert!(!sessions.exists());
            assert_eq!(handle.session().agent.cost_budget().is_some(), budgeted);
            assert!(run_async(handle.shutdown_owned_resources()).completed_cleanly());
        }
    }

    #[test]
    fn create_agent_session_wires_extension_ui_handler_before_startup() {
        let tmp = tempdir().expect("tempdir");
        let ext_path = tmp.path().join("noop_ext.js");
        std::fs::write(
            &ext_path,
            r#"
export default function init(pi) {
    pi.on("startup", async (_event, ctx) => {
        await ctx.ui.confirm("Startup prompt", "Allow startup initialization?");
    });
}
"#,
        )
        .expect("write extension");

        let handler = Arc::new(SdkRecordingUiHandler {
            prompts: Mutex::new(Vec::new()),
        });
        let options = SessionOptions {
            extension_paths: vec![ext_path],
            extension_ui_handler: Some(handler.clone()),
            persist_extension_permissions: false,
            ..hermetic_session_options(tmp.path())
        };

        let handle = run_async(create_agent_session(options)).expect("create session");
        let manager = handle.extension_manager().expect("extensions loaded");
        assert!(
            !manager.policy_prompt_persistence(),
            "persist_extension_permissions: false must scope decisions to the session"
        );

        {
            let prompts = handler
                .prompts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(
                prompts.len(),
                1,
                "the UI bridge must be installed before the startup hook runs"
            );
            assert_eq!(prompts[0].method, "confirm");
            assert_eq!(prompts[0].payload["title"], "Startup prompt");
        }

        let response = run_async(async {
            manager
                .request_ui(ExtensionUiRequest::new(
                    "",
                    "confirm",
                    serde_json::json!({ "title": "Allow?", "message": "capability" }),
                ))
                .await
        })
        .expect("request_ui")
        .expect("handler response");
        assert_eq!(response.value, Some(Value::Bool(true)));

        let prompts = handler
            .prompts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(prompts.len(), 2, "handler must receive both UI requests");
        assert_eq!(prompts[1].method, "confirm");
    }

    // =====================================================================
    // Tool factory function tests
    // =====================================================================

    #[test]
    fn create_read_tool_has_correct_name() {
        let tmp = tempdir().expect("tempdir");
        let tool = super::create_read_tool(tmp.path());
        assert_eq!(tool.name(), "read");
        assert!(!tool.description().is_empty());
        let params = tool.parameters();
        assert!(params.is_object(), "parameters should be a JSON object");
    }

    #[test]
    fn create_bash_tool_has_correct_name() {
        let tmp = tempdir().expect("tempdir");
        let tool = super::create_bash_tool(tmp.path());
        assert_eq!(tool.name(), "bash");
        assert!(!tool.description().is_empty());
    }

    #[test]
    fn create_edit_tool_has_correct_name() {
        let tmp = tempdir().expect("tempdir");
        let tool = super::create_edit_tool(tmp.path());
        assert_eq!(tool.name(), "edit");
    }

    #[test]
    fn create_write_tool_has_correct_name() {
        let tmp = tempdir().expect("tempdir");
        let tool = super::create_write_tool(tmp.path());
        assert_eq!(tool.name(), "write");
    }

    #[test]
    fn create_grep_tool_has_correct_name() {
        let tmp = tempdir().expect("tempdir");
        let tool = super::create_grep_tool(tmp.path());
        assert_eq!(tool.name(), "grep");
    }

    #[test]
    fn create_find_tool_has_correct_name() {
        let tmp = tempdir().expect("tempdir");
        let tool = super::create_find_tool(tmp.path());
        assert_eq!(tool.name(), "find");
    }

    #[test]
    fn create_ls_tool_has_correct_name() {
        let tmp = tempdir().expect("tempdir");
        let tool = super::create_ls_tool(tmp.path());
        assert_eq!(tool.name(), "ls");
    }

    #[test]
    fn create_all_tools_returns_eight() {
        let tmp = tempdir().expect("tempdir");
        let tools = super::create_all_tools(tmp.path());
        assert_eq!(tools.len(), 8, "should create all 8 built-in tools");

        let names: Vec<&str> = tools.iter().map(|t| t.name()).collect();
        for expected in BUILTIN_TOOL_NAMES {
            assert!(names.contains(expected), "missing tool: {expected}");
        }
    }

    #[test]
    fn tool_to_definition_preserves_schema() {
        let tmp = tempdir().expect("tempdir");
        let tool = super::create_read_tool(tmp.path());
        let def = super::tool_to_definition(tool.as_ref());
        assert_eq!(def.name, "read");
        assert!(!def.description.is_empty());
        assert!(def.parameters.is_object());
        assert!(
            def.parameters.get("properties").is_some(),
            "schema should have properties"
        );
    }

    #[test]
    fn all_tool_definitions_returns_eight_schemas() {
        let tmp = tempdir().expect("tempdir");
        let defs = super::all_tool_definitions(tmp.path());
        assert_eq!(defs.len(), 8);

        for def in &defs {
            assert!(!def.name.is_empty());
            assert!(!def.description.is_empty());
            assert!(def.parameters.is_object());
        }
    }

    #[test]
    fn builtin_tool_names_matches_create_all() {
        let tmp = tempdir().expect("tempdir");
        let tools = super::create_all_tools(tmp.path());
        let names: Vec<&str> = tools.iter().map(|t| t.name()).collect();
        assert_eq!(
            names.as_slice(),
            BUILTIN_TOOL_NAMES,
            "create_all_tools order should match BUILTIN_TOOL_NAMES"
        );
    }

    #[test]
    fn tool_registry_from_factory_tools() {
        let tmp = tempdir().expect("tempdir");
        let tools = super::create_all_tools(tmp.path());
        let registry = ToolRegistry::from_tools(tools);
        assert!(registry.get("read").is_some());
        assert!(registry.get("bash").is_some());
        assert!(registry.get("nonexistent").is_none());
    }

    #[test]
    fn set_session_name_records_session_info_entry() {
        let tmp = tempdir().expect("tempdir");
        let options = hermetic_session_options(tmp.path());

        let mut handle = run_async(create_agent_session(options)).expect("create session");
        run_async(handle.set_session_name("renamed-by-sdk")).expect("set session name");

        let info_entries = run_async(async {
            let cx = crate::agent_cx::AgentCx::for_request();
            let guard = handle
                .session()
                .session
                .lock(cx.cx())
                .await
                .expect("lock session");
            guard
                .entries_for_current_path()
                .iter()
                .filter_map(|entry| match entry {
                    crate::session::SessionEntry::SessionInfo(info) => info.name.clone(),
                    _ => None,
                })
                .collect::<Vec<_>>()
        });
        assert_eq!(info_entries, vec!["renamed-by-sdk".to_string()]);
    }

    #[test]
    fn max_tokens_defaults_to_registry_value_and_set_overrides() {
        let tmp = tempdir().expect("tempdir");
        let options = hermetic_session_options(tmp.path());

        let mut handle = run_async(create_agent_session(options)).expect("create session");
        // The session now seeds `max_tokens` from the model registry's
        // configured `maxTokens` so the value users set in `models.json`
        // actually takes effect (instead of falling back to the provider's
        // hardcoded per-request default).
        let seeded = handle.max_tokens();
        assert!(
            seeded.is_some_and(|n| n > 0),
            "expected max_tokens to be seeded from the registry, got {seeded:?}"
        );

        handle.set_max_tokens(Some(32_000));
        assert_eq!(handle.max_tokens(), Some(32_000));
        assert_eq!(
            handle.session().agent.stream_options().max_tokens,
            Some(32_000)
        );

        // Embedders can still fall back to the provider default explicitly.
        handle.set_max_tokens(None);
        assert_eq!(handle.max_tokens(), None);
    }

    /// Keep registry identity while observing the options at the request boundary.
    struct MaxTokensRecordingProvider {
        identity: Arc<dyn Provider>,
        requests: Arc<Mutex<Vec<Option<u32>>>>,
    }

    #[async_trait::async_trait]
    impl Provider for MaxTokensRecordingProvider {
        fn name(&self) -> &str {
            self.identity.name()
        }

        fn api(&self) -> &str {
            self.identity.api()
        }

        fn model_id(&self) -> &str {
            self.identity.model_id()
        }

        async fn stream(
            &self,
            _context: &ProviderContext<'_>,
            options: &StreamOptions,
        ) -> Result<std::pin::Pin<Box<dyn futures::Stream<Item = Result<StreamEvent>> + Send>>>
        {
            self.requests.lock().unwrap().push(options.max_tokens);
            let message = crate::model::AssistantMessage {
                content: vec![crate::model::ContentBlock::Text(
                    crate::model::TextContent::new("recorded request cap"),
                )],
                api: self.api().to_string(),
                provider: self.name().to_string(),
                model: self.model_id().to_string(),
                stop_reason: crate::model::StopReason::Stop,
                ..Default::default()
            };
            Ok(Box::pin(futures::stream::iter(vec![Ok(
                StreamEvent::Done {
                    reason: crate::model::StopReason::Stop,
                    message,
                },
            )])))
        }
    }

    fn record_max_tokens(handle: &mut AgentSessionHandle) -> Arc<Mutex<Vec<Option<u32>>>> {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let provider = MaxTokensRecordingProvider {
            identity: handle.session.agent.provider(),
            requests: Arc::clone(&requests),
        };
        handle.session.agent.set_provider(Arc::new(provider));
        requests
    }

    #[test]
    fn max_tokens_override_reaches_prompts_continuations_and_model_changes() {
        // The untouched case must follow registry updates; explicit None must
        // remain a provider-default request rather than become a registry cap.
        for (explicit, cap) in [(false, None), (true, Some(32_000)), (true, None)] {
            let dir = tempdir().expect("tempdir");
            run_async(async {
                let mut handle = create_agent_session(hermetic_session_options(dir.path()))
                    .await
                    .expect("create session");
                if explicit {
                    handle.set_max_tokens(cap);
                }
                let expected_initial = handle.max_tokens();
                let requests = record_max_tokens(&mut handle);
                handle.continue_turn(|_| {}).await.expect("continue");
                handle.prompt("first prompt", |_| {}).await.expect("prompt");
                assert_eq!(
                    *requests.lock().unwrap(),
                    vec![expected_initial, expected_initial],
                    "every public turn must retain the configured request cap"
                );

                let existing_registry = handle.session.model_registry().unwrap();
                let mut current = existing_registry.find("openai", "gpt-4o").unwrap();
                current.model.max_tokens = 1_536;
                let mut next = existing_registry.find("openai", "gpt-4o-mini").unwrap();
                next.model.max_tokens = 3_072;
                let registry =
                    crate::models::ModelRegistry::from_entries_for_tests(vec![current, next]);
                handle.session.set_model_registry(registry);
                handle
                    .prompt("refreshed catalog", |_| {})
                    .await
                    .expect("refresh");
                let expected_refreshed = if explicit { cap } else { Some(1_536) };
                assert_eq!(requests.lock().unwrap().last(), Some(&expected_refreshed));
                assert_eq!(handle.max_tokens(), expected_refreshed);

                handle
                    .set_model("openai", "gpt-4o-mini")
                    .await
                    .expect("switch model");
                let expected_switched = if explicit { cap } else { Some(3_072) };
                assert_eq!(handle.max_tokens(), expected_switched);
                let switched_requests = record_max_tokens(&mut handle);
                handle
                    .prompt("new model", |_| {})
                    .await
                    .expect("switched prompt");
                assert_eq!(*switched_requests.lock().unwrap(), vec![expected_switched]);

                handle.set_max_tokens(Some(64_000));
                handle
                    .prompt("updated cap", |_| {})
                    .await
                    .expect("updated prompt");
                assert_eq!(
                    switched_requests.lock().unwrap().last(),
                    Some(&Some(64_000))
                );
            });
        }
    }

    #[test]
    fn max_tokens_override_survives_failover_and_primary_restoration() {
        for cap in [Some(32_000), None] {
            let (handle, _calls) =
                flaky_handle_as(usize::MAX, "anthropic", "claude-3-5-haiku-latest");
            let mut handle = with_chain_cooldown(
                handle.with_retry(Some(crate::failover::RetryPolicy {
                    max_retries: 1,
                    max_failovers_per_turn: 1,
                    model_fallback: true,
                    fallback_on: crate::failover::FallbackOn::Any,
                    base_delay_ms: 1,
                    max_delay_ms: 1,
                })),
                "openai/gpt-4o-mini",
                0,
            );
            handle.set_max_tokens(cap);
            let _ = run_async(handle.prompt("trigger failover", |_| {}));
            assert_eq!(handle.model().1, "gpt-4o-mini");
            assert_eq!(
                handle.max_tokens(),
                cap,
                "fallback retains the host override"
            );

            let (_seen, shared) = restore_recorder();
            run_async(handle.maybe_restore_primary(&shared, None)).expect("restore primary");
            assert_eq!(handle.model().1, "claude-3-5-haiku-latest");
            assert_eq!(
                handle.max_tokens(),
                cap,
                "restoration retains the host override"
            );
            let requests = record_max_tokens(&mut handle);
            run_async(handle.prompt("restored primary", |_| {})).expect("restored prompt");
            assert_eq!(*requests.lock().unwrap(), vec![cap]);
        }
    }

    #[test]
    fn empty_default_tool_registry_disables_configured_builtins() {
        let tmp = tempdir().expect("tempdir"); // ubs:ignore[rust.ownership.unwrap-expect] -- Fixture setup must succeed.
        let config: Config = serde_json::from_value(
            serde_json::json!({ // ubs:ignore[rust.ownership.unwrap-expect] -- Fixture settings must deserialize.
                "askPolicy": "recommended",
                "memory": {"backend": "local"},
                "media": {
                    "enableInspectImage": true,
                    "enableReadMedia": true,
                    "enableGenerateImage": true,
                    "enableTts": true
                },
                "computer": {"enableComputer": true},
                "browser": {"enableBrowser": true}
            }),
        )
        .expect("configured builtins");
        let registry = default_tool_registry(&[], tmp.path(), &config);
        assert!(registry.tools().is_empty()); // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.

        // The host still owns its configured picker, even with no model tools.
        let picker = registry.host_ask_tool();
        let output = run_async(crate::tools::Tool::execute(
            // ubs:ignore[rust.ownership.unwrap-expect] -- Fixture host picker must execute.
            &picker,
            "host-picker",
            serde_json::json!({
                "questions": [{
                    "question": "Choose a host action",
                    "recommended": 0,
                    "options": [{"label": "Continue"}, {"label": "Wait"}]
                }]
            }),
            None,
        ))
        .expect("configured host picker remains usable");
        assert!(!output.is_error); // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.
        assert_eq!(
            // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.
            output
                .details
                .as_ref()
                .and_then(|details| details.get("autoAnswered"))
                .and_then(Value::as_bool),
            Some(true)
        );
    }

    #[test]
    fn sdk_no_builtins_keeps_explicit_extension_tools_executable() {
        let tmp = tempdir().expect("tempdir"); // ubs:ignore[rust.ownership.unwrap-expect] -- Fixture setup must succeed.
        let extension_path = tmp.path().join("kept_custom.js");
        std::fs::write(
            // ubs:ignore[rust.ownership.unwrap-expect] -- Fixture extension must be written.
            &extension_path,
            r#"
export default function init(pi) {
    pi.registerTool({
        name: "sdk_kept_custom",
        label: "Custom tool",
        description: "Explicitly configured extension tool",
        parameters: { type: "object", properties: {} },
        execute: async () => ({
            content: [{ type: "text", text: "kept custom tool" }],
            isError: false
        })
    });
}
"#,
        )
        .expect("write custom extension");
        let options = SessionOptions {
            enabled_tools: Some(Vec::new()),
            extension_paths: vec![extension_path],
            extension_policy: Some("safe".to_string()),
            persist_extension_permissions: false,
            ..hermetic_session_options(tmp.path())
        };

        run_async(async {
            let handle = create_agent_session(options) // ubs:ignore[rust.ownership.unwrap-expect] -- Fixture session must open.
                .await
                .expect("create session");
            assert!(handle.ask_tool().is_some()); // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.
            let registry = handle.session().agent.shared_tools().snapshot();
            let names: Vec<_> = registry.tools().iter().map(|tool| tool.name()).collect();
            assert_eq!(names, ["sdk_kept_custom"]); // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.

            let output = registry // ubs:ignore[rust.ownership.unwrap-expect] -- Fixture extension must be registered and executable.
                .get("sdk_kept_custom")
                .expect("explicit extension remains registered")
                .execute("custom-call", serde_json::json!({}), None)
                .await
                .expect("execute explicit extension");
            assert!(!output.is_error); // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.
            let text: Vec<_> = output
                .content
                .iter()
                .filter_map(|content| match content {
                    crate::model::ContentBlock::Text(text) => Some(text.text.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(text, ["kept custom tool"]); // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.
            let shutdown = handle.shutdown_owned_resources().await;
            assert!(shutdown.completed_cleanly()); // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.
        });
    }

    const SDK_DYNAMIC_TOOL_NAMES: [&str; 5] = [
        "sdk_dynamic_default",
        "sdk_dynamic_discoverable",
        "sdk_dynamic_essential",
        "sdk_dynamic_off",
        "sdk_dynamic_project",
    ];

    fn sdk_dynamic_tool_text(output: &ToolOutput) -> &str {
        let [ContentBlock::Text(text)] = output.content.as_slice() else {
            panic!("expected one text result, got {output:?}");
        };
        &text.text
    }

    #[allow(clippy::too_many_lines)]
    async fn assert_sdk_dynamic_tool_exposure(
        handle: &mut AgentSessionHandle,
        expected_registry: &[&str],
        expected_schema: &[&str],
        expected_discovery: &[&str],
        explicit_builtins: Option<&[&str]>,
    ) {
        let sorted = |mut names: Vec<String>| {
            names.sort_unstable();
            names
        };
        let expected = |names: &[&str]| sorted(names.iter().map(ToString::to_string).collect());
        let registry = handle.session().agent.shared_tools().snapshot();
        assert_eq!(
            sorted(
                registry
                    .tools()
                    .iter()
                    .map(|tool| tool.name())
                    .filter(|name| name.starts_with("sdk_dynamic_"))
                    .map(str::to_string)
                    .collect()
            ),
            expected(expected_registry),
            "the live registry must obey both configured modes and extension activation"
        );
        // This is the same filtered context used for the next provider request.
        // Reading it also primes the cache before the next setActiveTools swap.
        let context = handle.session_mut().agent.request_context_json();
        assert_eq!(
            sorted(
                context["tools"]
                    .as_array()
                    .expect("provider tool schemas")
                    .iter()
                    .filter_map(|tool| tool["name"].as_str())
                    .filter(|name| name.starts_with("sdk_dynamic_"))
                    .map(str::to_string)
                    .collect()
            ),
            expected(expected_schema),
            "essential and unconfigured extension tools belong in the provider schema"
        );
        assert_eq!(
            sorted(
                registry
                    .discoverable_index()
                    .into_iter()
                    .map(|(name, _)| name)
                    .filter(|name| name.starts_with("sdk_dynamic_"))
                    .collect()
            ),
            expected(expected_discovery)
        );
        if let Some(names) = explicit_builtins {
            assert_eq!(
                sorted(
                    registry
                        .tools()
                        .iter()
                        .filter(|tool| {
                            tool.origin() == crate::tools::ToolOrigin::BuiltIn
                                && tool.name() != "xdev"
                        })
                        .map(|tool| tool.name().to_string())
                        .collect()
                ),
                expected(names),
                "extension changes cannot expand the explicit built-in selection"
            );
        }
        if let Some(xdev) = registry.get("xdev") {
            let list = xdev
                .execute("dynamic-list", serde_json::json!({"action":"list"}), None)
                .await
                .expect("list currently discoverable tools");
            assert!(!list.is_error);
            for name in SDK_DYNAMIC_TOOL_NAMES {
                let discoverable = expected_discovery.contains(&name);
                assert_eq!(
                    sdk_dynamic_tool_text(&list)
                        .lines()
                        .any(|line| line.starts_with(&format!("- {name}: "))),
                    discoverable,
                    "xdev list must reflect the current registration of {name}"
                );
                let description = xdev
                    .execute(
                        "dynamic-describe",
                        serde_json::json!({"action":"describe","name":name}),
                        None,
                    )
                    .await
                    .expect("describe current discoverable tool");
                assert_eq!(description.is_error, !discoverable, "xdev describe {name}");
                if discoverable {
                    let definition: Value =
                        serde_json::from_str(sdk_dynamic_tool_text(&description))
                            .expect("xdev description JSON");
                    assert_eq!(definition["name"], name);
                    assert_eq!(
                        definition["description"],
                        format!("{name} fixture description")
                    );
                    assert_eq!(
                        definition["parameters"]["properties"]["value"]["type"],
                        "string"
                    );
                    assert_eq!(definition["tier"], "discoverable");
                }
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sdk_extension_load_modes_survive_startup_and_active_tool_changes() {
        let cases: &[(&str, bool, Option<&[&str]>, bool)] = &[
            ("loadMode", true, Some(&["read"]), false),
            ("load_mode", false, None, false),
            ("loadMode", true, Some(&[]), false),
            ("load_mode", true, Some(&["read"]), true),
        ];
        for &(setting, trusted, explicit_builtins, xdev_off) in cases {
            let mut modes = serde_json::json!({
                "sdk_dynamic_off":"off",
                "sdk_dynamic_essential":"essential",
                "sdk_dynamic_discoverable":"discoverable",
                "sdk_dynamic_project":"essential"
            });
            if xdev_off {
                modes["xdev"] = serde_json::json!("off");
            }
            let global = serde_json::json!({"tools":{(setting):modes}}).to_string();
            let project_setting = if setting == "loadMode" {
                "load_mode"
            } else {
                "loadMode"
            };
            let project = serde_json::json!({
                "tools":{(project_setting):{"sdk_dynamic_project":"off"}}
            })
            .to_string();
            let (directory, mut options) = guarded_settings_fixture(trusted, &global, &project);
            // An explicit external extension does not alter the project resource
            // bytes whose trust was captured by guarded_settings_fixture.
            let extension_path = directory.path().join("dynamic-load-modes.mjs");
            std::fs::write(
                &extension_path,
                r#"export default function init(pi) {
  for (const name of [
    "sdk_dynamic_default", "sdk_dynamic_discoverable", "sdk_dynamic_essential",
    "sdk_dynamic_off", "sdk_dynamic_project"
  ]) {
    pi.registerTool({
      name, label: name, description: name + " fixture description",
      parameters: {type: "object", properties: {value: {type: "string"}}},
      execute: async (_callId, input) => ({
        content: [{type: "text", text: name + ":" + input.value}], isError: false
      })
    });
  }
  pi.registerCommand("sdk-dynamic-active", {
    description: "Change extension tool activation",
    handler: async (args) => {
      await pi.events("setActiveTools", {tools: JSON.parse(args)});
      return {display: "updated"};
    }
  });
}
"#,
            )
            .expect("write explicit extension fixture");
            options.enabled_tools =
                explicit_builtins.map(|names| names.iter().map(ToString::to_string).collect());
            if explicit_builtins.is_some() {
                options.tool_factory = Some(Arc::new(ExplicitBuiltinTools));
            }
            options.extension_paths = vec![extension_path];
            options.extension_policy = Some("safe".to_string());
            options.persist_extension_permissions = false;
            let dispatcher_allowed =
                !xdev_off && explicit_builtins.is_none_or(|names| !names.is_empty());
            let mut schema = vec!["sdk_dynamic_default", "sdk_dynamic_essential"];
            if !trusted {
                schema.push("sdk_dynamic_project");
            }
            let mut registered = schema.clone();
            registered.push("sdk_dynamic_discoverable");
            run_async(async {
                let mut handle = create_agent_session(options)
                    .await
                    .expect("start extension SDK session");
                let manager = handle
                    .extension_manager()
                    .expect("loaded extension manager")
                    .clone();
                assert_eq!(handle.has_tool("xdev"), dispatcher_allowed);
                assert_sdk_dynamic_tool_exposure(
                    &mut handle,
                    &registered,
                    &schema,
                    &["sdk_dynamic_discoverable"],
                    explicit_builtins,
                )
                .await;
                {
                    let registry = handle.session().agent.shared_tools().snapshot();
                    let output = registry
                        .get("sdk_dynamic_essential")
                        .expect("essential extension tool")
                        .execute(
                            "dynamic-execute",
                            serde_json::json!({"value":"ready"}),
                            None,
                        )
                        .await
                        .expect("execute essential extension tool");
                    assert!(!output.is_error);
                    assert_eq!(
                        sdk_dynamic_tool_text(&output),
                        "sdk_dynamic_essential:ready"
                    );
                }
                let narrowed = serde_json::json!([
                    "sdk_dynamic_default",
                    "sdk_dynamic_essential",
                    "sdk_dynamic_off"
                ])
                .to_string();
                let result = manager
                    .execute_command("sdk-dynamic-active", &narrowed, 5000)
                    .await
                    .expect("shelve discoverable extension tool");
                assert_eq!(result["display"], "updated");
                assert_sdk_dynamic_tool_exposure(
                    &mut handle,
                    &["sdk_dynamic_default", "sdk_dynamic_essential"],
                    &["sdk_dynamic_default", "sdk_dynamic_essential"],
                    &[],
                    explicit_builtins,
                )
                .await;
                let restored =
                    serde_json::to_string(&SDK_DYNAMIC_TOOL_NAMES).expect("requested tools");
                manager
                    .execute_command("sdk-dynamic-active", &restored, 5000)
                    .await
                    .expect("restore admitted extension tools");
                assert_eq!(handle.has_tool("xdev"), dispatcher_allowed);
                assert_sdk_dynamic_tool_exposure(
                    &mut handle,
                    &registered,
                    &schema,
                    &["sdk_dynamic_discoverable"],
                    explicit_builtins,
                )
                .await;
                assert!(handle.shutdown_owned_resources().await.completed_cleanly());
            });
        }
    }

    #[test]
    fn reopened_sessions_restore_selected_branch_plan_restrictions_without_approval() {
        run_async(async {
            for saved_mode in [
                "planning",
                "pending_approval",
                "approved",
                "rejected",
                "off",
            ] {
                let tmp = tempdir().expect("session workspace");
                let mut stored = Session::create_with_dir(Some(tmp.path().join("sessions")));
                stored.header.cwd = tmp.path().display().to_string();
                stored.header.provider = Some("openai".to_string());
                stored.header.model_id = Some("gpt-4o".to_string());
                let root = stored.append_custom_entry("root".to_string(), None);
                let selected = stored.append_custom_entry(
                    "plan_mode".to_string(),
                    Some(serde_json::json!({"mode": saved_mode})),
                );
                assert!(stored.navigate_to(&root));
                // A physically newer sibling must neither authorize the
                // selected planning branch nor restrict a selected Off branch.
                stored.append_custom_entry(
                    "plan_mode".to_string(),
                    Some(serde_json::json!({
                        "mode": if saved_mode == "off" { "planning" } else { "off" }
                    })),
                );
                assert!(stored.navigate_to(&selected));
                stored.save().await.expect("save selected plan branch");
                let path = stored.path.clone().expect("saved session path");
                let mut options = hermetic_session_options(tmp.path());
                options.no_session = false;
                options.session_path = Some(path);
                options.enabled_tools = Some(vec![
                    "read".to_string(),
                    "write".to_string(),
                    "bash".to_string(),
                ]);
                let reopened = create_agent_session(options).await.expect("reopen session");
                let state = reopened.session().agent.plan_state();
                let restricted = saved_mode != "off";
                assert_eq!(
                    state.mode(),
                    if restricted {
                        crate::plan::PlanMode::Planning
                    } else {
                        crate::plan::PlanMode::Off
                    },
                    "saved {saved_mode} must preserve restrictions without restoring approval"
                );
                assert!(state.allows_effects(crate::tools::ToolEffects::read()));
                assert_eq!(
                    state.allows_effects(crate::tools::ToolEffects::write()),
                    !restricted
                );
                assert_eq!(
                    state.allows_effects(crate::tools::ToolEffects::process()),
                    !restricted
                );
                assert!(state.plan().is_none());
                assert!(state.approved_plan().is_none());
                assert!(reopened.pending_plan_review().unwrap().is_none());
                assert_eq!(
                    reopened.has_tool("submit_plan"),
                    restricted,
                    "a recovered planning gate needs its native submission tool"
                );
                let restored_modes = reopened
                    .with_session(|session| {
                        session
                            .entries
                            .iter()
                            .filter(|entry| {
                                matches!(
                                    entry,
                                    crate::session::SessionEntry::Custom(custom)
                                        if custom.custom_type == "plan_mode"
                                )
                            })
                            .count()
                    })
                    .await
                    .expect("read restored journal");
                assert_eq!(
                    restored_modes, 2,
                    "startup must not author a new plan transition"
                );
                assert!(
                    reopened
                        .shutdown_owned_resources()
                        .await
                        .completed_cleanly()
                );
            }
        });
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn reopened_raw_plan_checkpoints_are_read_only_until_fresh_review() {
        run_async(async {
            for approved in [false, true] {
                let tmp = tempdir().expect("session workspace");
                let mut options = hermetic_session_options(tmp.path());
                options.no_session = false;
                options.session_dir = Some(tmp.path().join("sessions"));
                let mut original = create_agent_session(options).await.expect("fresh session");
                let state = original.session().agent.plan_state();
                state.enter_planning();
                assert!(state.submit_plan("A proposal requiring fresh review".to_string()));
                if approved {
                    assert!(
                        state
                            .approve_reviewed("A proposal requiring fresh review")
                            .is_some()
                    );
                }
                let owner = crate::agent_cx::AgentCx::for_request();
                assert_eq!(
                    original
                        .checkpoint_plan(&owner)
                        .await
                        .expect("save raw checkpoint"),
                    crate::plan::PlanPersistence::Saved
                );
                let path = original
                    .with_session(|session| {
                        assert!(!session.entries.iter().any(|entry| {
                            matches!(
                                entry,
                                crate::session::SessionEntry::Custom(custom)
                                    if custom.custom_type == "plan_mode"
                            )
                        }));
                        session.path.clone().expect("saved path")
                    })
                    .await
                    .expect("read saved path");
                assert!(
                    original
                        .shutdown_owned_resources()
                        .await
                        .completed_cleanly()
                );
                let mut options = hermetic_session_options(tmp.path());
                options.no_session = false;
                options.session_path = Some(path);
                let mut reopened = create_agent_session(options)
                    .await
                    .expect("reopen raw checkpoint");
                let restored = reopened.session().agent.plan_state();
                assert_eq!(restored.mode(), crate::plan::PlanMode::Planning);
                assert!(!restored.allows_effects(crate::tools::ToolEffects::write()));
                assert!(!restored.allows_effects(crate::tools::ToolEffects::process()));
                assert!(restored.pending_review().is_none());
                assert!(restored.plan().is_none());
                assert!(restored.take_previous_model().is_none());
                let installed = reopened.session().agent.shared_tools().snapshot();
                let submit = installed
                    .get("submit_plan")
                    .expect("recovered native submission");
                let output = submit
                    .execute(
                        "recovered-proposal",
                        serde_json::json!({"plan": "A new proposal after reopening"}),
                        None,
                    )
                    .await
                    .expect("submit through the recovered registry");
                assert!(!output.is_error);
                assert_eq!(output.details.unwrap()["checkpointPersistence"], "saved");
                drop(installed);
                let review = reopened.pending_plan_review().unwrap().unwrap();
                assert_eq!(review.text(), "A new proposal after reopening");
                assert_eq!(restored.mode(), crate::plan::PlanMode::PendingApproval);
                assert!(!restored.allows_effects(crate::tools::ToolEffects::write()));
                assert!(
                    reopened
                        .session()
                        .agent
                        .system_prompt()
                        .is_none_or(|prompt| !prompt.contains("A new proposal after reopening"))
                );
                let approved = reopened.approve_plan_review(&owner, &review).await.unwrap();
                assert_eq!(approved.persistence, crate::plan::PlanPersistence::Saved);
                assert!(restored.allows_effects(crate::tools::ToolEffects::write()));
                assert!(
                    reopened
                        .session()
                        .agent
                        .system_prompt()
                        .unwrap()
                        .contains("A new proposal after reopening")
                );
                assert!(
                    reopened
                        .shutdown_owned_resources()
                        .await
                        .completed_cleanly()
                );
            }
        });
    }

    #[test]
    fn startup_declines_invalid_plan_checkpoint_instead_of_opening_unrestricted() {
        run_async(async {
            let tmp = tempdir().expect("session workspace");
            let mut stored = Session::create_with_dir(Some(tmp.path().join("sessions")));
            stored.header.cwd = tmp.path().display().to_string();
            stored.append_custom_entry(
                "plan_checkpoint".to_string(),
                Some(serde_json::json!({"schema": "unsupported-checkpoint"})),
            );
            stored
                .save()
                .await
                .expect("save malformed checkpoint fixture");
            let mut options = hermetic_session_options(tmp.path());
            options.no_session = false;
            options.session_path = stored.path.clone();
            let result = create_agent_session(options).await;
            let Err(error) = result else {
                panic!("invalid checkpoint must prevent unrestricted startup");
            };
            assert!(error.to_string().contains("[PLAN_CHECKPOINT_INVALID]"));
        });
    }

    async fn checkpoint_only_branch_handle(
        directory: &Path,
        malformed: bool,
    ) -> (AgentSessionHandle, String, String, PathBuf) {
        let mut stored = Session::create_with_dir(Some(directory.join("sessions")));
        stored.header.cwd = directory.display().to_string();
        let root = stored.append_custom_entry("root".to_string(), None);
        let session_id = stored.header.id.clone();
        let planning = stored.append_custom_entry(
            "plan_checkpoint".to_string(),
            Some(serde_json::json!({
                "schema": if malformed { "invalid" } else { "pi.plan.checkpoint.v1" },
                "sessionId": session_id,
                "mode": "approved",
                "plan": "Historical branch proposal requiring fresh review"
            })),
        );
        assert!(stored.navigate_to(&root));
        let unrestricted = stored.append_custom_entry(
            "plan_mode".to_string(),
            Some(serde_json::json!({"mode": "off"})),
        );
        stored.save().await.expect("save sibling branches");
        let path = stored.path.clone().expect("saved branches");
        let mut options = hermetic_session_options(directory);
        options.no_session = false;
        options.session_path = Some(path.clone());
        options.enabled_tools = Some(vec!["read".to_string(), "write".to_string()]);
        let handle = create_agent_session(options)
            .await
            .expect("open the Off branch");
        assert!(!handle.has_tool("submit_plan"));
        (handle, planning, unrestricted, path)
    }

    #[test]
    fn branch_switch_binds_checkpoint_only_planning_for_fresh_submission() {
        run_async(async {
            let dir = tempdir().unwrap();
            let (mut handle, planning, unrestricted, path) =
                checkpoint_only_branch_handle(dir.path(), false).await;
            handle.switch_to_entry(&planning).await.unwrap();
            let state = handle.session().agent.plan_state();
            assert_eq!(state.mode(), crate::plan::PlanMode::Planning);
            assert!(state.plan().is_none());
            assert!(!state.allows_effects(crate::tools::ToolEffects::write()));
            let saved = Session::open(path.to_str().unwrap()).await.unwrap();
            assert_eq!(saved.leaf_id(), Some(planning.as_str()));
            let registry = handle.session().agent.shared_tools().snapshot();
            let output = registry
                .get("submit_plan")
                .expect("selected branch's native submission")
                .execute(
                    "branch-proposal",
                    serde_json::json!({"plan": "Fresh proposal on the selected branch"}),
                    None,
                )
                .await
                .unwrap();
            assert!(!output.is_error);
            assert_eq!(output.details.unwrap()["checkpointPersistence"], "saved");
            drop(registry);
            let review = handle.pending_plan_review().unwrap().unwrap();
            assert_eq!(review.text(), "Fresh proposal on the selected branch");
            assert_eq!(state.mode(), crate::plan::PlanMode::PendingApproval);
            handle.switch_to_entry(&unrestricted).await.unwrap();
            assert_eq!(state.mode(), crate::plan::PlanMode::Off);
            assert!(handle.pending_plan_review().unwrap().is_none());
            let owner = crate::agent_cx::AgentCx::for_request();
            assert!(handle.approve_plan_review(&owner, &review).await.is_err());
            handle.switch_to_entry(&planning).await.unwrap();
            assert_eq!(state.mode(), crate::plan::PlanMode::Planning);
            assert!(
                state.plan().is_none(),
                "a sibling proposal cannot be restored"
            );
            assert!(handle.shutdown_owned_resources().await.completed_cleanly());
        });
    }

    #[test]
    fn malformed_branch_checkpoint_preserves_current_review_approval_and_disk() {
        run_async(async {
            for approve in [false, true] {
                let dir = tempdir().unwrap();
                let (mut handle, malformed, _, path) =
                    checkpoint_only_branch_handle(dir.path(), true).await;
                let owner = crate::agent_cx::AgentCx::for_request();
                let _ = handle.enter_plan_mode(&owner).await.unwrap();
                let registry = handle.session().agent.shared_tools().snapshot();
                let output = registry
                    .get("submit_plan")
                    .unwrap()
                    .execute(
                        "current-proposal",
                        serde_json::json!({"plan": "Keep this current proposal and its approval"}),
                        None,
                    )
                    .await
                    .unwrap();
                assert!(!output.is_error);
                drop(registry);
                let review = handle.pending_plan_review().unwrap().unwrap();
                if approve {
                    let _ = handle.approve_plan_review(&owner, &review).await.unwrap();
                }
                let state = handle.session().agent.plan_state();
                let before_mode = state.mode();
                let before_prompt = handle.session().agent.system_prompt().map(str::to_string);
                let store = handle.session_store();
                let before = SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap();
                let disk = std::fs::read(&path).unwrap();
                let error = handle.switch_to_entry(&malformed).await.unwrap_err();
                assert!(error.to_string().contains("[PLAN_CHECKPOINT_INVALID]"));
                assert_eq!(state.mode(), before_mode);
                assert_eq!(
                    handle.session().agent.system_prompt(),
                    before_prompt.as_deref()
                );
                assert_eq!(
                    SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap(),
                    before
                );
                assert_eq!(std::fs::read(&path).unwrap(), disk);
                assert!(handle.session().ensure_provider_reentry_allowed().is_ok());
                if !approve {
                    assert!(
                        review.same_submission(&handle.pending_plan_review().unwrap().unwrap())
                    );
                }
                assert!(handle.shutdown_owned_resources().await.completed_cleanly());
            }
        });
    }

    #[test]
    fn failed_branch_save_does_not_install_recovered_plan_state_or_tool() {
        run_async(async {
            let dir = tempdir().unwrap();
            let (mut handle, planning, unrestricted, path) =
                checkpoint_only_branch_handle(dir.path(), false).await;
            let disk = std::fs::read(&path).unwrap();
            let blocked = dir.path().join("not-a-session-file");
            std::fs::create_dir(&blocked).unwrap();
            let store = handle.session_store();
            let (before_leaf, before) = {
                let mut live = store.try_lock().unwrap();
                let before_leaf = live.leaf_id().map(str::to_string);
                assert_ne!(before_leaf.as_deref(), Some(planning.as_str()));
                assert!(
                    live.entries_for_current_path()
                        .iter()
                        .any(|entry| entry.base().id.as_deref() == Some(unrestricted.as_str()))
                );
                live.path = Some(blocked);
                let before = SessionEditSnapshot::capture(&live).unwrap();
                (before_leaf, before)
            };
            assert!(
                handle
                    .switch_to_entry(&planning)
                    .await
                    .is_err_and(|error| error.is_session_persistence())
            );
            assert_eq!(
                handle.session().agent.plan_state().mode(),
                crate::plan::PlanMode::Off
            );
            assert!(!handle.has_tool("submit_plan"));
            assert_eq!(store.try_lock().unwrap().leaf_id(), before_leaf.as_deref());
            assert_eq!(
                SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap(),
                before
            );
            assert_eq!(std::fs::read(&path).unwrap(), disk);
            assert!(handle.session().ensure_provider_reentry_allowed().is_err());
        });
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn disabled_builtins_survive_extension_mount_and_plan_checkpoint_restore() {
        run_async(async {
            let tmp = tempdir().expect("tempdir"); // ubs:ignore[rust.ownership.unwrap-expect] -- Isolated fixture storage is required.
            let mut options = hermetic_session_options(tmp.path());
            options.no_session = false;
            options.session_dir = Some(tmp.path().join("sessions"));
            let mut enabled = create_agent_session(options) // ubs:ignore[rust.ownership.unwrap-expect] -- Build the real enabled SDK session used to save the checkpoint.
                .await
                .expect("create enabled session");
            let owner = crate::agent_cx::AgentCx::for_request();
            let entered = enabled // ubs:ignore[rust.ownership.unwrap-expect] -- The enabled fixture must enter planning through the public SDK.
                .enter_plan_mode(&owner)
                .await
                .expect("enter enabled plan mode");
            assert_eq!(entered.persistence, crate::plan::PlanPersistence::Saved); // ubs:ignore[rust.panic.assert-macros] -- The initial plan transition must reach disk.
            let installed = enabled.session().agent.shared_tools().snapshot();
            let submit = installed.get("submit_plan").expect("mounted submit_plan"); // ubs:ignore[rust.ownership.unwrap-expect] -- Exercise the tool mounted by the actual SDK transition.
            let output = submit // ubs:ignore[rust.ownership.unwrap-expect] -- The valid fixture proposal must be submitted successfully.
                .execute(
                    "saved-proposal",
                    serde_json::json!({
                        "plan": "Goal: update code. Steps: edit the selected source, then verify it.",
                        "files": ["src/fixture.rs"],
                    }),
                    None,
                )
                .await
                .expect("submit persisted proposal");
            assert!(!output.is_error); // ubs:ignore[rust.panic.assert-macros] -- The fixture must save a real submitted proposal.
            drop(installed);
            let review = enabled // ubs:ignore[rust.ownership.unwrap-expect] -- The submitted proposal must be available for explicit review.
                .pending_plan_review()
                .expect("read pending review")
                .expect("submitted review");
            let approved = enabled // ubs:ignore[rust.ownership.unwrap-expect] -- Save approval through the real SDK lifecycle.
                .approve_plan_review(&owner, &review)
                .await
                .expect("approve fixture plan");
            assert_eq!(approved.persistence, crate::plan::PlanPersistence::Saved); // ubs:ignore[rust.panic.assert-macros] -- The approved checkpoint must be durable before reopening.
            let path = enabled // ubs:ignore[rust.ownership.unwrap-expect] -- The persistent fixture must expose its saved session path.
                .with_session(|session| session.path.clone())
                .await
                .expect("read saved session path")
                .expect("saved session path");
            drop(enabled);

            let extension_path = tmp.path().join("disabled-plan-probe.mjs");
            std::fs::write(
                // ubs:ignore[rust.ownership.unwrap-expect] -- Install an explicit extension fixture to exercise live registry publication.
                &extension_path,
                r#"export default function (pi) {
  pi.registerTool({
    name: "sdk_disabled_plan_probe",
    label: "Plan policy probe",
    description: "Explicit extension retained when built-ins are disabled",
    parameters: {type: "object", properties: {}},
    execute: async () => ({
      content: [{type: "text", text: "extension retained"}],
      isError: false
    })
  });
}
"#,
            )
            .expect("write extension fixture");
            let mut options = hermetic_session_options(tmp.path());
            options.no_session = false;
            options.session_path = Some(path.clone());
            options.enabled_tools = Some(Vec::new());
            options.extension_paths = vec![extension_path];
            options.extension_policy = Some("safe".to_string());
            options.persist_extension_permissions = false;
            let mut disabled = create_agent_session(options) // ubs:ignore[rust.ownership.unwrap-expect] -- Opening saved history must succeed with built-ins disabled.
                .await
                .expect("reopen without built-ins");
            let shared = disabled.session().agent.shared_tools();
            let names_before = shared
                .snapshot()
                .tools()
                .iter()
                .map(|tool| tool.name().to_string())
                .collect::<Vec<_>>();
            assert!(disabled.has_tool("sdk_disabled_plan_probe")); // ubs:ignore[rust.panic.assert-macros] -- An actual extension mount must exercise the shared-registry clone path.
            assert!(!disabled.has_tool("submit_plan")); // ubs:ignore[rust.panic.assert-macros] -- Resuming history cannot mount a disabled built-in.
            let state = disabled.session().agent.plan_state();
            assert_eq!(state.mode(), crate::plan::PlanMode::Off); // ubs:ignore[rust.panic.assert-macros] -- Saved approval cannot reactivate planning during SDK startup.
            assert!(state.plan().is_none()); // ubs:ignore[rust.panic.assert-macros] -- Startup must leave the saved proposal inactive.
            let prompt_before = disabled.session().agent.system_prompt().map(str::to_string);
            let entries_before = disabled // ubs:ignore[rust.ownership.unwrap-expect] -- Capture the loaded fixture journal before rejected controls.
                .with_session(|session| session.entries.clone())
                .await
                .expect("read restored journal");
            assert!(entries_before.iter().any(
                |entry| matches!( // ubs:ignore[rust.panic.assert-macros] -- The reopened conversation must retain its real saved checkpoint.
                    entry,
                    crate::session::SessionEntry::Custom(custom)
                        if custom.custom_type == "plan_checkpoint"
                )
            ));
            let journal_before = serde_json::to_value(&entries_before) // ubs:ignore[rust.ownership.unwrap-expect] -- Fixture history must serialize for exact comparison.
                .expect("serialize journal before rejection");
            let disk_before = std::fs::read(&path).expect("read saved checkpoint"); // ubs:ignore[rust.ownership.unwrap-expect] -- The durable fixture must remain readable.

            for restore in [false, true] {
                let result = if restore {
                    disabled.restore_plan_checkpoint(&owner).await
                } else {
                    disabled.enter_plan_mode(&owner).await
                };
                let error = result.expect_err("disabled planning must be rejected"); // ubs:ignore[rust.ownership.unwrap-expect] -- Both public controls must reject disabled built-ins.
                assert!(error.to_string().contains("[PLAN_TOOLS_DISABLED]")); // ubs:ignore[rust.panic.assert-macros] -- Rejection must identify the explicit tool policy.
                assert_eq!(state.mode(), crate::plan::PlanMode::Off); // ubs:ignore[rust.panic.assert-macros] -- A rejected control cannot activate planning.
                assert!(state.plan().is_none()); // ubs:ignore[rust.panic.assert-macros] -- A rejected restore cannot install the saved proposal.
                assert!(!disabled.has_tool("submit_plan")); // ubs:ignore[rust.panic.assert-macros] -- Rejected controls cannot mount a built-in.
                assert_eq!(
                    // ubs:ignore[rust.panic.assert-macros] -- Rejection must preserve every currently mounted extension.
                    shared
                        .snapshot()
                        .tools()
                        .iter()
                        .map(|tool| tool.name().to_string())
                        .collect::<Vec<_>>(),
                    names_before,
                );
                assert_eq!(
                    // ubs:ignore[rust.panic.assert-macros] -- Rejection cannot install or remove prompt context.
                    disabled.session().agent.system_prompt(),
                    prompt_before.as_deref(),
                );
                let journal_after = disabled // ubs:ignore[rust.ownership.unwrap-expect] -- Read and serialize the actual post-control journal.
                    .with_session(|session| serde_json::to_value(&session.entries))
                    .await
                    .expect("read journal after rejection")
                    .expect("serialize journal after rejection");
                assert_eq!(journal_after, journal_before); // ubs:ignore[rust.panic.assert-macros] -- Rejection must not append a plan transition or checkpoint.
                assert_eq!(
                    // ubs:ignore[rust.panic.assert-macros] -- Rejection must leave durable checkpoint bytes unchanged.
                    std::fs::read(&path).expect("reread saved checkpoint"), // ubs:ignore[rust.ownership.unwrap-expect] -- Read the same durable fixture after the rejected operation.
                    disk_before,
                );
            }
        });
    }

    #[test]
    fn session_without_model_ask_still_exposes_host_picker() {
        let tmp = tempdir().expect("tempdir");
        let mut options = hermetic_session_options(tmp.path());
        options.enabled_tools = Some(vec!["read".to_string()]);
        let handle = run_async(create_agent_session(options)).expect("create session");
        assert!(!handle.has_tool("ask"));
        assert!(handle.ask_tool().is_some());
    }

    #[test]
    fn quarantined_session_mutators_fail_closed_without_mutating_state() {
        let dir = tempdir().expect("tempdir");
        let mut handle = saving_handle(dir.path());
        // Positive healthy baseline: all 4 mutators succeed and persist cleanly.
        run_async(handle.set_session_name("healthy-name")).expect("healthy rename");
        let stream_id = run_async(handle.fresh_stream_state()).expect("healthy fresh");
        run_async(handle.record_approval_mode(crate::approval::ApprovalMode::AlwaysAsk))
            .expect("healthy approval mode");
        run_async(
            handle.record_bash_execution(crate::session::SessionMessage::BashExecution {
                command: "echo ok".to_string(),
                output: "ok".to_string(),
                exit_code: 0,
                cancelled: Some(false),
                truncated: Some(false),
                full_output_path: None,
                timestamp: Some(1),
                extra: HashMap::new(),
            }),
        )
        .expect("healthy bash record");

        // Planted negative: latch persistence quarantine and verify all 4 fail closed
        // without mutating in-memory session entries or live stream session_id.
        let store = handle.session_store();
        let snapshot_before = SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap();
        let stream_before = handle.session.agent.stream_options().session_id.clone();
        assert_eq!(stream_before.as_deref(), Some(stream_id.as_str()));

        let admission = handle.session.provider_admission_gate();
        admission.block("simulated durable save quarantine".to_string());

        let rename_err = run_async(handle.set_session_name("poisoned-name"))
            .expect_err("quarantined rename must fail closed");
        assert!(
            rename_err
                .to_string()
                .contains("simulated durable save quarantine")
        );

        let fresh_err = run_async(handle.fresh_stream_state())
            .expect_err("quarantined fresh_stream_state must fail closed");
        assert!(
            fresh_err
                .to_string()
                .contains("simulated durable save quarantine")
        );

        let approval_err =
            run_async(handle.record_approval_mode(crate::approval::ApprovalMode::Yolo))
                .expect_err("quarantined record_approval_mode must fail closed");
        assert!(
            approval_err
                .to_string()
                .contains("simulated durable save quarantine")
        );

        let bash_err = run_async(handle.record_bash_execution(
            crate::session::SessionMessage::BashExecution {
                command: "echo forbidden".to_string(),
                output: "forbidden".to_string(),
                exit_code: 0,
                cancelled: Some(false),
                truncated: Some(false),
                full_output_path: None,
                timestamp: Some(2),
                extra: HashMap::new(),
            },
        ))
        .expect_err("quarantined record_bash_execution must fail closed");
        assert!(
            bash_err
                .to_string()
                .contains("simulated durable save quarantine")
        );

        let snapshot_after = SessionEditSnapshot::capture(&store.try_lock().unwrap()).unwrap();
        assert!(
            snapshot_after == snapshot_before,
            "quarantined mutators must leave Session journal untouched"
        );
        assert_eq!(
            handle.session.agent.stream_options().session_id,
            stream_before,
            "quarantined fresh_stream_state must not rebind live stream_options"
        );
    }

    #[test]
    fn startup_bootstrap_handoff_is_consumed_once_and_reloads_on_clone() {
        let tmp = tempdir().expect("tempdir");
        let mut options = hermetic_session_options(tmp.path());
        let auth_path = tmp.path().join("auth.json");
        let mut bootstrap_auth = AuthStorage::empty_at(auth_path);
        bootstrap_auth.set(
            "anthropic",
            crate::auth::AuthCredential::ApiKey {
                key: "bootstrap-only-key".to_string(),
            },
        );
        options.provider = Some("anthropic".to_string());
        options.model = Some("claude-sonnet-4-5".to_string());
        options.api_key = None;
        options.set_startup_bootstrap(SdkStartupBootstrap {
            config: Config::default(),
            auth: bootstrap_auth.clone(),
            oauth_refresh: crate::auth::OAuthRefreshReport::default(),
            model_registry: ModelRegistry::load(&bootstrap_auth, None),
        });
        let template_clone = options.clone();
        let first = run_async(create_agent_session(options)).expect("bootstrap session");
        assert_eq!(
            first.session().agent.stream_options().api_key.as_deref(),
            Some("bootstrap-only-key")
        );
        assert!(
            template_clone.take_startup_bootstrap().is_none(),
            "one-shot bootstrap handoff must already be consumed so /new and /resume reload fresh disk state"
        );
    }
}

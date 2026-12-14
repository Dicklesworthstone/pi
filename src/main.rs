//! Pi - Native AI coding agent CLI
//!
//! Rust port of pi-mono (TypeScript) with emphasis on:
//! - Performance-oriented native architecture with instrumented startup and TUI paths
//! - Reliability through explicit errors, bounded cancellation, and conformance tests
//! - Distribution through one supported end-user binary in official release archives

#![forbid(unsafe_code)]
// The binary is its own crate, so src/lib.rs's `recursion_limit` does not
// reach it; asupersync 0.5.0 nests its runtime future types deeply enough that
// proving `Send` for `run()` exceeds the default 128.
#![recursion_limit = "256"]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::time::{Duration, UNIX_EPOCH};

use anyhow::{Result, bail};
use asupersync::runtime::reactor::create_reactor;
use asupersync::runtime::{RuntimeBuilder, RuntimeHandle};
use asupersync::sync::{Mutex, OwnedMutexGuard};
use bubbletea::{Cmd, KeyMsg, KeyType, Message as BubbleMessage, Program, quit};
use clap::error::ErrorKind;
use pi::agent::{
    AbortHandle, Agent, AgentConfig, AgentEvent, AgentSession, PreWarmedExtensionRuntime,
};
use pi::app::StartupError;
use pi::auth::{AuthCredential, AuthStorage};
use pi::cli;
use pi::config::Config;
use pi::config::SettingsScope;
use pi::extension_index::{
    DEFAULT_INDEX_MAX_AGE, ExtensionIndex, ExtensionIndexEntry, ExtensionIndexStore,
    ExtensionSafetyProvenance,
};
use pi::extensions::{
    ALL_CAPABILITIES, Capability, ExtensionLoadSpec, ExtensionRegion, ExtensionRuntimeHandle,
    JsExtensionRuntimeHandle, NativeRustExtensionRuntimeHandle, PolicyDecision,
    resolve_extension_load_spec,
};
use pi::extensions_js::PiJsRuntimeConfig;
use pi::failover::{LogicalTurnEventState, RecoveryEventStream};
use pi::file_identity::FileIdentity;
use pi::model::{AssistantMessage, ContentBlock, StopReason, ThinkingLevel};
use pi::models::{
    ExtensionProviderBinding, ModelEntry, ModelRegistry, default_models_path,
    extension_provider_bindings, fetched_models_path,
};
use pi::package_manager::{
    PackageEntry, PackageManager, PackageScope, ResolvedPaths, ResolvedResource, ResourceOrigin,
};
use pi::provider::InputType;
use pi::provider_metadata::{self, PROVIDER_METADATA};
use pi::providers;
use pi::resources::{ResourceCliOptions, ResourceLoader};
use pi::session::Session;
use pi::session_index::SessionIndex;
use pi::swarm_progress_slo::{
    ProgressSloEvaluationInput, ProgressSloReport, SWARM_PROGRESS_SLO_SCHEMA, evaluate_progress_slo,
};
use pi::swarm_replay::{
    SWARM_REPLAY_POLICY_REPORT_SCHEMA, SWARM_REPLAY_REPORT_SCHEMA, SWARM_REPLAY_TRACE_SCHEMA,
    SwarmReplayBaselinePolicy, SwarmReplayPolicyAdapter, SwarmReplayPolicyComparison,
    SwarmReplayTrace, default_swarm_replay_baseline_policies,
    evaluate_swarm_replay_baseline_policies, replay_swarm_trace,
};
use pi::tools::ToolRegistry;
use pi::tui::PiConsole;
use pi::validation_broker::{
    VALIDATION_BROKER_CLI_LEASE_MUTATION_SCHEMA, VALIDATION_BROKER_CLI_PLAN_SCHEMA,
    VALIDATION_BROKER_CLI_STATUS_SCHEMA, VALIDATION_BROKER_DECISION_SCHEMA,
    VALIDATION_BROKER_INPUT_SCHEMA, ValidationAdmissionDecision, ValidationAdmissionDecisionRecord,
    ValidationAdmissionPolicy, ValidationAdmissionRequestContext, ValidationBrokerInputSnapshot,
    ValidationSlotLease, ValidationSlotRequest, ValidationSlotState, ValidationSlotStore,
    ValidationSlotStoreSnapshot, decide_validation_admission,
};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tracing_subscriber::EnvFilter;

const EXIT_CODE_FAILURE: i32 = 1;
const EXIT_CODE_USAGE: i32 = 2;
const EXIT_CODE_COST_CAP: i32 = 5;

/// A print-mode run whose stdout reader closed the pipe first, e.g.
/// `pi --print --mode json ... | head -5`.
///
/// Zero, because this is not a failure: `head` asked for five lines, got five
/// lines, and left. The exit status a shell reports for that pipeline is the
/// reader's anyway. What matters is that the run STOPS here rather than
/// panicking on every subsequent write (bd-print-json-panics-on-closed-stdout).
const EXIT_CODE_STDOUT_CLOSED: i32 = 0;
/// A non-interactive run in which every gated tool call was denied for lack of
/// an approval surface (gh #224). Distinct from a provider or usage failure so
/// a script can tell "the model could not use tools" from "the request broke".
const EXIT_CODE_APPROVAL_UNAVAILABLE: i32 = 3;

/// Raised at the end of a print-mode run that needed approval it could never
/// obtain (gh #224).
///
/// The approval default is `always-ask` on every surface, deliberately: the
/// absence of a TTY is not consent. But a `-p` run has no way to prompt, so
/// each gated call is denied, the model gives up, and the process used to exit
/// zero with a normal stop reason — a silent, total loss of tool use for any
/// script that did not pass `--approval-mode yolo`. Failing here turns that
/// into a signal a caller can actually see.
#[derive(Debug)]
struct ApprovalSurfaceUnavailable;

impl std::fmt::Display for ApprovalSurfaceUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "tool calls were denied because this session has no approval surface. \
             Print mode cannot prompt, and the approval mode is `always-ask`. \
             Re-run with --approval-mode yolo to auto-approve tool calls, \
             set approval.mode in settings.json, or use an interactive session.",
        )
    }
}

impl std::error::Error for ApprovalSurfaceUnavailable {}

/// Startup failure due to configured skills/prompts/themes/extensions being
/// unreadable, invalid, or referencing unreachable packages (gh #223).
/// Distinct from general runtime failure so callers can identify configuration
/// and resource loading issues without parsing stderr.
const EXIT_CODE_RESOURCE_LOAD_FAILED: i32 = 4;

/// Stack size of the main runtime's worker threads.
///
/// asupersync gives each worker an explicit 2 MiB stack, so `RUST_MIN_STACK`
/// does not apply to them. Tasks the runtime spawns are polled on these
/// workers, and an RPC agent turn's future chain no longer fits 2 MiB in an
/// unoptimised build: `pi --mode rpc` aborted with "thread
/// 'asupersync-worker-N' has overflowed its stack" as soon as it accepted a
/// prompt. This is the headroom the FTUI driver thread already has
/// (`DRIVER_STACK_BYTES`). The reservation is virtual; pages are committed
/// only when touched.
const RUNTIME_WORKER_STACK_BYTES: usize = 16 * 1024 * 1024;

/// Raised when configured skills, prompts, themes, or extensions fail to load (gh #223).
#[derive(Debug)]
struct ConfiguredResourceLoadFailed(String);

impl std::fmt::Display for ConfiguredResourceLoadFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "failed to load configured skills/prompts/themes/extensions: {}",
            self.0
        )
    }
}

impl std::error::Error for ConfiguredResourceLoadFailed {}

const USAGE_ERROR_PATTERNS: &[&str] = &[
    "@file arguments are not supported in rpc mode",
    "--api-key requires a model to be specified via --provider/--model or --models",
    "context-preview requires",
    "swarm-progress requires",
    "swarm-replay-preview requires",
    "unsupported swarm-progress format",
    "unsupported swarm-replay-preview policy",
    "unknown --only categories",
    "--only must include at least one category",
    "--fetch-models cannot be combined",
    "theme file not found",
    "theme spec is empty",
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ResourceDiagnosticCursor {
    skills: usize,
    prompts: usize,
    themes: usize,
}

impl ResourceDiagnosticCursor {
    fn at_end(resources: &ResourceLoader) -> Self {
        Self {
            skills: resources.skill_diagnostics().len(),
            prompts: resources.prompt_diagnostics().len(),
            themes: resources.theme_diagnostics().len(),
        }
    }
}

fn write_resource_diagnostics_since(
    output: &mut impl Write,
    resources: &ResourceLoader,
    cursor: ResourceDiagnosticCursor,
) -> io::Result<usize> {
    let groups = [
        ("skill", resources.skill_diagnostics(), cursor.skills),
        (
            "prompt template",
            resources.prompt_diagnostics(),
            cursor.prompts,
        ),
        ("theme", resources.theme_diagnostics(), cursor.themes),
    ];
    let mut written = 0usize;
    for (label, diagnostics, start) in groups {
        for diagnostic in diagnostics.iter().skip(start.min(diagnostics.len())) {
            writeln!(
                output,
                "Warning: {label} resource diagnostic for '{}': {}",
                diagnostic.path.display(),
                diagnostic.message
            )?;
            written = written.saturating_add(1);
        }
    }
    Ok(written)
}

fn main() {
    // `/share` uses a gated copy of Pi on Windows so the real `gh` child cannot
    // spawn until its wrapper is covered by kill-on-close Job discipline.
    #[cfg(windows)]
    if let Some(exit_code) = pi::tools::run_windows_share_job_child_if_requested() {
        std::process::exit(exit_code);
    }

    if let Some(exit_code) = pi::tools::run_structured_read_worker_if_requested() {
        std::process::exit(exit_code);
    }

    // On Windows CMD.exe, ANSI escape sequences render as garbage (e.g. "←[92m")
    // unless we call SetConsoleMode with ENABLE_VIRTUAL_TERMINAL_PROCESSING first.
    // This must happen before any colored output. Silently ignored on non-Windows
    // platforms and on older Windows versions that lack VT support.
    #[cfg(windows)]
    let _ = enable_ansi_support::enable_ansi_support();

    let result = main_impl();

    // Final profiler snapshot at normal shutdown: the periodic thread only
    // fires every 10s, so short runs would otherwise leave nothing on disk
    // and every run would lose its last window.
    #[cfg(feature = "profiler")]
    if std::env::var_os("PI_PROFILE").is_some_and(|v| v != "0" && !v.is_empty())
        || std::env::args().any(|arg| arg == "--profile")
    {
        let _ = pi::profiler::write_snapshot(&pi::config::Config::global_dir());
    }

    if let Err(err) = result {
        report_fatal_error_and_exit(&err);
    }
}

/// Which machine-readable output mode this process was started in, recorded
/// as soon as the CLI is parsed (gh #217). `None` for text/interactive runs.
static MACHINE_OUTPUT_MODE: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();

/// Whether the JSON session header (print mode) or the RPC loop has already
/// written to stdout. Decides the `phase` of a fatal-error record.
static MACHINE_STREAM_OPENED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn note_machine_output_mode(mode: Option<&str>) {
    let mode = match mode {
        Some("json") => Some("json"),
        Some("rpc") => Some("rpc"),
        _ => None,
    };
    let _ = MACHINE_OUTPUT_MODE.set(mode);
}

fn note_machine_stream_opened() {
    MACHINE_STREAM_OPENED.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// Best-effort `--mode` recovery for failures that happen before clap has
/// produced a `Cli` (argument errors): only `--mode json`, `--mode=json`,
/// `--mode rpc`, `--mode=rpc`, and `--rpc` count. Anything after `--` is
/// positional and ignored.
fn machine_output_mode_from_args(args: &[String]) -> Option<&'static str> {
    let mut mode = None;
    let mut iter = args.iter().skip(1);
    while let Some(arg) = iter.next() {
        if arg == "--" {
            break;
        }
        let value = if arg == "--mode" {
            iter.next().map(String::as_str)
        } else if let Some(value) = arg.strip_prefix("--mode=") {
            Some(value)
        } else if arg == "--rpc" {
            Some("rpc")
        } else {
            None
        };
        match value {
            Some("json") => mode = Some("json"),
            Some("rpc") => mode = Some("rpc"),
            Some(_) => mode = None,
            None => {}
        }
    }
    mode
}

/// Stable `code` for a fatal error: the `pi::error::Error` (or startup
/// error) in the chain classifies it; a clap error is `usage`; anything else
/// is `internal`.
fn fatal_error_code(err: &anyhow::Error) -> &'static str {
    if err.chain().any(|cause| {
        cause
            .downcast_ref::<ConfiguredResourceLoadFailed>()
            .is_some()
    }) {
        return "resource.load_failed";
    }
    if let Some(pi_error) = err
        .chain()
        .find_map(|cause| cause.downcast_ref::<pi::error::Error>())
    {
        return pi::error_hints::error_code(pi_error);
    }
    if let Some(startup) = err
        .chain()
        .find_map(|cause| cause.downcast_ref::<StartupError>())
    {
        return match startup {
            StartupError::MissingApiKey { .. } => "auth.missing_api_key",
            StartupError::NoModelsAvailable { .. } => "auth.no_models_available",
        };
    }
    if err
        .chain()
        .any(|cause| cause.downcast_ref::<ApprovalSurfaceUnavailable>().is_some())
    {
        return "approval.surface_unavailable";
    }
    if err
        .chain()
        .any(|cause| cause.downcast_ref::<clap::Error>().is_some())
    {
        return "usage";
    }
    if is_usage_error(err) {
        return "usage";
    }
    "internal"
}

/// The one stdout line a `--mode json` / `--mode rpc` host gets before a
/// non-zero exit (gh #217), or `None` in text/interactive modes.
fn fatal_error_record_line(err: &anyhow::Error, exit_code: i32) -> Option<String> {
    let mode = MACHINE_OUTPUT_MODE
        .get()
        .copied()
        .unwrap_or_else(|| machine_output_mode_from_args(&std::env::args().collect::<Vec<_>>()));
    mode?;
    let phase = if MACHINE_STREAM_OPENED.load(std::sync::atomic::Ordering::SeqCst) {
        pi::error_hints::FATAL_ERROR_PHASE_RUN
    } else {
        pi::error_hints::FATAL_ERROR_PHASE_STARTUP
    };
    // `{err:#}` joins the context chain ("Failed to load configuration:
    // Configuration error: …"), which is what the stderr diagnosis shows too.
    Some(
        pi::error_hints::fatal_error_record(
            fatal_error_code(err),
            phase,
            &format!("{err:#}"),
            exit_code,
        )
        .to_string(),
    )
}

/// Terminal error path shared by every exit: the machine-readable record on
/// stdout when a JSON/RPC host is listening, the human diagnosis with hints on
/// stderr, then the classified exit code.
fn report_fatal_error_and_exit(err: &anyhow::Error) -> ! {
    let exit_code = exit_code_for_error(err);
    if let Some(line) = fatal_error_record_line(err, exit_code) {
        let mut stdout = io::stdout().lock();
        let _ = writeln!(stdout, "{line}");
        let _ = stdout.flush();
    }
    print_error_with_hints(err);
    std::process::exit(exit_code);
}

fn parse_cli_args(raw_args: Vec<String>) -> Result<Option<(cli::Cli, Vec<cli::ExtensionCliFlag>)>> {
    match cli::parse_with_extension_flags(raw_args) {
        Ok(parsed) => Ok(Some((parsed.cli, parsed.extension_flags))),
        Err(err) => {
            if matches!(
                err.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            ) {
                // `pi --help | head` closes the pipe on purpose (GH #264).
                err.print().inspect_err(exit_if_stdout_closed)?;
                return Ok(None);
            }
            Err(anyhow::Error::new(err))
        }
    }
}

type ParsedCliEnvironment = (cli::Cli, Vec<cli::ExtensionCliFlag>, Vec<String>);

fn parse_cli_from_env() -> Result<Option<ParsedCliEnvironment>> {
    let raw_args = std::env::args().collect::<Vec<_>>();
    Ok(parse_cli_args(raw_args.clone())?
        .map(|(cli, extension_flags)| (cli, extension_flags, raw_args)))
}

fn add_fetch_models_conflict(
    conflicts: &mut Vec<&'static str>,
    condition: bool,
    description: &'static str,
) {
    if condition {
        conflicts.push(description);
    }
}

fn collect_fetch_models_execution_conflicts(
    cli: &cli::Cli,
    extension_flags: &[cli::ExtensionCliFlag],
    raw_args: &[String],
    conflicts: &mut Vec<&'static str>,
) {
    add_fetch_models_conflict(conflicts, cli.version, "--version");
    add_fetch_models_conflict(
        conflicts,
        cli.explain_extension_policy,
        "--explain-extension-policy",
    );
    add_fetch_models_conflict(
        conflicts,
        cli.explain_repair_policy,
        "--explain-repair-policy",
    );
    add_fetch_models_conflict(conflicts, cli.list_models.is_some(), "--list-models");
    add_fetch_models_conflict(conflicts, cli.list_providers, "--list-providers");
    add_fetch_models_conflict(conflicts, cli.export.is_some(), "--export");
    add_fetch_models_conflict(
        conflicts,
        cli.rpc || cli.mode.as_deref().is_some_and(|mode| !mode.eq("text")),
        "output-mode arguments",
    );
    add_fetch_models_conflict(conflicts, cli.acp, "--acp");
    add_fetch_models_conflict(conflicts, cli.command.is_some(), "a subcommand");
    add_fetch_models_conflict(conflicts, !cli.args.is_empty(), "prompt or file arguments");
    add_fetch_models_conflict(
        conflicts,
        !cli.extension.is_empty() || !extension_flags.is_empty(),
        "extension arguments",
    );
    let has_selection_arguments = raw_args
        .iter()
        .skip(1)
        .take_while(|argument| argument.as_str() != "--")
        .any(|argument| {
            matches!(argument.as_str(), "--provider" | "--model" | "--tools")
                || argument.starts_with("--provider=")
                || argument.starts_with("--model=")
                || argument.starts_with("--tools=")
        });
    add_fetch_models_conflict(
        conflicts,
        has_selection_arguments,
        "provider, model, or tool-selection arguments",
    );
    add_fetch_models_conflict(conflicts, cli.models.is_some(), "--models");
    add_fetch_models_conflict(conflicts, cli.thinking.is_some(), "--thinking");
    add_fetch_models_conflict(
        conflicts,
        cli.system_prompt.is_some() || cli.append_system_prompt.is_some(),
        "system-prompt arguments",
    );
}

fn collect_fetch_models_context_conflicts(
    cli: &cli::Cli,
    raw_args: &[String],
    conflicts: &mut Vec<&'static str>,
) {
    let has_session_arguments = cli.r#continue
        || cli.resume
        || cli.session.is_some()
        || cli.session_dir.is_some()
        || cli.no_session
        || cli.session_durability.is_some();
    add_fetch_models_conflict(conflicts, has_session_arguments, "session arguments");
    add_fetch_models_conflict(conflicts, cli.no_mouse_capture, "--no-mouse-capture");
    add_fetch_models_conflict(conflicts, cli.no_migrations, "--no-migrations");
    add_fetch_models_conflict(conflicts, cli.verbose, "--verbose");
    add_fetch_models_conflict(conflicts, cli.no_tools, "--no-tools");
    add_fetch_models_conflict(conflicts, cli.no_mcp, "--no-mcp");
    add_fetch_models_conflict(
        conflicts,
        cli.extension_policy.is_some() || cli.repair_policy.is_some(),
        "policy arguments",
    );
    add_fetch_models_conflict(
        conflicts,
        !cli.skill.is_empty() || !cli.prompt_template.is_empty(),
        "skill or prompt-template arguments",
    );
    add_fetch_models_conflict(
        conflicts,
        cli.no_extensions || cli.no_skills || cli.no_prompt_templates || cli.no_themes,
        "resource-discovery disable arguments",
    );
    add_fetch_models_conflict(
        conflicts,
        cli.theme.is_some() || !cli.theme_path.is_empty(),
        "theme arguments",
    );
    let has_hide_cwd_argument = raw_args
        .iter()
        .skip(1)
        .take_while(|argument| argument.as_str() != "--")
        .any(|argument| {
            argument == "--hide-cwd-in-prompt" || argument.starts_with("--hide-cwd-in-prompt=")
        });
    add_fetch_models_conflict(conflicts, has_hide_cwd_argument, "--hide-cwd-in-prompt");
    add_fetch_models_conflict(
        conflicts,
        cli.max_tool_iterations.is_some(),
        "--max-tool-iterations",
    );
}

fn validate_fetch_models_is_standalone(
    cli: &cli::Cli,
    extension_flags: &[cli::ExtensionCliFlag],
    raw_args: &[String],
) -> Result<()> {
    if cli.fetch_models.is_none() {
        return Ok(());
    }

    let mut conflicts = Vec::new();
    collect_fetch_models_execution_conflicts(cli, extension_flags, raw_args, &mut conflicts);
    collect_fetch_models_context_conflicts(cli, raw_args, &mut conflicts);

    if conflicts.is_empty() {
        Ok(())
    } else {
        bail!(
            "--fetch-models cannot be combined with {}; run model discovery as a standalone command",
            conflicts.join(", ")
        )
    }
}

fn reload_model_registry_with_extra_entries(
    auth: &AuthStorage,
    models_path: &Path,
    extension_bindings: &[ExtensionProviderBinding],
    extra_entries: &[ModelEntry],
) -> Result<ModelRegistry> {
    let mut registry = ModelRegistry::load(auth, Some(models_path.to_path_buf()));
    if let Some(error) = registry.error() {
        eprintln!("Warning: models.json error: {error}");
    }
    if !extension_bindings.is_empty() || !extra_entries.is_empty() {
        registry.merge_extension_registry(extension_bindings, extra_entries.to_vec())?;
    }
    Ok(registry)
}

#[allow(clippy::too_many_arguments)]
async fn resolve_selection_with_auth(
    cli: &mut cli::Cli,
    config: &Config,
    session: &Session,
    cwd: &Path,
    model_registry: &mut ModelRegistry,
    scoped_patterns: &[String],
    auth: &mut AuthStorage,
    models_path: &Path,
    allow_setup_prompt: bool,
    extension_bindings: &[ExtensionProviderBinding],
    extra_entries: &[ModelEntry],
) -> Result<Option<(pi::app::ModelSelection, Option<String>)>> {
    loop {
        let scoped_models = pi::app::resolve_startup_model_scope(
            cli,
            session,
            scoped_patterns,
            model_registry,
            config,
            cwd,
        )?;

        let selection = match pi::app::select_model_and_thinking(
            cli,
            config,
            session,
            model_registry,
            &scoped_models,
            &Config::global_dir(),
        ) {
            Ok(selection) => selection,
            Err(err) => {
                if let Some(startup) = err.downcast_ref::<StartupError>()
                    && allow_setup_prompt
                {
                    if run_first_time_setup(startup, auth, cli, models_path, None).await? {
                        *model_registry = reload_model_registry_with_extra_entries(
                            auth,
                            models_path,
                            extension_bindings,
                            extra_entries,
                        )?;
                        continue;
                    }
                    return Ok(None);
                }
                return Err(err);
            }
        };

        match pi::app::resolve_api_key(auth, cli, &selection.model_entry) {
            // Structured SAP credentials are deliberately resolved in the provider, after
            // custom-header precedence is known. Eager exchange here would touch auth.json or
            // the network even when a complete Authorization override (or authHeader:false)
            // makes those credentials unused.
            Ok(key) => return Ok(Some((selection, key))),
            Err(err) => {
                if let Some(startup) = err.downcast_ref::<StartupError>()
                    && allow_setup_prompt
                {
                    if run_first_time_setup(
                        startup,
                        auth,
                        cli,
                        models_path,
                        Some(&selection.model_entry),
                    )
                    .await?
                    {
                        *model_registry = reload_model_registry_with_extra_entries(
                            auth,
                            models_path,
                            extension_bindings,
                            extra_entries,
                        )?;
                        continue;
                    }
                    return Ok(None);
                }
                return Err(err);
            }
        }
    }
}

fn should_retry_selection_after_extensions(
    cli: &cli::Cli,
    err: &anyhow::Error,
    has_extensions: bool,
) -> bool {
    if !has_extensions {
        return false;
    }

    let message = err.to_string().to_ascii_lowercase();
    // The complete scope may contain an allowed extension model that has
    // not been registered yet. Defer this decision once; final selection
    // after extension loading must pass the same provider policy.
    if message.contains("[model_scope_disabled]") || message.contains("[model_scope_empty]") {
        return true;
    }
    if cli.provider.is_none() && cli.model.is_none() {
        return false;
    }
    message.contains(" not found") || message.contains("no models available for provider")
}

fn build_extension_bootstrap_selection(
    config: &Config,
    model_registry: &ModelRegistry,
    models_path: &Path,
) -> Result<pi::app::ModelSelection> {
    let model_entry = pi::app::bootstrap_model_entry(model_registry).ok_or_else(|| {
        anyhow::Error::new(StartupError::NoModelsAvailable {
            models_path: models_path.to_path_buf(),
        })
    })?;
    let thinking_level = config
        .default_thinking_level
        .as_deref()
        .and_then(|value| value.parse::<ThinkingLevel>().ok());

    Ok(pi::app::ModelSelection {
        thinking_level: model_entry
            .clamp_thinking_level(thinking_level.unwrap_or(ThinkingLevel::XHigh)),
        model_entry,
        scoped_models: Vec::new(),
        fallback_message: None,
    })
}

/// Print mode's entry to the shared reader. RPC had a byte-alike copy of this
/// that logged nothing; both now call the one definition (bd-u2qv4).
fn context_window_tokens_for_entry(entry: &ModelEntry) -> u32 {
    pi::agent::context_window_tokens_for_entry(entry)
}

/// The tracing filter to install when the user has not asked for one.
///
/// `EnvFilter::from_default_env()` with `RUST_LOG` unset enables nothing above
/// `ERROR`, which meant every diagnostic telling a user their own config was
/// wrong — an unrecognised settings key, an unparseable queue mode, a
/// `session_store` nobody recognises, a `keybindings.json` naming an action
/// that does not exist — was emitted and then dropped on the floor. Nobody
/// sets `RUST_LOG` to discover that their settings file has a typo in it, so
/// the default turns on [`pi::config::USER_DIAGNOSTIC_TARGET`], which those
/// messages share, and leaves every module exactly as quiet as it was.
///
/// Setting `RUST_LOG` still replaces this wholesale, including to silence it.
fn default_log_filter() -> EnvFilter {
    default_log_filter_for(std::env::var("RUST_LOG").ok().as_deref())
}

/// [`default_log_filter`] with `RUST_LOG` supplied, so it can be tested without
/// mutating the environment of a parallel test binary. `None` means unset;
/// `Some("")` is `RUST_LOG=`, which has always meant "no directives".
fn default_log_filter_for(rust_log: Option<&str>) -> EnvFilter {
    let filter = EnvFilter::new(rust_log.unwrap_or_default());
    if rust_log.is_some() {
        return filter;
    }
    match format!("{}=warn", pi::config::USER_DIAGNOSTIC_TARGET).parse() {
        Ok(directive) => filter.add_directive(directive),
        // A module path and a level always parse. If that ever stops being
        // true, losing the settings warnings beats refusing to start.
        Err(_) => filter,
    }
}

fn read_recovery_report(
    source: &Path,
    allow_torn_tail: bool,
) -> Result<pi::session_recovery::RecoveryReport> {
    use pi::session_recovery::{RecoveryTailPolicy, recover_session_text_with_policy};

    let policy = if allow_torn_tail {
        RecoveryTailPolicy::AllowTornTail
    } else {
        RecoveryTailPolicy::RequireComplete
    };
    Ok(recover_session_text_with_policy(source, policy)?)
}

fn handle_recover_blocking(
    report: &pi::session_recovery::RecoveryReport,
    output: Option<&Path>,
    session_output: Option<&Path>,
    json_output: bool,
    active: bool,
    branch: Option<&str>,
    root: bool,
) -> Result<()> {
    if let Some(destination) = session_output {
        let selected = if root { Some("") } else { branch };
        let id = report.fork_text_session(destination, selected)?;
        if let Some(tail) = report.torn_tail() {
            let _ = writeln!(std::io::stderr().lock(), "{tail}");
        }
        let _ = writeln!(
            std::io::stderr().lock(),
            "Created text-only recovery session {id}. Resume it with pi --session."
        );
        return Ok(());
    }

    let selection = match branch {
        Some(id) => pi::session_recovery::RecoverySelection::Branch(id),
        None if active => pi::session_recovery::RecoverySelection::Active,
        None => pi::session_recovery::RecoverySelection::All,
    };
    let format = if json_output {
        pi::session_recovery::RecoveryExport::Json
    } else {
        pi::session_recovery::RecoveryExport::Text(selection)
    };

    if let Some(destination) = output {
        report.export_file(destination, format)?;
        return Ok(());
    }

    let stdout = std::io::stdout();
    let mut writer = stdout.lock();
    match format {
        pi::session_recovery::RecoveryExport::Json => report.write_json(&mut writer)?,
        pi::session_recovery::RecoveryExport::Text(selection) => {
            report.write_selected_text(selection, &mut writer)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn main_impl() -> Result<()> {
    // Fast-path standalone `--version` / `-v` before constructing Clap's full
    // Command metadata so startup/idle RSS stays minimal while preserving
    // multi-argument conflict validation (such as `pi --fetch-models --version`).
    {
        let mut args = std::env::args_os();
        if let (Some(_bin), Some(only_arg), None) = (args.next(), args.next(), args.next())
            && (only_arg == "--version" || only_arg == "-v")
        {
            print_version()?;
            return Ok(());
        }
    }

    // Parse CLI arguments
    let Some((mut cli, extension_flags, raw_args)) = parse_cli_from_env()? else {
        return Ok(());
    };
    pi::interactive::configure_terminal_resume_for_cli(&raw_args);

    validate_fetch_models_is_standalone(&cli, &extension_flags, &raw_args)?;
    if cli.version {
        print_version()?;
        return Ok(());
    }

    prepare_web_companion_launch(
        &mut cli,
        io::stdin().is_terminal() && io::stdout().is_terminal(),
    )?;
    if cli.session_workdir.is_some() && cli.command.is_some() {
        bail!("--session-workdir requires resuming an existing --session");
    }

    // Recovery intentionally precedes crash capture, config/auth loading,
    // migrations, resource discovery, tracing, and async-runtime startup.
    if let Some(cli::Commands::Recover {
        source,
        output,
        session_output,
        json,
        active,
        branch,
        root,
        allow_torn_tail,
    }) = &cli.command
    {
        let report = read_recovery_report(source, *allow_torn_tail)?;
        handle_recover_blocking(
            &report,
            output.as_deref(),
            session_output.as_deref(),
            *json,
            *active,
            branch.as_deref(),
            *root,
        )?;
        return Ok(());
    }

    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));

    // Crash capture (bd-cv653.7.12): bundles land under the agent dir;
    let crash_agent_dir = pi::config::Config::global_dir();
    pi::crash::install(&crash_agent_dir, None);
    let _ = pi::crash::emit_startup_notice(&crash_agent_dir);
    if cli.crash_test {
        pi::crash::record_operation("crash-test injected panic".to_string());
        panic!("pi --crash-test: intentional panic for bundle verification");
    }
    // Sampling profiler (bd-cv653.7.12.1): opt-in via --profile /
    // PI_PROFILE=1 and the `profiler` feature. Snapshots land under
    // <agent-dir>/profiles/ every 10s so hard exits keep the last window.
    #[cfg(feature = "profiler")]
    if cli.profile || std::env::var_os("PI_PROFILE").is_some_and(|v| v != "0" && !v.is_empty()) {
        match pi::profiler::start() {
            Ok(()) => {
                tracing::info!(event = "pi.profile.start", hz = pi::profiler::SAMPLE_HZ);
                pi::profiler::spawn_snapshot_thread(&crash_agent_dir);
            }
            Err(err) => eprintln!("warning: profiler: {err}"),
        }
    }
    if cli.rpc && cli.mode.is_none() {
        cli.mode = Some("rpc".to_string());
    }
    note_machine_output_mode(cli.mode.as_deref());

    let package_subcommand_trust = cli
        .command
        .as_ref()
        .filter(|command| subcommand_uses_package_manager(command))
        .map(|_| establish_package_subcommand_trust(&cwd, cli.trust))
        .transpose()?;

    // Ultra-fast paths that don't need tracing or the async runtime.
    if let Some(command) = &cli.command {
        let project_trusted = package_subcommand_trust;
        match command {
            cli::Commands::Install { source, local } => {
                let manager =
                    PackageManager::new(cwd).with_project_trust(project_trusted.unwrap_or(false));
                handle_package_install_blocking(&manager, source, *local)?;
                return Ok(());
            }
            cli::Commands::Remove { source, local } => {
                let manager =
                    PackageManager::new(cwd).with_project_trust(project_trusted.unwrap_or(false));
                handle_package_remove_blocking(&manager, source, *local)?;
                return Ok(());
            }
            cli::Commands::Update { source } => {
                let manager =
                    PackageManager::new(cwd).with_project_trust(project_trusted.unwrap_or(false));
                handle_package_update_blocking(&manager, source.as_deref())?;
                return Ok(());
            }
            cli::Commands::ContextPreview {
                format,
                bead,
                changed_paths,
                failing_command,
                max_items,
                max_bytes,
                query,
            } => {
                handle_context_preview_blocking(
                    &cwd,
                    format,
                    bead.as_deref(),
                    changed_paths,
                    failing_command.as_deref(),
                    *max_items,
                    *max_bytes,
                    query,
                )?;
                return Ok(());
            }
            cli::Commands::SwarmProgress {
                input,
                since,
                format,
                out_json,
                out_text,
            } => {
                handle_swarm_progress_blocking(
                    &cwd,
                    input,
                    since.as_deref(),
                    format,
                    out_json.as_deref(),
                    out_text.as_deref(),
                )?;
                return Ok(());
            }
            cli::Commands::SwarmReplayPreview {
                trace,
                policies,
                format,
                out_json,
                out_text,
                generated_at,
            } => {
                handle_swarm_replay_preview_blocking(
                    &cwd,
                    trace,
                    policies,
                    format,
                    out_json.as_deref(),
                    out_text.as_deref(),
                    generated_at.as_deref(),
                )?;
                return Ok(());
            }
            cli::Commands::ValidationBroker { command } => {
                handle_validation_broker_blocking(&cwd, command)?;
                return Ok(());
            }
            cli::Commands::List => {
                let manager =
                    PackageManager::new(cwd).with_project_trust(project_trusted.unwrap_or(false));
                handle_package_list_blocking(&manager)?;
                return Ok(());
            }
            cli::Commands::Info { name } => {
                handle_info_blocking(name)?;
                return Ok(());
            }
            cli::Commands::Search {
                query,
                tag,
                sort,
                limit,
            } if handle_search_blocking(query, tag.as_deref(), sort, *limit)? => {
                return Ok(());
            }
            cli::Commands::Doctor {
                path,
                format,
                policy,
                fix,
                only,
            } => {
                handle_doctor(
                    &cwd,
                    path.as_deref(),
                    format,
                    policy.as_deref(),
                    *fix,
                    only.as_deref(),
                )?;
                return Ok(());
            }
            cli::Commands::Config { show, paths, json } => {
                if *paths && !*show && !*json {
                    handle_config_paths_fast(&cwd);
                    return Ok(());
                }
                if !*paths && (*show || *json) {
                    let manager = PackageManager::new(cwd.clone())
                        .with_project_trust(project_trusted.unwrap_or(false));
                    let entries = manager.list_packages_blocking()?;
                    if entries.is_empty() {
                        if *show {
                            handle_config_show_fast(&cwd);
                            return Ok(());
                        }
                        if *json {
                            handle_config_json_fast(&cwd)?;
                            return Ok(());
                        }
                    } else if let Some(packages) =
                        collect_config_packages_blocking(&manager, entries)?
                    {
                        let report = build_config_report(&cwd, &packages);
                        if *json {
                            println!("{}", serde_json::to_string_pretty(&report)?);
                        } else {
                            print_config_report(&report, true);
                        }
                        return Ok(());
                    }
                }
            }
            _ => {}
        }
    }

    if cli.explain_extension_policy {
        let config = Config::load()?;
        let resolved =
            config.resolve_extension_policy_with_metadata(cli.extension_policy.as_deref());
        print_resolved_extension_policy(&resolved)?;
        return Ok(());
    }

    if cli.explain_repair_policy {
        let config = Config::load()?;
        let resolved = config.resolve_repair_policy_with_metadata(cli.repair_policy.as_deref());
        print_resolved_repair_policy(&resolved)?;
        return Ok(());
    }

    // List-providers is a fast offline query that uses only static metadata.
    if cli.list_providers {
        list_providers(
            cli.mode
                .as_deref()
                .is_some_and(|mode| mode.eq_ignore_ascii_case("json")),
        );
        return Ok(());
    }

    // List-models is an offline query; avoid loading resources or booting the runtime when possible.
    //
    // IMPORTANT: if extension compat scanning is enabled, or explicit CLI extensions are provided,
    // we must boot the normal startup path so the compat ledger can be emitted deterministically.
    if cli.command.is_none()
        && let Some(pattern) = &cli.list_models
    {
        let compat_scan_enabled = std::env::var("PI_EXT_COMPAT_SCAN").is_ok_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        });
        let has_cli_extensions = !cli.extension.is_empty();

        if !compat_scan_enabled && !has_cli_extensions {
            // Note: we intentionally skip OAuth refresh here to keep this path fast and offline.
            let models_path = default_models_path(&Config::global_dir());
            if let Some(payload) = load_list_models_cache(&models_path) {
                if let Some(error) = &payload.error {
                    eprintln!("Warning: models.json error: {error}");
                }
                list_models_from_cached_rows(&payload.rows, pattern.as_deref());
                return Ok(());
            }

            let auth = AuthStorage::load(Config::auth_path())?;
            let registry = ModelRegistry::load_for_listing(&auth, Some(models_path.clone()));
            let error = registry.error().map(std::string::ToString::to_string);
            if let Some(error) = &error {
                eprintln!("Warning: models.json error: {error}");
            }

            let mut models = registry.available_models();
            models.sort_by(|a, b| {
                let provider_cmp = a.model.provider.cmp(&b.model.provider);
                if matches!(provider_cmp, std::cmp::Ordering::Equal) {
                    a.model.id.cmp(&b.model.id)
                } else {
                    provider_cmp
                }
            });
            let rows = build_model_rows(&models);
            let payload = ListModelsCachePayload {
                error,
                rows: rows
                    .into_iter()
                    .map(
                        |(provider, model, context, max_out, thinking, images)| CachedModelRow {
                            provider,
                            model,
                            context,
                            max_out,
                            thinking,
                            images,
                        },
                    )
                    .collect(),
            };
            save_list_models_cache(&models_path, &payload);
            list_models_from_cached_rows(&payload.rows, pattern.as_deref());
            return Ok(());
        }
    }

    let piped_stdin = if cli.command.is_none()
        && cli.fetch_models.is_none()
        && !cli.acp
        && cli.mode.as_deref().is_none_or(|mode| mode.ne("rpc"))
    {
        let stdin_content = read_piped_stdin()?;
        pi::app::apply_piped_stdin(&mut cli, stdin_content)
    } else {
        None
    };

    if !cli.print && cli.mode.is_none() && !cli.message_args().is_empty() {
        cli.print = true;
    }

    pi::app::normalize_cli(&mut cli);

    let early_mode = cli.mode.clone().unwrap_or_else(|| {
        if !cli.print && cli.export.is_none() {
            "interactive".to_string()
        } else {
            "text".to_string()
        }
    });
    if cli.wait_async && !matches!(early_mode.as_str(), "text" | "json") {
        return Err(pi::error::Error::validation(
            "--wait-async requires print mode (-p, --mode text, or --mode json)",
        )
        .into());
    }
    if cli.worker_yield && early_mode != "rpc" {
        return Err(pi::error::Error::validation("--worker-yield requires RPC mode").into());
    }
    if cli.command.is_none()
        && cli.fetch_models.is_none()
        && cli.list_models.is_none()
        && matches!(early_mode.as_str(), "text" | "json")
        && cli.export.is_none()
        && piped_stdin.is_none()
        && cli.file_args().is_empty()
        && cli
            .message_args()
            .iter()
            .all(|message| message.trim().is_empty())
    {
        return Err(print_input_required());
    }

    // Initialize logging (skip for ultra-fast paths like --version).
    // The TUI-aware writer targets stderr normally but diverts to
    // `<global_dir>/logs/tui.log` while the interactive TUI owns the
    // terminal, so tracing output (e.g. RUST_LOG=info) can never be painted
    // into the alt-screen transcript (bd-trkef).
    tracing_subscriber::fmt()
        .with_env_filter(default_log_filter())
        .with_target(false)
        .with_writer(|| pi::tui::TuiAwareLogWriter)
        .init();

    // Run the application
    let reactor = create_reactor()?;
    let runtime = RuntimeBuilder::multi_thread()
        .blocking_threads(1, 2)
        .thread_stack_size(RUNTIME_WORKER_STACK_BYTES)
        .with_reactor(reactor)
        .build()
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let handle = runtime.handle();
    let result = runtime.block_on(run(
        cli,
        extension_flags,
        handle,
        package_subcommand_trust,
        piped_stdin,
    ));
    // `run()` owns graceful application shutdown. Exiting here avoids waiting on
    // runtime-owned background tasks after the CLI/TUI has already finished.
    // Background bash jobs are session-scoped (bd-cv653.3.10): kill any
    // survivors so no orphan daemons outlive the session.
    pi::jobs::shutdown_all();
    // Non-detached hub services are session-scoped too (bd-cv653.5.4).
    pi::hub::shutdown_session_services();
    match result {
        Ok(()) => std::process::exit(0),
        Err(err) => report_fatal_error_and_exit(&err),
    }
}

fn print_error_with_hints(err: &anyhow::Error) {
    eprint!("{}", format_error_with_hints(err));
}

fn format_error_with_hints(err: &anyhow::Error) -> String {
    for cause in err.chain() {
        if let Some(pi_error) = cause.downcast_ref::<pi::error::Error>() {
            let formatted = pi::error_hints::format_error_with_hints(pi_error);
            let outer_context = err.to_string();
            return if outer_context == pi_error.to_string() {
                formatted
            } else {
                format!("{outer_context}\n{formatted}")
            };
        }
    }

    format!("{err:?}\n")
}

fn exit_code_for_error(err: &anyhow::Error) -> i32 {
    if err.chain().any(|cause| {
        cause
            .downcast_ref::<pi::error::Error>()
            .is_some_and(|error| matches!(error, pi::error::Error::CostCap { .. }))
    }) {
        return EXIT_CODE_COST_CAP;
    }
    if err
        .chain()
        .any(|cause| cause.downcast_ref::<ApprovalSurfaceUnavailable>().is_some())
    {
        return EXIT_CODE_APPROVAL_UNAVAILABLE;
    }
    if err.chain().any(|cause| {
        cause
            .downcast_ref::<ConfiguredResourceLoadFailed>()
            .is_some()
    }) {
        return EXIT_CODE_RESOURCE_LOAD_FAILED;
    }
    if is_usage_error(err) {
        EXIT_CODE_USAGE
    } else {
        EXIT_CODE_FAILURE
    }
}

fn is_usage_error(err: &anyhow::Error) -> bool {
    if err
        .chain()
        .any(|cause| cause.downcast_ref::<clap::Error>().is_some())
    {
        return true;
    }

    if err.chain().any(|cause| {
        cause
            .downcast_ref::<pi::error::Error>()
            .is_some_and(|pi_error| matches!(pi_error, pi::error::Error::Validation(_)))
    }) {
        return true;
    }

    let message = err.to_string().to_ascii_lowercase();
    USAGE_ERROR_PATTERNS
        .iter()
        .any(|pattern| message.contains(pattern))
}

fn validate_theme_path_spec(theme_spec: Option<&str>, cwd: &Path) -> Result<()> {
    if let Some(theme_spec) = theme_spec
        && pi::theme::looks_like_theme_path(theme_spec)
    {
        pi::theme::Theme::resolve_spec(theme_spec, cwd).map_err(anyhow::Error::new)?;
    }
    Ok(())
}

fn policy_config_example(profile: &str, allow_dangerous: bool) -> serde_json::Value {
    serde_json::json!({
        "extensionPolicy": {
            "profile": profile,
            "allowDangerous": allow_dangerous,
        }
    })
}

fn policy_default_toggle_example(default_permissive: bool) -> serde_json::Value {
    serde_json::json!({
        "extensionPolicy": {
            "defaultPermissive": default_permissive,
        }
    })
}

fn extension_policy_migration_guardrails(
    resolved: &pi::config::ResolvedExtensionPolicy,
) -> serde_json::Value {
    serde_json::json!({
        "default_profile": "permissive",
        "active_default_profile": resolved.profile_source.eq("default") && resolved.effective_profile.eq("permissive"),
        "profile_source": resolved.profile_source,
        "permissive_by_default_reason": "Fresh installs favor extension compatibility and custom UI out of the box.",
        "override_cli": {
            "safe_strict_mode": "pi --extension-policy safe <your command>",
            "balanced_prompt_mode": "pi --extension-policy balanced <your command>",
            "balanced_with_dangerous_caps": "PI_EXTENSION_ALLOW_DANGEROUS=1 pi --extension-policy balanced <your command>",
            "explicit_permissive": "pi --extension-policy permissive <your command>",
        },
        "settings_examples": {
            "default_permissive": policy_default_toggle_example(true),
            "default_safe": policy_default_toggle_example(false),
            "safe_strict_mode": policy_config_example("safe", false),
            "balanced_prompt_mode": policy_config_example("balanced", false),
            "balanced_with_dangerous_caps": policy_config_example("balanced", true),
            "explicit_permissive": policy_config_example("permissive", false),
        },
        "revert_to_safe_cli": "pi --extension-policy safe <your command>",
    })
}

const fn maybe_print_extension_policy_migration_notice(
    _resolved: &pi::config::ResolvedExtensionPolicy,
) {
}

fn policy_reason_detail(reason: &str) -> &'static str {
    match reason {
        "extension_deny" => "Denied by an extension-specific override.",
        "deny_caps" => "Denied by the global deny list.",
        "extension_allow" => "Allowed by an extension-specific override.",
        "default_caps" => "Allowed by profile defaults.",
        "not_in_default_caps" => "Not part of profile defaults in strict mode.",
        "prompt_required" => "Requires an explicit runtime prompt decision.",
        "permissive" => "Allowed because permissive mode bypasses prompts.",
        "empty_capability" => "Invalid request: capability name is empty.",
        _ => "Policy engine returned an implementation-defined reason.",
    }
}

fn capability_remediation(capability: Capability, decision: PolicyDecision) -> serde_json::Value {
    let is_dangerous = capability.is_dangerous();

    let (to_allow_cli, to_allow_config, recommendation) = match (is_dangerous, decision) {
        (true, PolicyDecision::Deny) => (
            vec![
                "PI_EXTENSION_ALLOW_DANGEROUS=1 pi --extension-policy balanced <your command>",
                "pi --extension-policy permissive <your command>",
            ],
            vec![
                policy_config_example("balanced", true),
                policy_config_example("permissive", false),
            ],
            "Prefer balanced + allowDangerous=true over permissive for narrower blast radius.",
        ),
        (true, PolicyDecision::Prompt) => (
            vec![
                "Approve the runtime capability prompt (Allow once/always).",
                "pi --extension-policy permissive <your command>",
            ],
            vec![
                policy_config_example("balanced", true),
                policy_config_example("permissive", false),
            ],
            "Use prompt approvals first; move to permissive only if prompts are operationally impossible.",
        ),
        (true, PolicyDecision::Allow) => (
            Vec::new(),
            Vec::new(),
            "Capability is already allowed; keep this only if the extension truly needs it.",
        ),
        (false, PolicyDecision::Deny) => (
            vec![
                "pi --extension-policy balanced <your command>",
                "pi --extension-policy permissive <your command>",
            ],
            vec![
                policy_config_example("balanced", false),
                policy_config_example("permissive", false),
            ],
            "Balanced is usually enough; permissive should be temporary.",
        ),
        (false, PolicyDecision::Prompt) => (
            vec![
                "Approve the runtime capability prompt (Allow once/always).",
                "pi --extension-policy permissive <your command>",
            ],
            vec![
                policy_config_example("balanced", false),
                policy_config_example("permissive", false),
            ],
            "Prompt mode keeps explicit approval in the loop while preserving least privilege.",
        ),
        (false, PolicyDecision::Allow) => (
            Vec::new(),
            Vec::new(),
            "Capability is already allowed in the active profile.",
        ),
    };

    let to_restrict_cli = if is_dangerous {
        vec![
            "pi --extension-policy balanced <your command>",
            "pi --extension-policy safe <your command>",
        ]
    } else {
        vec!["pi --extension-policy safe <your command>"]
    };
    let to_restrict_config = if is_dangerous {
        vec![
            policy_config_example("balanced", false),
            policy_config_example("safe", false),
        ]
    } else {
        vec![policy_config_example("safe", false)]
    };

    serde_json::json!({
        "dangerous_capability": is_dangerous,
        "to_allow_cli": to_allow_cli,
        "to_allow_config_examples": to_allow_config,
        "to_restrict_cli": to_restrict_cli,
        "to_restrict_config_examples": to_restrict_config,
        "recommendation": recommendation,
    })
}

fn print_resolved_extension_policy(resolved: &pi::config::ResolvedExtensionPolicy) -> Result<()> {
    let capability_decisions = ALL_CAPABILITIES
        .iter()
        .map(|capability| {
            let check = resolved.policy.evaluate(capability.as_str());
            serde_json::json!({
                "capability": capability.as_str(),
                "decision": check.decision,
                "reason": check.reason,
                "reason_detail": policy_reason_detail(&check.reason),
                "remediation": capability_remediation(*capability, check.decision),
            })
        })
        .collect::<Vec<_>>();

    let dangerous_capabilities = Capability::dangerous_list()
        .iter()
        .map(|capability| {
            let check = resolved.policy.evaluate(capability.as_str());
            serde_json::json!({
                "capability": capability.as_str(),
                "decision": check.decision,
                "reason": check.reason,
                "reason_detail": policy_reason_detail(&check.reason),
                "remediation": capability_remediation(*capability, check.decision),
            })
        })
        .collect::<Vec<_>>();

    let profile_presets = serde_json::json!([
        {
            "profile": "safe",
            "summary": "Strict deny-by-default profile.",
            "cli": "pi --extension-policy safe <your command>",
            "config_example": policy_config_example("safe", false),
        },
        {
            "profile": "balanced",
            "summary": "Prompt-based profile (legacy alias: standard).",
            "cli": "pi --extension-policy balanced <your command>",
            "config_example": policy_config_example("balanced", false),
        },
        {
            "profile": "permissive",
            "summary": "Allow-most profile for compatibility-first workflows.",
            "cli": "pi --extension-policy permissive <your command>",
            "config_example": policy_config_example("permissive", false),
        },
    ]);

    let payload = serde_json::json!({
        "requested_profile": resolved.requested_profile,
        "effective_profile": resolved.effective_profile,
        "profile_aliases": {
            "standard": "balanced",
        },
        "profile_source": resolved.profile_source,
        "allow_dangerous": resolved.allow_dangerous,
        "profile_presets": profile_presets,
        "dangerous_capability_opt_in": {
            "cli": "PI_EXTENSION_ALLOW_DANGEROUS=1 pi --extension-policy balanced <your command>",
            "env_var": "PI_EXTENSION_ALLOW_DANGEROUS=1",
            "config_example": policy_config_example("balanced", true),
        },
        "migration_guardrails": extension_policy_migration_guardrails(resolved),
        "mode": resolved.policy.mode,
        "default_caps": resolved.policy.default_caps.clone(),
        "deny_caps": resolved.policy.deny_caps.clone(),
        "dangerous_capabilities": dangerous_capabilities,
        "capability_decisions": capability_decisions,
    });

    println!("{}", serde_json::to_string_pretty(&payload)?);
    Ok(())
}

fn print_resolved_repair_policy(resolved: &pi::config::ResolvedRepairPolicy) -> Result<()> {
    let payload = serde_json::json!({
        "requested_mode": resolved.requested_mode,
        "effective_mode": resolved.effective_mode,
        "source": resolved.source,
        "modes": {
            "off": "Disable all repair functionality.",
            "suggest": "Only suggest fixes in diagnostics (default).",
            "auto-safe": "Automatically apply safe fixes (e.g., config updates).",
            "auto-strict": "Automatically apply all fixes including code changes.",
        },
        "cli_override": "pi --repair-policy <mode> <your command>",
        "env_var": "PI_REPAIR_POLICY=<mode>",
    });

    println!("{}", serde_json::to_string_pretty(&payload)?);
    Ok(())
}

/// The advisor (bd-cv653.3.3), for either interactive stack: only when the
/// advisor role resolves a model AND its credentials exist. Otherwise `None`,
/// and the turn hook never runs (zero-overhead rule).
fn advisor_options(
    cli: &cli::Cli,
    config: &Config,
    model_registry: &ModelRegistry,
    auth: &AuthStorage,
    primary_entry: &pi::models::ModelEntry,
) -> Option<pi::advisor::AdvisorOptions> {
    if !config.advisor_enabled() {
        return None;
    }
    let entry =
        pi::app::resolve_role_model(pi::models::ModelRole::Advisor, cli, config, model_registry)?
            .model_entry;
    match pi::advisor::AdvisorOptions::for_model_entry(
        &entry,
        primary_entry,
        cli.api_key.as_deref(),
        auth,
    ) {
        Ok(Some(mut options)) => {
            options.timeout = Duration::from_secs(config.advisor_timeout_secs());
            options.continue_severity = config.advisor_continue_severity();
            Some(options)
        }
        Ok(None) => {
            tracing::info!(
                event = "pi.advisor.no_credentials",
                "advisor role configured but credentials missing; advisor disabled"
            );
            None
        }
        Err(err) => {
            tracing::warn!(
                event = "pi.advisor.provider_failed",
                error = %err,
                "advisor provider construction failed; advisor disabled"
            );
            None
        }
    }
}

const fn cli_uses_runtime_session(cli: &cli::Cli) -> bool {
    cli.command.is_none()
        && cli.fetch_models.is_none()
        && cli.export.is_none()
        && cli.list_models.is_none()
        && !cli.acp
}

fn cli_session_path_exists(path: &Path) -> io::Result<bool> {
    // A dangling symlink is an existing, invalid source, not a new session.
    match std::fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

fn invocation_path(path: &Path, invocation_cwd: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        invocation_cwd.join(path)
    }
}

#[allow(clippy::unnecessary_debug_formatting)]
fn cli_path_string(path: &Path) -> Result<String> {
    path.to_str()
        .map(str::to_owned)
        .ok_or_else(|| anyhow::anyhow!("Session selection requires a UTF-8 path: {path:?}"))
}

/// Select the original store before project trust, configuration or tools.
/// Session locators are anchored to the invocation directory; runtime paths
/// are resolved later, against the saved workspace. No process cwd is changed.
#[allow(clippy::too_many_lines, clippy::unnecessary_debug_formatting)]
async fn resolve_cli_session_workdir(
    cli: &mut cli::Cli,
    invocation_cwd: &Path,
) -> Result<Option<pi::session_workdir::SavedSessionWorkdir>> {
    if !cli_uses_runtime_session(cli) {
        if cli.session_workdir.is_some() {
            bail!("--session-workdir requires resuming an existing --session");
        }
        return Ok(None);
    }
    if cli.no_session {
        return Ok(None);
    }
    if let Some(path) = &cli.session_dir {
        cli.session_dir = Some(cli_path_string(&invocation_path(
            Path::new(path),
            invocation_cwd,
        ))?);
    }
    let selected = if let Some(path) = &cli.session {
        Some(invocation_path(Path::new(path), invocation_cwd))
    } else if cli.resume {
        // The destination's project settings cannot be read until the picker
        // has selected it. Only global picker preferences are safe here.
        let picker_config = Config::load_global_only()?;
        let input = picker_config
            .session_picker_input
            .filter(|value| *value > 0)
            .map(|value| value.to_string());
        Box::pin(Session::resume_with_picker(
            cli.session_dir.as_deref().map(Path::new),
            &picker_config,
            input,
        ))
        .await?
        .path
    } else if cli.r#continue {
        Session::recent_session_path_in_dir(cli.session_dir.as_deref().map(Path::new)).await?
    } else {
        None
    };
    // Do not scan or open a second picker after project startup. In particular,
    // FTUI must receive exactly the same selected store as classic/RPC.
    cli.resume = false;
    cli.r#continue = false;
    let Some(path) = selected else {
        return Ok(None);
    };
    let path = invocation_path(&path, invocation_cwd);
    cli.session = Some(cli_path_string(&path)?);
    if !cli_session_path_exists(&path)? {
        if cli.session_workdir.is_some() {
            bail!("--session-workdir requires an existing --session file: {path:?}");
        }
        return Ok(None);
    }

    let mut saved = pi::session_workdir::inspect_saved_session_workdir(&path).await?;
    let session_path = cli_path_string(&saved.source_path)?;
    cli.session = Some(session_path.clone());
    if let Some(target) = &cli.session_workdir {
        let target = invocation_path(target, invocation_cwd);
        let (mut session, diagnostics) = Session::open_with_diagnostics(&session_path).await?;
        if !diagnostics.skipped_entries.is_empty() || !diagnostics.orphaned_parent_links.is_empty()
        {
            bail!(
                "PI_SESSION_RECOVERY_DIAGNOSTICS: inspect this session with --session-audit before workdir recovery"
            );
        }
        saved.check_loaded_session(&session)?;
        if pi::session_workdir::attach_session_workdir(&mut session, &target)? {
            // Explicit consent only becomes effective after its provenance is
            // durable. A save failure must not launch tools in the new project.
            session.save().await?;
        }
        saved = pi::session_workdir::inspect_saved_session_workdir(&saved.source_path).await?;
    }
    Ok(Some(saved))
}

/// Native operator commands supplied directly on the print command line.
#[derive(Debug, PartialEq, Eq)]
enum PrintMcpCommand {
    List,
    Inspect(String),
    Trust(String),
    Deny(String),
    Test(String),
    Refresh(Option<String>),
    Reauthenticate(String),
    Unauthenticate(String),
}

impl PrintMcpCommand {
    const fn rpc_name(&self) -> &'static str {
        match self {
            Self::List => "mcp_list",
            Self::Inspect(_) => "mcp_inspect",
            Self::Trust(_) => "mcp_trust",
            Self::Deny(_) => "mcp_deny",
            Self::Test(_) => "mcp_test",
            Self::Refresh(_) => "mcp_refresh",
            Self::Reauthenticate(_) => "mcp_reauth",
            Self::Unauthenticate(_) => "mcp_unauth",
        }
    }
}

/// Read original argv before files or prompt resources can supply text. One
/// quoted argument preserves exact names, including internal whitespace.
fn print_mcp_command(cli: &cli::Cli, piped_stdin: Option<&str>) -> Result<Option<PrintMcpCommand>> {
    let print_mode = cli
        .mode
        .as_deref()
        .map_or(cli.print, |mode| matches!(mode, "text" | "json"));
    if !print_mode || cli.acp || cli.export.is_some() || cli.list_models.is_some() {
        return Ok(None);
    }
    let messages = cli.message_args();
    let candidate = messages.iter().find_map(|text| {
        let rest = text.trim().strip_prefix("/mcp")?;
        (rest.is_empty() || rest.starts_with(char::is_whitespace)).then_some((rest.trim(), *text))
    });
    let Some((rest, original)) = candidate else {
        return Ok(None);
    };
    if messages.len() != 1 || !cli.file_args().is_empty() || piped_stdin.is_some() {
        bail!(
            "MCP operator commands require one standalone quoted argument, without piped input or file attachments"
        );
    }
    if original.contains(['\r', '\n']) {
        bail!("An MCP operator command must be on one line");
    }
    let (verb, name) = rest
        .split_once(char::is_whitespace)
        .map_or((rest, None), |(verb, name)| {
            (verb, Some(name.trim()).filter(|name| !name.is_empty()))
        });
    let command = match (verb, name) {
        ("" | "list", None) => PrintMcpCommand::List,
        ("inspect", Some(name)) => PrintMcpCommand::Inspect(name.to_string()),
        ("trust", Some(name)) => PrintMcpCommand::Trust(name.to_string()),
        ("deny", Some(name)) => PrintMcpCommand::Deny(name.to_string()),
        ("test", Some(name)) => PrintMcpCommand::Test(name.to_string()),
        ("refresh", name) => PrintMcpCommand::Refresh(name.map(str::to_string)),
        ("reauth", Some(name)) => PrintMcpCommand::Reauthenticate(name.to_string()),
        ("unauth", Some(name)) => PrintMcpCommand::Unauthenticate(name.to_string()),
        _ => bail!(
            "Usage: /mcp list | inspect NAME | trust NAME | deny NAME | test NAME | refresh [NAME] | reauth NAME | unauth NAME"
        ),
    };
    Ok(Some(command))
}

async fn execute_print_mcp_command(
    manager: &pi::mcp::McpManager,
    command: &PrintMcpCommand,
    on_url: Arc<dyn Fn(&str) + Send + Sync>,
) -> pi::error::Result<Value> {
    match command {
        PrintMcpCommand::List => Ok(json!({"servers": manager.list()})),
        PrintMcpCommand::Inspect(name) => {
            let server = manager
                .list()
                .into_iter()
                .find(|server| server.name == *name)
                .ok_or_else(|| {
                    pi::error::Error::tool(
                        "mcp",
                        format!("[MCP_UNKNOWN_SERVER] unknown server {name:?}; use /mcp list"),
                    )
                })?;
            Ok(json!({"server": server}))
        }
        PrintMcpCommand::Trust(name) => {
            let tools = manager.trust(name).await?;
            Ok(json!({"server": name, "trusted": true, "tools": tools.len()}))
        }
        PrintMcpCommand::Deny(name) => {
            manager.deny(name).await?;
            Ok(json!({"server": name, "trusted": false}))
        }
        PrintMcpCommand::Test(name) => {
            let tools = manager.test(name).await?;
            Ok(json!({"server": name, "tools": tools.len()}))
        }
        PrintMcpCommand::Refresh(Some(name)) => {
            let tools = manager.refresh_tools(name).await?;
            Ok(json!({"server": name, "tools": tools.len()}))
        }
        PrintMcpCommand::Refresh(None) => {
            manager.connect_trusted().await;
            Ok(json!({"servers": manager.list()}))
        }
        PrintMcpCommand::Reauthenticate(name) => {
            Box::pin(manager.reauthenticate(name, None, on_url)).await?;
            let tools = manager
                .list()
                .iter()
                .find(|server| server.name == *name)
                .map_or(0, |server| server.tools);
            Ok(json!({"server": name, "authenticated": true, "tools": tools}))
        }
        PrintMcpCommand::Unauthenticate(name) => {
            Box::pin(manager.unauthenticate(name)).await?;
            Ok(json!({"server": name, "authenticated": false, "tools": 0}))
        }
    }
}

/// Run before resources, extensions, or provider credentials load. The startup
/// path still verifies a selected session's workspace before invoking MCP.
/// Native MCP setup must work even when no LLM account has been configured.
#[allow(clippy::too_many_lines)]
async fn run_print_mcp_command(
    command: PrintMcpCommand,
    cli: &cli::Cli,
    cwd: &Path,
    global_dir: &Path,
    project_trusted: bool,
) -> Result<()> {
    let json_mode = cli.mode.as_deref() == Some("json");
    let action = command.rpc_name();
    let auth_server = match &command {
        PrintMcpCommand::Reauthenticate(name) | PrintMcpCommand::Unauthenticate(name) => {
            Some(name.clone())
        }
        _ => None,
    };
    let record_type = if auth_server.is_some() {
        "mcp_auth_result"
    } else {
        "mcp_result"
    };
    let outcome: Result<Value> = async {
        if cli.no_mcp {
            bail!("MCP is disabled by --no-mcp");
        }
        let manager =
            pi::mcp::McpManager::bootstrap(cwd, global_dir, &cli.mcp_config, project_trusted)?;
        let output_error = Arc::new(StdMutex::new(None::<io::Error>));
        let owner = pi::agent_cx::AgentCx::for_current_or_request();
        let on_url: Arc<dyn Fn(&str) + Send + Sync> = {
            let server = auth_server.clone();
            let output_error = Arc::clone(&output_error);
            let owner = owner.clone();
            Arc::new(move |url| {
                let Some(server) = server.as_deref() else {
                    return;
                };
                let output = if json_mode {
                    format!(
                        "{}\n",
                        json!({
                            "type": "mcp_auth_url",
                            "command": "mcp_reauth",
                            "server": server,
                            "url": url,
                        }),
                    )
                } else {
                    format!("Open this URL to sign in to MCP server {server}:\n{url}\n")
                };
                if let Err(error) = emit_text_delta(&output) {
                    *output_error
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(error);
                    // Stop waiting when the sign-in URL could not be delivered.
                    owner.cancel_with(
                        asupersync::types::CancelKind::User,
                        Some("MCP sign-in URL output failed"),
                    );
                }
            })
        };
        let result = owner
            .with_current(Box::pin(execute_print_mcp_command(
                &manager, &command, on_url,
            )))
            .await;
        // This invocation owns its processes and receive tasks, including
        // partial connections left by failed setup or authentication.
        manager.shutdown_all().await;
        let failed_output = output_error
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(error) = failed_output {
            return Err(error.into());
        }
        result.map_err(anyhow::Error::from)
    }
    .await;
    match outcome {
        Ok(data) => {
            let output = if json_mode {
                let record = if auth_server.is_some() {
                    let mut record = data;
                    record["type"] = json!(record_type);
                    record["command"] = json!(action);
                    record["success"] = json!(true);
                    record
                } else {
                    json!({
                        "type": record_type,
                        "command": action,
                        "success": true,
                        "data": data,
                    })
                };
                record.to_string()
            } else {
                serde_json::to_string_pretty(&data)?
            };
            emit_text_delta(&format!("{output}\n"))?;
            Ok(())
        }
        Err(error) => {
            if json_mode {
                let mut record = json!({
                    "type": record_type,
                    "command": action,
                    "success": false,
                    "error": error.to_string(),
                });
                if let Some(server) = auth_server {
                    record["server"] = json!(server);
                }
                emit_text_delta(&format!("{record}\n"))?;
            }
            Err(error)
        }
    }
}

#[cfg(feature = "ftui")]
fn ftui_tool_selection(cli: &cli::Cli, enabled_tools: &[&str]) -> Option<Vec<String>> {
    if cli.no_tools {
        return Some(Vec::new());
    }
    cli.tools.as_ref().map(|_| {
        enabled_tools
            .iter()
            .map(|name| (*name).to_string())
            .collect()
    })
}

fn initial_workspace(cli: &cli::Cli, cwd: &Path) -> Result<pi::workspace::WorkspaceHandle> {
    let mut workspace = pi::workspace::WorkspaceHandle::single(cwd);
    if let Some(path) = cli.workspace_roots_file.as_deref() {
        // Native delegation supplies path authority, not project trust. Load
        // all entries before publishing any root or discovering resources.
        workspace
            .load_child_workspace_roots(&invocation_path(path, cwd))
            .map_err(|error| anyhow::anyhow!("--workspace-roots-file: {error}"))?;
    }
    Ok(workspace)
}

#[allow(
    clippy::too_many_lines,
    clippy::future_not_send,
    clippy::unnecessary_debug_formatting
)]
async fn run(
    mut cli: cli::Cli,
    extension_flags: Vec<cli::ExtensionCliFlag>,
    runtime_handle: RuntimeHandle,
    package_subcommand_trust: Option<bool>,
    piped_stdin: Option<String>,
) -> Result<()> {
    let invocation_cwd = std::env::current_dir()?;
    let requested_session = pi::app::requested_a_session(&cli);
    if cli_uses_runtime_session(&cli)
        && !requested_session
        && (cli.print || matches!(cli.mode.as_deref(), Some("text" | "json")))
    {
        cli.no_session = true;
    }
    let saved_workdir = resolve_cli_session_workdir(&mut cli, &invocation_cwd).await?;
    let cwd = match &saved_workdir {
        Some(saved) => saved.resolve_runtime_cwd(None)?,
        None => invocation_cwd,
    };
    validate_theme_path_spec(cli.theme.as_deref(), &cwd)?;
    for path in &mut cli.mcp_config {
        *path = invocation_path(path, &cwd);
    }

    // Multi-root workspace (bd-cv653.3.12): shared handle threaded through
    // @-file processing, the tool registry, and the interactive host so
    // /add-dir + /remove-dir mutate one live root set (the additional-roots
    // Arc<RwLock> is shared across clones).
    let mut workspace = initial_workspace(&cli, &cwd)?;

    // Subcommands can use HTTP before the runtime configuration below. Normal
    // session startup installs the selected workspace's trusted proxy settings
    // after discovery instead of reading the invocation project's settings.
    if cli.command.is_some() || cli.fetch_models.is_some() {
        for warning in
            pi::http::proxy::configure(Config::load().ok().and_then(|config| config.http).as_ref())
        {
            tracing::warn!("{warning}");
        }
    }

    // Resolve the HTTP request timeout before any provider HTTP client is
    // constructed so the client's single resolution path sees it. The
    // `--request-timeout` flag is bound to the PI_HTTP_REQUEST_TIMEOUT_SECS env
    // var via clap, so `cli.request_timeout` already reflects either the flag
    // or that env var. Config-file values are applied at the lowest precedence
    // before the first provider request. See pi_agent_rust#90.
    if let Some(secs) = cli.request_timeout {
        pi::http::client::set_request_timeout_override(secs);
    }

    if let Some(command) = cli.command.take() {
        let project_trusted = if subcommand_uses_package_manager(&command) {
            match package_subcommand_trust {
                Some(trusted) => trusted,
                None => establish_package_subcommand_trust(&cwd, cli.trust)?,
            }
        } else {
            false
        };
        handle_subcommand(command, &cwd, project_trusted, &mut cli).await?;
        return Ok(());
    }

    if let Some(provider) = cli.fetch_models.take() {
        if cli.request_timeout.is_none()
            && let Some(secs) = Config::load()?.request_timeout_secs
        {
            pi::http::client::set_request_timeout_override(secs);
        }
        handle_fetch_models(
            &provider,
            cli.api_key.as_deref(),
            cli.refresh_models,
            cli.persist_models,
        )
        .await?;
        return Ok(());
    }

    if !cli.no_migrations {
        let migration_report = pi::migrations::run_startup_migrations(&cwd);
        for message in migration_report.messages() {
            eprintln!("{message}");
        }
    }

    let config_path = Config::config_path_override_from_env(&cwd);
    // Workspace trust (GH #151): before any project settings merge or
    // resource resolution, decide whether this workspace's project-local
    // configuration (.pi/settings.json packages, .pi/extensions/) may load
    // and execute. Explicit CLI resource paths are user consent and stay
    // ungated.
    let workspace_trust_guard = {
        // Always scan the complete workspace-controlled execution surface.
        // Even when skills/extensions/themes are disabled or PI_CONFIG_PATH
        // overrides settings, project MCP discovery remains independently
        // enabled and must not bypass this gate. A workspace with no surface
        // returns TrustSource::NoSurface without prompting or persisting.
        let interactive_allowed = cli.command.is_none()
            && cli.export.is_none()
            && !cli.print
            && cli.list_models.is_none()
            && cli.mode.as_deref().is_none_or(|mode| mode == "interactive")
            && io::stdin().is_terminal()
            && io::stdout().is_terminal();
        // trustAllWorkspaces is honored from the GLOBAL settings only: a
        // project file granting itself trust would defeat the gate.
        let trust_all = Config::load_with_roots_and_project_trust(
            config_path.as_deref(),
            &Config::global_dir(),
            &cwd,
            false,
        )
        .ok()
        .and_then(|global| global.trust_all_workspaces)
        .unwrap_or(false);
        let inputs = pi::workspace_trust::TrustInputs {
            cli_trust: cli.trust,
            trust_all_workspaces: trust_all,
            env_override: std::env::var(pi::workspace_trust::TRUST_ENV_VAR).ok(),
            interactive: interactive_allowed,
        };
        let state = pi::workspace_trust::establish(
            &cwd,
            &pi::workspace_trust::WorkspaceTrustStore::default_path(),
            &inputs,
            prompt_workspace_trust,
        )?;
        if !state.trusted {
            if state.source == pi::workspace_trust::TrustSource::NonInteractive {
                eprintln!(
                    "Warning: workspace not trusted (non-interactive session); project-local executable configuration was skipped. Pass --trust once, set {}=trusted, or launch interactively to decide.",
                    pi::workspace_trust::TRUST_ENV_VAR
                );
            } else {
                eprintln!(
                    "Note: project-local executable configuration is disabled for this untrusted workspace. Run with --trust to enable it."
                );
            }
        }
        pi::workspace_trust::WorkspaceTrustGuard::from_established(
            &cwd,
            &state,
            &inputs,
            &Config::global_dir(),
            config_path.as_deref(),
        )
    };
    let workspace_trusted = workspace_trust_guard.trusted();

    let mut config = Config::load_with_roots_and_project_trust(
        config_path.as_deref(),
        &Config::global_dir(),
        &cwd,
        workspace_trusted,
    )?;
    if let Some(policy) = &cli.subagent_fallback_policy {
        policy.apply_to_config(&mut config);
    }
    for warning in pi::http::proxy::configure(config.http.as_ref()) {
        tracing::warn!("{warning}");
    }
    if let Some(theme_spec) = cli.theme.as_deref() {
        // Theme already validated above
        config.theme = Some(theme_spec.to_string());
    }
    if cli.no_mouse_capture {
        // The CLI flag takes precedence over the persisted setting. The
        // PI_NO_MOUSE_CAPTURE env var is read separately by run_interactive so
        // only the literal value `1` is truthy. Workaround for #78.
        config.disable_mouse_capture = Some(true);
    }
    // Apply the persisted request-timeout setting at the lowest precedence:
    // only when neither the CLI flag nor the env var has already supplied one
    // (`cli.request_timeout` reflects both). See pi_agent_rust#90.
    if cli.request_timeout.is_none()
        && let Some(secs) = config.request_timeout_secs
    {
        pi::http::client::set_request_timeout_override(secs);
    }

    // Open and verify the store before resource loading, auth refresh, tool
    // construction or extension prewarm can act on the selected workspace.
    let startup_session = if cli_uses_runtime_session(&cli) {
        let mut session = Box::pin(Session::new(&cli, &config)).await?;
        if let Some(saved) = &saved_workdir {
            saved.check_loaded_session(&session)?;
            saved.check_runtime_cwd(&cwd)?;
        } else if !cli.no_session {
            if let Some(path) = cli.session.as_deref()
                && cli_session_path_exists(Path::new(path))?
            {
                bail!(
                    "PI_SESSION_WORKDIR_SOURCE_CHANGED: session file appeared during startup; retry discovery before resuming"
                );
            }
            session.header.cwd = cli_path_string(&cwd)?;
        }
        // All roots must be available to tools and to initial @file scope
        // checks, including roots restored from the saved session header.
        for dir in &cli.add_dir {
            let path = invocation_path(dir, &cwd);
            let canonical = pi::workspace::validate_new_root(&path)
                .map_err(|error| anyhow::anyhow!("--add-dir: {error}"))?;
            workspace.add_root(&canonical);
        }
        for root in session.additional_roots() {
            if !root.is_absolute() {
                eprintln!("Warning: skipping non-absolute saved workspace root: {root:?}");
                continue;
            }
            if let Err(error) = pi::workspace::validate_new_root(&root) {
                eprintln!("Warning: skipping restored workspace root: {error}");
            } else {
                workspace.add_root(&root);
            }
        }
        let snapshot = workspace.snapshot_or(&cwd);
        let additional = snapshot.additional();
        if !additional.is_empty() || !cli.add_dir.is_empty() {
            session.set_additional_roots(additional);
        }
        Some(session)
    } else {
        None
    };

    // Verify any selected session's workspace above before MCP can act on it.
    // Only original operator argv enters this route, before prompt/resource
    // expansion, extension prewarm, or provider credential/model selection.
    if let Some(command) = print_mcp_command(&cli, piped_stdin.as_deref())? {
        return Box::pin(run_print_mcp_command(
            command,
            &cli,
            &cwd,
            &Config::global_dir(),
            workspace_trusted && config.mcp_project_config_enabled(),
        ))
        .await;
    }

    let startup_mode = cli.mode.clone().unwrap_or_else(|| {
        if !cli.print && cli.export.is_none() {
            "interactive".to_string()
        } else {
            "text".to_string()
        }
    });
    let startup_is_interactive = startup_mode.eq("interactive")
        && cli.command.is_none()
        && cli.export.is_none()
        && cli.list_models.is_none();
    if startup_is_interactive {
        spawn_session_index_maintenance();
    }
    let package_manager = PackageManager::new(cwd.clone()).with_project_trust(workspace_trusted);
    let resource_cli = ResourceCliOptions {
        no_skills: cli.no_skills,
        no_prompt_templates: cli.no_prompt_templates,
        no_extensions: cli.no_extensions,
        no_themes: cli.no_themes,
        skill_paths: cli.skill.clone(),
        prompt_paths: cli.prompt_template.clone(),
        extension_paths: cli.extension.clone(),
        theme_paths: cli.theme_path.clone(),
    };
    // Run resource loading and auth loading in parallel — they are independent.
    let auth_path = Config::auth_path();
    let (resources_result, auth_result) = futures::future::join(
        ResourceLoader::load(&package_manager, &cwd, &config, &resource_cli),
        AuthStorage::load_async(auth_path),
    )
    .await;

    let mut resources = match resources_result {
        Ok(resources) => resources,
        Err(err) => {
            eprintln!("Warning: Failed to load skills/prompts/themes/extensions: {err}");
            let has_explicit_non_extension_paths = !resource_cli.skill_paths.is_empty()
                || !resource_cli.prompt_paths.is_empty()
                || !resource_cli.theme_paths.is_empty();
            if !resource_cli.extension_paths.is_empty() && !has_explicit_non_extension_paths {
                return Err(anyhow::Error::new(err));
            }
            return Err(anyhow::Error::new(ConfiguredResourceLoadFailed(
                err.to_string(),
            )));
        }
    };
    let _ = write_resource_diagnostics_since(
        &mut io::stderr().lock(),
        &resources,
        ResourceDiagnosticCursor::default(),
    );

    // Fail early when extension flags were extracted from the CLI but no extensions
    // are available.  Without this check the binary proceeds to model selection which
    // may fail for an unrelated reason (e.g. "No models available") and mask the real
    // usage error.
    if !extension_flags.is_empty() && resources.extensions().is_empty() {
        let rendered = extension_flags
            .iter()
            .map(cli::ExtensionCliFlag::display_name)
            .collect::<Vec<_>>()
            .join(", ");
        tracing::debug!(
            event = "pi.extensions.flags.ignored_no_extensions",
            flags = %rendered,
            "Extension flags provided but no extensions are loaded; ignoring."
        );
    }

    let mut has_js_extensions = false;
    let mut has_native_extensions = false;
    for entry in resources.extensions() {
        match resolve_extension_load_spec(entry) {
            Ok(ExtensionLoadSpec::NativeRust(_)) => has_native_extensions = true,
            Ok(ExtensionLoadSpec::Js(_)) => has_js_extensions = true,
            #[cfg(feature = "wasm-host")]
            Ok(ExtensionLoadSpec::Wasm(_)) => {}
            Err(err) => {
                return Err(anyhow::Error::new(err));
            }
        }
    }

    if has_js_extensions && has_native_extensions {
        return Err(pi::error::Error::validation(
            "Mixed extension runtimes are not supported in one session yet. Use either JS/TS extensions (QuickJS) or native-rust descriptors (*.native.json), but not both at once."
                .to_string(),
        )
        .into());
    }

    let prewarm_policy = config
        .resolve_extension_policy_with_metadata(cli.extension_policy.as_deref())
        .policy;
    let prewarm_repair = config.resolve_repair_policy_with_metadata(cli.repair_policy.as_deref());
    let prewarm_repair_mode = if prewarm_repair.source.eq("default") {
        pi::extensions::RepairPolicyMode::AutoStrict
    } else {
        prewarm_repair.effective_mode
    };
    let prewarm_memory_limit_bytes =
        (prewarm_policy.max_memory_mb as usize).saturating_mul(1024 * 1024);

    let is_interactive = !cli.acp && !cli.print && cli.mode.is_none() && cli.export.is_none();
    // out:// replies default on only in the interactive host. Resolve the
    // default before constructing any registry, and carry it through the
    // SDK's independent configuration load below. The write tool separately
    // refuses child-agent use, including explicitly enabled configurations.
    config
        .out
        .get_or_insert_with(Default::default)
        .enabled
        .get_or_insert(is_interactive);
    let supports_prewalk = is_interactive
        || cli.acp
        || (cli.export.is_none()
            && (cli.print || matches!(cli.mode.as_deref(), Some("text" | "json" | "rpc"))));
    if !supports_prewalk && (cli.prewalk || cli.prewalk_into.is_some()) {
        bail!("Prewalk CLI flags require an agent execution mode, not session export");
    }
    // The default FTUI stack runs on an SDK session that boots its own
    // extension runtime (`pi::sdk::create_agent_session`), so the classic
    // startup below must not boot one as well: until 2026-09-02 every FTUI
    // launch started the JS/native runtime twice and dispatched the
    // startup/session_start hooks twice (bd-2crrf). Everything FTUI takes from
    // this function (provider/model flags, resources, workspace trust, approval
    // state, enabled tools) is threaded through `SessionOptions`, and the SDK
    // session cannot reach extension-provided providers or models anyway.
    // `cli.ftui` is redundant with `!cli.classic` while the two are declared
    // `conflicts_with` each other, and it is named here on purpose: it was the
    // one Cli field nothing in the crate read, so `--ftui` was a documented
    // flag that did nothing and three e2e suites passed it believing it chose
    // the stack. Reading it keeps that honest if the conflict is ever relaxed.
    #[cfg(feature = "ftui")]
    let ftui_requested = is_interactive && (cli.ftui || !cli.classic);
    #[cfg(not(feature = "ftui"))]
    let ftui_requested = false;

    // Session undo recorder (bd-cv653.3.13): write/edit/hashline_edit snapshot
    // file content through it so /undo and /redo can roll back. Created before
    // the extension pre-warm so the runtime's hostcall registry shares it.
    let session_mutation_recorder = Arc::new(pi::undo::FileMutationRecorder::default());

    // One tool registry for the whole session (bd-4t6oz): the extension
    // runtime pre-warmed below and the Agent constructed later resolve tools
    // through the same handle, so `pi.tool` hostcalls apply the session's
    // undo/workspace policy and see tools mounted after boot (extension
    // wrappers, MCP tools, plan tools).
    let shared_enabled_tools = cli.enabled_tools(&config);
    // A name the registry does not know is dropped without a word, so
    // `--tools read,bsah,edit` hands the model two tools and reports three.
    let tool_selection_source = if cli.tools.is_some() {
        "--tools"
    } else {
        "defaultTools"
    };
    let unknown_tools = pi::tools::unknown_tool_names(&shared_enabled_tools);
    if !unknown_tools.is_empty() {
        for name in &unknown_tools {
            eprintln!(
                "Warning: {tool_selection_source}: \"{name}\" is not a tool pi provides; it is ignored"
            );
        }
        // The constants group registry-built names ahead of host-coupled ones,
        // which is the right order to read the code in and the wrong one to
        // scan for a name.
        let mut provided = ToolRegistry::KNOWN_TOOL_NAMES.to_vec();
        provided.extend(
            ToolRegistry::TOOLS_NOT_SELECTED_BY_FLAG
                .iter()
                .map(|(name, _)| *name),
        );
        provided.sort_unstable();
        eprintln!(
            "Warning: {tool_selection_source}: pi provides {}",
            provided.join(", ")
        );
    }
    // A real tool the flag has no say over. Saying nothing invites the user to
    // conclude the tool is missing; saying "not a tool pi provides" — which is
    // what this printed before — tells them something false about a tool they
    // can actually have.
    for (name, how) in pi::tools::unselectable_tool_names(&shared_enabled_tools) {
        eprintln!("Warning: {tool_selection_source}: \"{name}\": {how}");
    }
    let shared_tools = pi::tools::SharedToolRegistry::new(if cli.builtin_tools_disabled(&config) {
        ToolRegistry::without_builtins(Some(&config))
    } else {
        let mut registry = ToolRegistry::with_builtin_tool_policy(
            &shared_enabled_tools,
            &cwd,
            Some(&config),
            Some(Arc::clone(&session_mutation_recorder)),
            Some(&workspace),
            workspace_trusted,
            Some(&workspace_trust_guard),
            cli.implicit_tools_allowed(&config),
        );
        registry.promote_tools(&cli.explicit_tools());
        registry
    });
    if cli.worker_yield {
        pi::subagents::install_worker_yield_tool(&shared_tools)?;
    }
    let startup_cost_budget = startup_session
        .as_ref()
        .map(|session| {
            pi::cost::resolve_budget(
                session,
                config.session.as_ref(),
                cli.warn_cost,
                cli.max_cost,
                None,
            )
        })
        .transpose()?
        .flatten();
    shared_tools
        .snapshot()
        .cost_scope()
        .set(startup_cost_budget.clone());

    // Pre-warm extension runtime in a background task so startup work can overlap
    // with auth refresh, model selection, and session creation.
    let extension_prewarm_handle =
        if ftui_requested || resources.extensions().is_empty() || has_js_extensions {
            if ftui_requested || resources.extensions().is_empty() {
                None
            } else {
                let pre_mgr = pi::extensions::ExtensionManager::new();
                pre_mgr.set_cwd(cwd.display().to_string());

                // The runtime resolves tools through the session's shared
                // registry (undo recorder, workspace roots, later mounts).
                let pre_tools = shared_tools.clone();

                let resolved_risk = config.resolve_extension_risk_with_metadata();
                pre_mgr.set_runtime_risk_config(resolved_risk.settings);

                let pre_mgr_for_runtime = pre_mgr.clone();
                let pre_tools_for_runtime = pre_tools.clone();
                let prewarm_policy_for_runtime = prewarm_policy.clone();
                let prewarm_cwd = cwd.display().to_string();
                Some((
                    pre_mgr,
                    pre_tools,
                    runtime_handle.spawn(async move {
                        let mut js_config = PiJsRuntimeConfig {
                            cwd: prewarm_cwd,
                            repair_mode: AgentSession::runtime_repair_mode_from_policy_mode(
                                prewarm_repair_mode,
                            ),
                            ..PiJsRuntimeConfig::default()
                        };
                        js_config.limits.memory_limit_bytes =
                            Some(prewarm_memory_limit_bytes).filter(|bytes| *bytes > 0);
                        let runtime = JsExtensionRuntimeHandle::start_with_policy(
                            js_config,
                            pre_tools_for_runtime,
                            pre_mgr_for_runtime,
                            prewarm_policy_for_runtime,
                        )
                        .await
                        .map(ExtensionRuntimeHandle::Js)
                        .map_err(anyhow::Error::new)?;
                        tracing::info!(
                            event = "pi.extension_runtime.engine_decision",
                            stage = "main_prewarm",
                            requested = "quickjs",
                            selected = "quickjs",
                            fallback = false,
                            "Extension runtime engine selected for prewarm (legacy JS/TS)"
                        );
                        Ok::<ExtensionRuntimeHandle, anyhow::Error>(runtime)
                    }),
                ))
            }
        } else {
            let pre_mgr = pi::extensions::ExtensionManager::new();
            pre_mgr.set_cwd(cwd.display().to_string());
            // Same shared registry as the JS pre-warm (bd-4t6oz).
            let pre_tools = shared_tools.clone();

            let resolved_risk = config.resolve_extension_risk_with_metadata();
            pre_mgr.set_runtime_risk_config(resolved_risk.settings);

            Some((
                pre_mgr,
                pre_tools,
                runtime_handle.spawn(async move {
                    let runtime = NativeRustExtensionRuntimeHandle::start()
                        .await
                        .map(ExtensionRuntimeHandle::NativeRust)
                        .map_err(anyhow::Error::new)?;
                    tracing::info!(
                        event = "pi.extension_runtime.engine_decision",
                        stage = "main_prewarm",
                        requested = "native-rust",
                        selected = "native-rust",
                        fallback = false,
                        "Extension runtime engine selected for prewarm (native-rust)"
                    );
                    Ok::<ExtensionRuntimeHandle, anyhow::Error>(runtime)
                }),
            ))
        };

    // gh #217: an explicit `--api-key` makes the stored credentials optional,
    // so an unreadable auth store degrades to "no stored credentials" instead
    // of aborting a run that never needed them.
    let mut auth = match auth_result {
        Ok(auth) => auth,
        Err(err) if has_cli_api_key_override(cli.api_key.as_deref()) => {
            eprintln!(
                "Warning: stored credentials are unavailable ({err}); continuing with the explicit --api-key only"
            );
            AuthStorage::empty_at(Config::auth_path())
        }
        Err(err) => return Err(err.into()),
    };
    auth.set_command_working_directory(&cwd)?;

    // gh #218: refresh stored OAuth credentials without letting an unrelated
    // provider's stale login abort the run. An explicit `--api-key` for an
    // explicit provider/model needs nothing from the store, so the pass is
    // skipped entirely; otherwise every expiring credential is refreshed
    // independently and only a failure for the *selected* provider becomes
    // an error (checked once the model is known, below).
    let startup_oauth_refresh = if startup_oauth_refresh_required(&cli) {
        let report = auth.refresh_expired_oauth_tokens_report().await;
        if !report.failed.is_empty() {
            eprintln!(
                "Warning: OAuth token refresh failed for: {} (stale credentials for providers this run does not use are ignored; run `pi auth login <provider>` to renew them)",
                report.failed_provider_ids().join(", ")
            );
        }
        report
    } else {
        pi::auth::OAuthRefreshReport::default()
    };

    // Prune stale credentials that are well past expiry and lack refresh metadata.
    // 7-day cutoff (in milliseconds).
    let pruned = auth.prune_stale_credentials(7 * 24 * 60 * 60 * 1000);
    if !pruned.is_empty() {
        tracing::info!(
            pruned_providers = ?pruned,
            "Pruned stale credentials during startup"
        );
        // A read-only store (gh #217) cannot persist the prune; the in-memory
        // view is already clean, so this is not worth failing startup over.
        if let Err(err) = auth.save() {
            tracing::warn!(error = %err, "could not persist pruned credentials");
        }
    }

    let global_dir = Config::global_dir();
    let package_dir = invocation_path(&Config::package_dir(), &cwd);
    let models_path = default_models_path(&global_dir);
    let mut model_registry = ModelRegistry::load(&auth, Some(models_path.clone()));
    if let Some(error) = model_registry.error() {
        eprintln!("Warning: models.json error: {error}");
    }
    if let Some(pattern) = &cli.list_models {
        list_models(&model_registry, pattern.as_deref());
        return Ok(());
    }

    // ACP (Agent Client Protocol) mode — lightweight JSON-RPC 2.0 over stdio
    // for Zed editor integration. Sessions are created on-demand via the protocol
    // so we skip the normal session/model selection pipeline.
    if cli.acp {
        let available_models = rpc_available_models(&model_registry, cli.api_key.as_deref());
        let acp_options = pi::acp::AcpOptions {
            config: config.clone(),
            settings_source: Some(pi::acp::AcpSettingsSource {
                global_dir: global_dir.clone(),
                config_override: config_path.clone(),
                workspace_trust_env: std::env::var(pi::workspace_trust::TRUST_ENV_VAR).ok(),
                launch_cwd: cwd.clone(),
            }),
            workspace_trust_guard: Some(workspace_trust_guard.clone()),
            launch: pi::acp::AcpLaunchOptions {
                extension_flags: extension_flags.clone(),
                ..pi::acp::AcpLaunchOptions::from_cli(&cli)
            },
            available_models,
            model_registry: model_registry.clone(),
            auth: auth.clone(),
            oauth_refresh_failures: startup_oauth_refresh
                .failed_provider_ids()
                .into_iter()
                .map(str::to_string)
                .collect(),
            runtime_handle: runtime_handle.clone(),
            session_dir: pi::acp::resolve_acp_session_dir(&cli),
            // The ACP prompt builder advertises skills only when this launch
            // enables the read tool, as on the terminal stacks.
            skills_prompt: Some(resources.format_skills_for_prompt()),
        };
        return Box::pin(run_acp_mode(acp_options)).await;
    }

    if let Some(export_path) = cli.export.clone() {
        let output = cli.message_args().first().map(ToString::to_string);
        let output_path = export_session(&export_path, output.as_deref()).await?;
        println!("Exported to: {}", output_path.display());
        return Ok(());
    }

    pi::app::validate_rpc_args(&cli)?;

    let mut messages: Vec<String> = cli.message_args().iter().map(ToString::to_string).collect();
    let first_message_is_piped = piped_stdin.is_some();
    if let Some(input) = piped_stdin {
        messages.insert(0, input);
    }
    let file_args: Vec<String> = cli.file_args().iter().map(ToString::to_string).collect();
    let initial = pi::app::prepare_initial_message(
        &cwd,
        &file_args,
        &mut messages,
        pi::tools::FileArgumentOptions::from_config(&config),
        &workspace,
    )?;
    messages.retain(|message| !message.trim().is_empty());

    let mode = cli.mode.clone().unwrap_or_else(|| {
        if is_interactive {
            "interactive".to_string()
        } else {
            "text".to_string()
        }
    });
    let is_print_mode = mode.eq("text") || mode.eq("json");
    // Persistence was decided before resolving --continue/--resume into an
    // exact path, including the no-candidate case that creates a new session.
    debug_assert!(!is_print_mode || requested_session || cli.no_session);
    if is_print_mode && initial.is_none() && messages.is_empty() {
        return Err(print_input_required());
    }

    // Path-scoped model sets + disabled providers (bd-cv653.3.2): the most
    // specific matching override pins this repo's model set; disabled
    // providers are filtered out of the scoped pool entirely.
    let scope_override = config
        .model_scope_overrides
        .as_deref()
        .and_then(|overrides| pi::failover::best_scope_override(overrides, &cwd));
    let scoped_patterns = if let Some(models_arg) = &cli.models {
        pi::app::parse_models_arg(models_arg)
    } else if let Some(scope_models) = scope_override.and_then(|ov| ov.enabled_models.clone()) {
        scope_models
    } else {
        config.enabled_models.clone().unwrap_or_default()
    };
    let disabled_providers = config.disabled_providers.clone().unwrap_or_default();
    // This pre-registration view feeds the initial picker.
    // resolve_selection_with_auth validates the final scope on every pass.
    let scoped_models = if scoped_patterns.is_empty() {
        Vec::new()
    } else {
        pi::app::resolve_model_scope(
            &scoped_patterns,
            &model_registry,
            has_cli_api_key_override(cli.api_key.as_deref()),
        )
        .into_iter()
        .filter(|scoped| {
            !pi::failover::provider_is_disabled(
                &disabled_providers,
                scope_override,
                &scoped.model.model.provider,
            )
        })
        .collect()
    };
    let has_extensions = !resources.extensions().is_empty();

    validate_startup_api_key_scope(&cli, &scoped_patterns)?;

    let allow_setup_prompt =
        is_interactive && io::stdin().is_terminal() && io::stdout().is_terminal();
    let session =
        startup_session.ok_or_else(|| anyhow::anyhow!("Runtime session was not initialized"))?;

    let (mut selection, mut resolved_key) = match resolve_selection_with_auth(
        &mut cli,
        &config,
        &session,
        &cwd,
        &mut model_registry,
        &scoped_patterns,
        &mut auth,
        &models_path,
        allow_setup_prompt,
        &[],
        &[],
    )
    .await
    {
        Ok(Some(result)) => result,
        Ok(None) => return Ok(()),
        Err(err) => {
            if should_retry_selection_after_extensions(&cli, &err, has_extensions) {
                (
                    build_extension_bootstrap_selection(&config, &model_registry, &models_path)?,
                    None,
                )
            } else {
                return Err(err);
            }
        }
    };
    // Extensions can replace this preliminary selection, including the native
    // bootstrap used while an allowed scoped extension model is unregistered.
    // The SDK validates its final destination; classic/RPC does so below.
    validate_startup_oauth_refresh(
        &cli,
        &startup_oauth_refresh,
        &selection.model_entry.model.provider,
        &[],
        has_extensions,
    )?;

    let prewalk_enabled = !cli.no_prewalk
        && (cli.prewalk
            || cli.prewalk_into.is_some()
            || (is_interactive
                && saved_workdir.is_none()
                && config
                    .prewalk
                    .as_ref()
                    .and_then(|settings| settings.enabled)
                    == Some(true)));
    let prewalk_target = if prewalk_enabled {
        Some(pi::app::resolve_prewalk_target(
            cli.prewalk_into
                .as_deref()
                .unwrap_or_else(|| config.prewalk_into()),
            &cli,
            &config,
            &model_registry,
            &cwd,
        )?)
    } else {
        None
    };

    let enabled_tool_names = cli
        .enabled_tools(&config)
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    let enabled_tools = enabled_tool_names
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    // CLI flag wins; fall back to PI_MAX_TOOL_ITERATIONS env, then default.
    // `clamp_max_tool_iterations` keeps invalid values out of the loop and
    // emits a warning instead of failing the run.
    let max_tool_iterations = if cli.max_tool_iterations.is_some() {
        pi::agent::clamp_max_tool_iterations(cli.max_tool_iterations)
    } else {
        pi::agent::resolved_max_tool_iterations_default()
    };
    // Approval mode (bd-cv653.3.19): CLI flags override config.
    let approval_mode = if cli.yolo {
        pi::approval::ApprovalMode::Yolo
    } else if let Some(ref m) = cli.approval_mode {
        pi::approval::ApprovalMode::from_setting(Some(m))
    } else {
        config.approval_mode()
    };
    let dual_confirm_classes = config.approval_dual_confirm_classes();
    let approval_state = pi::approval::ApprovalState::new(
        approval_mode,
        cli.plan_yolo || config.plan_auto_approve(),
        dual_confirm_classes,
    );

    // The default FrankenTUI stack runs one SDK session that builds its own
    // provider, tools, system prompt and extension runtime (bd-2crrf). Launch
    // it here, before the classic stack constructs any of those, so a single
    // launch never initializes a second agent session and then discards it.
    // Everything above stays shared: the bootstrap Session restores the
    // persisted workspace roots handed over below, and model selection is
    // the setup/auth gate.
    #[cfg(feature = "ftui")]
    if ftui_requested {
        // The SDK opens its own session; release this bootstrap one first so
        // nothing holds its resources while the frontend runs. It was never
        // written.
        drop(session);
        let ftui_enabled_tools = ftui_tool_selection(&cli, &enabled_tools);
        let mut options = pi::sdk::SessionOptions {
            provider: cli.provider.clone(),
            model: cli.model.clone(),
            model_scope: cli.models.as_deref().map(pi::app::parse_models_arg),
            api_key: cli.api_key.clone(),
            prewalk: prewalk_target.clone(),
            working_directory: Some(cwd.clone()),
            workspace_trusted,
            workspace_trust_guard: Some(workspace_trust_guard.clone()),
            // Session persistence honors the same flags as the default
            // stack: saved by default, --no-session for ephemeral,
            // --session/--session-dir for explicit paths. The SDK path
            // creates its own session file; the bootstrap session was
            // dropped above without writing anything.
            no_session: cli.no_session,
            // Startup already resolved --session, --continue and --resume.
            session_path: cli.session.as_ref().map(PathBuf::from),
            session_dir: cli.session_dir.as_ref().map(PathBuf::from),
            workspace: Some(workspace.clone()),
            // Extensions load with UI prompts bridged (bd-1eoh4): the
            // ResourceLoader's set, which already folds in explicit -e
            // paths and honors trust/policy filtering. `--no-extensions`
            // only turns off discovery there, so `-e` still loads (as on
            // the classic stack); emptying the list here dropped `-e` too.
            extension_paths: resources.extensions().to_vec(),
            extension_policy: cli.extension_policy.clone(),
            repair_policy: cli.repair_policy.clone(),
            extension_flags: extension_flags.clone(),
            // Prompt/tool/thinking flags flow through so deterministic
            // harnesses (VCR body matching) and users get the same
            // behavior as the default stack.
            system_prompt: cli.system_prompt.clone(),
            append_system_prompt: cli.append_system_prompt.clone(),
            enabled_tools: ftui_enabled_tools,
            tool_factory: cli
                .no_implicit_tools
                .then(|| Arc::new(pi::sdk::ExplicitBuiltinTools) as Arc<dyn pi::sdk::ToolFactory>),
            out_default_enabled: true,
            thinking: cli.thinking.as_deref().and_then(|t| t.parse().ok()),
            include_cwd_in_prompt: !cli.hide_cwd_in_prompt,
            // The model learns which skills exist from this block, as on
            // the classic stack (listed only when it can `read` them). The
            // SDK loads no resources itself, so without it the default
            // stack never told the model about any skill.
            no_context_files: cli.no_context_files,
            skills_prompt: enabled_tools
                .contains(&"read")
                .then(|| resources.format_skills_for_prompt()),
            max_tool_iterations,
            max_time: cli.max_time.map(std::time::Duration::from_secs),
            warn_cost: cli.warn_cost,
            max_cost: cli.max_cost,
            cost_budget: startup_cost_budget.clone(),
            package_dir: Some(package_dir.clone()),
            mcp: (!cli.no_mcp).then(|| pi::sdk::McpSessionOptions {
                config_paths: cli.mcp_config.clone(),
                global_dir: Some(pi::config::Config::global_dir()),
            }),
            // Approval gating (issue #196): the ftui stack previously
            // dropped the approval mode entirely; thread the same state
            // the classic stack uses so `ask`/`write` modes gate here
            // too, prompting through the ask-card bridge.
            approval_state: Some(approval_state.clone()),
            // The advisor was built only on the classic stack; the role
            // the user configured never reviewed a turn on this one.
            advisor: advisor_options(
                &cli,
                &config,
                &model_registry,
                &auth,
                &selection.model_entry,
            ),
            // Provider retry (bd-u2qv4). Until now a 429 or a 529 was a
            // hard error on this stack while the same request in print
            // mode or over RPC retried and completed, and this is the
            // stack most people run. `from_config` returns None when the
            // user has set `retry.enabled = false`, so turning it off
            // still means nobody re-enters the provider on their behalf.
            // The retry events it emits already render here as system
            // notes.
            retry: pi::failover::RetryPolicy::from_config(&config),
            // Cross-model failover (bd-u2qv4). A configured
            // `retry.fallbackChains` used to be inert on this stack: the
            // chain the user set up never ran on the surface they set it
            // up for, while the identical request in print mode or over
            // RPC walked it. `from_config` yields None when no chain is
            // configured, which is the same condition under which the
            // other surfaces decline.
            failover: pi::sdk::FailoverOptions::from_config(
                &config,
                model_registry.get_available(),
                auth.clone(),
                cli.api_key.clone(),
            ),
            ..Default::default()
        };
        options.set_startup_bootstrap(pi::sdk::SdkStartupBootstrap {
            config: config.clone(),
            auth: auth.clone(),
            oauth_refresh: startup_oauth_refresh.clone(),
            model_registry: model_registry.clone(),
        });
        let theme = pi::theme::Theme::resolve(&config, &cwd);
        // Same `disabledProviders` filter the classic stack applies when it
        // builds its model list: without it the setting was silently
        // ignored on this frontend and every catalog provider still
        // appeared in the picker.
        let ftui_models =
            pi::app::model_choices_for_workspace(model_registry.get_available(), &config, &cwd)
                .into_iter()
                .map(|entry| {
                    (
                        format!("{}/{}", entry.model.provider, entry.model.id),
                        entry.model.name,
                    )
                })
                .collect::<Vec<_>>();
        // The picker shows each model's display name beside its identity
        // (GH #214); switching still uses the identity.
        let ftui_model_names = ftui_models
            .iter()
            .cloned()
            .collect::<std::collections::HashMap<_, _>>();
        let ftui_models = ftui_models
            .into_iter()
            .map(|(id, _)| id)
            .collect::<Vec<_>>();
        // /resume picker entries: this cwd's saved sessions, newest first
        // (same index the session picker uses). Failures degrade to an
        // empty list — /resume then reports "no saved sessions".
        // Sessions pinned with /pin come first, marked (OMP). /resume
        // re-reads the index itself; this is the initial list.
        let ftui_sessions = pi::interactive_ftui::session_pins::resume_entries(
            &cwd,
            options.session_dir.as_deref(),
            &Config::global_dir(),
        );
        return pi::interactive_ftui::run(
            options,
            &theme,
            cli.inline,
            ftui_models,
            ftui_sessions,
            pi::interactive_ftui::FtuiSettings {
                web_remote: cli.web_companion.take(),
                web_remote_mode: cli.web_remote_mode,
                markdown_spacing: config.markdown_spacing(),
                // Resolved exactly as the classic stack resolves it; the
                // `--no-mouse-capture` flag has already been folded into
                // `config.disable_mouse_capture` above.
                disable_mouse_capture: config.disable_mouse_capture.unwrap_or_else(|| {
                    std::env::var("PI_NO_MOUSE_CAPTURE").is_ok_and(|val| val == "1")
                }),
                // `/share` on this stack (bd-ydz1t.1) runs the same gh flow
                // the classic stack does, so it reads the same setting.
                gh_path: config.gh_path.clone(),
                hide_thinking_block: config.hide_thinking_block.unwrap_or(false),
                model_names: ftui_model_names,
                start_in_plan_mode: cli.plan_mode,
                plan_model_spec: cli.plan.clone().or_else(|| {
                    config
                        .model_roles
                        .as_ref()
                        .and_then(|roles| roles.plan.clone())
                }),
                plan_disabled_providers: disabled_providers.clone(),
                plan_scope_overrides: config.model_scope_overrides.clone().unwrap_or_default(),
                prewalk_role_overrides: [
                    (pi::models::ModelRole::Smol, cli.smol.clone()),
                    (pi::models::ModelRole::Slow, cli.slow.clone()),
                    (pi::models::ModelRole::Plan, cli.plan.clone()),
                    (pi::models::ModelRole::Advisor, cli.advisor.clone()),
                ]
                .into_iter()
                .filter_map(|(role, spec)| spec.map(|spec| (role, spec)))
                .collect(),
                initial_content: initial,
                initial_messages: messages,
                double_escape_action: pi::interactive_ftui::DoubleEscapeAction::from_setting(
                    config.double_escape_action.as_deref(),
                ),
                // `/tan` (bd-ydz1t.2) resolves its child model exactly as
                // the classic stack does: the `task` role, falling back to
                // `smol`.
                subagent_role_selection: pi::app::subagent_role_selection(&config),
                title_client: pi::app::titling_model_entry(&cli, &config, &model_registry)
                    .and_then(|entry| {
                        pi::session_title::TitleClient::for_model_entry(
                            &entry,
                            &selection.model_entry,
                            cli.api_key.as_deref(),
                            &auth,
                            config.secrets.as_ref(),
                        )
                    }),
                // /btw answers with the smol role model, resolved exactly as
                // the classic stack resolves it; `None` without credentials.
                btw_client: pi::app::resolve_role_model(
                    pi::models::ModelRole::Smol,
                    &cli,
                    &config,
                    &model_registry,
                )
                .and_then(|resolution| {
                    pi::btw::BtwClient::for_model_entry(
                        &resolution.model_entry,
                        &selection.model_entry,
                        cli.api_key.as_deref(),
                        &auth,
                        config.secrets.as_ref(),
                    )
                }),
                // ctrl+p cycles the same resolved scope the classic stack
                // cycles; empty falls back to every available model.
                cycle_models: scoped_models
                    .iter()
                    .map(|scoped| {
                        format!("{}/{}", scoped.model.model.provider, scoped.model.model.id)
                    })
                    .collect(),
            },
            pi::interactive_ftui::AutocompleteLaunch {
                catalog: pi::autocomplete::AutocompleteCatalog::from_resources(&resources),
                resources: Some(resources.clone()),
                resource_source: Some(pi::interactive_ftui::ResourceSource {
                    package_manager: package_manager.clone(),
                    config: config.clone(),
                    cli: resource_cli.clone(),
                    workspace_trust_guard: Some(workspace_trust_guard.clone()),
                }),
                cwd: cwd.clone(),
                max_visible: config
                    .autocomplete_max_visible
                    .and_then(|n| usize::try_from(n.clamp(3, 20)).ok())
                    .unwrap_or(5),
            },
        )
        .map_err(Into::into);
    }

    let skills_prompt = if enabled_tools.contains(&"read") {
        resources.format_skills_for_prompt()
    } else {
        String::new()
    };
    let test_mode = std::env::var_os("PI_TEST_MODE").is_some();
    // Foreign-format workspace rules (bd-cv653.6.2): discovered once here,
    // shared by the system prompt (always-apply block) and the agent
    // (scoped-rule activation). `--no-context-files` (gh #216) disables the
    // import too: they are ambient project instructions like AGENTS.md.
    let foreign_rules = if config.foreign_rules_enabled() && !test_mode && !cli.no_context_files {
        pi::context_files::discover_foreign_rules(&cwd)
    } else {
        pi::context_files::ForeignRules::default()
    };
    let system_prompt = pi::app::build_system_prompt(
        &cli,
        &cwd,
        &enabled_tools,
        if skills_prompt.is_empty() {
            None
        } else {
            Some(skills_prompt.as_str())
        },
        &global_dir,
        &package_dir,
        test_mode,
        !cli.hide_cwd_in_prompt,
        Some(&foreign_rules),
        &config,
    )?;
    let provider = providers::create_provider_with_auth(&selection.model_entry, None, Some(&auth))
        .map_err(anyhow::Error::new)?;
    let stream_options =
        pi::app::build_stream_options(&config, resolved_key.clone(), &selection, &session);

    let agent_config = AgentConfig {
        system_prompt: Some(system_prompt),
        max_tool_iterations,
        stream_options,
        block_images: config.image_block_images(),
        model_accepts_images: selection
            .model_entry
            .model
            .input
            .contains(&pi::provider::InputType::Image),
        fail_closed_hooks: config.fail_closed_hooks(),
        tool_approval: None,
        keyword_settings: config.keywords.clone(),
        max_time: cli.max_time.map(std::time::Duration::from_secs),
        cost_budget: startup_cost_budget,
        turn_recovery: config.turn_recovery_mode(),
        approval_state: Some(approval_state.clone()),
        bash_settings: config.bash.clone(),
        secrets: config.secrets.clone(),
    };

    // The same registry the pre-warmed extension runtime resolves
    // `pi.tool` hostcalls through (bd-4t6oz).
    let mut agent = Agent::with_shared_tools(provider, shared_tools.clone(), agent_config);
    agent.restore_session_plan_restrictions(&session)?;
    let session_arc = Arc::new(Mutex::new(session));
    let compaction_settings =
        config.resolved_compaction_settings(selection.model_entry.model.context_window);
    let mut agent_session =
        AgentSession::new(agent, session_arc, !cli.no_session, compaction_settings)
            .with_runtime_handle(runtime_handle.clone());
    agent_session.set_child_fallback_policy(cli.subagent_fallback_policy.clone());
    agent_session.set_api_key_override(cli.api_key.clone());
    agent_session.set_memory_settings(config.memory.as_ref());
    agent_session.initialize_cost_journal().await?;
    if foreign_rules.scoped_rules().next().is_some() {
        agent_session
            .agent
            .set_foreign_scoped_rules(foreign_rules.rules.clone(), cwd.clone());
    }
    if !test_mode && !cli.no_context_files {
        agent_session
            .agent
            .set_stream_rule_source(pi::stream_rules::StreamRuleSource::new(
                cwd.clone(),
                global_dir.clone(),
                workspace_trusted,
            ))?;
    }
    // The todo tool needs the live session for todo_list.v1 persistence, so
    // it joins after construction (opt-in via --tools ...todo, like subagent).
    if enabled_tools.contains(&"todo") {
        let todo_session = Arc::clone(&agent_session.session);
        agent_session.agent.extend_tools(vec![
            Box::new(pi::todo::TodoTool::new(todo_session)) as Box<dyn pi::tools::Tool>
        ]);
    }
    // submit_plan shares the agent's plan-mode state (bd-cv653.3.5); it is
    // registered only when selected, and self-errors outside plan mode.
    {
        let plan_state = agent_session.agent.plan_state();
        let auto_approve = cli.plan_yolo || config.plan_auto_approve();
        let submit_plan_enabled = enabled_tools.contains(&"submit_plan");
        if submit_plan_enabled {
            agent_session
                .agent
                .extend_tools(vec![Box::new(pi::plan::SubmitPlanTool::new(
                    plan_state.clone(),
                    auto_approve,
                )) as Box<dyn pi::tools::Tool>]);
        }
        if cli.plan_mode && submit_plan_enabled {
            plan_state.enter_planning();
            let cx = pi::agent_cx::AgentCx::for_request();
            if let Ok(mut inner) = agent_session.session.lock(cx.cx()).await {
                inner.append_custom_entry(
                    "plan_mode".to_string(),
                    Some(serde_json::json!({"mode": "planning", "via": "--plan-mode"})),
                );
            }
        } else if cli.plan_mode {
            eprintln!("Warning: --plan-mode requires the submit_plan tool to be enabled");
        }
    }
    agent_session.advisor = advisor_options(
        &cli,
        &config,
        &model_registry,
        &auth,
        &selection.model_entry,
    )
    .as_ref()
    .map(|options| {
        options
            .runtime()
            .with_secrets_settings(config.secrets.as_ref())
    });
    // Host authorization must not depend on granting the model the ask tool.
    // The registry picker is always handed to interactive/RPC hosts; only this
    // conditional extend adds ask to the provider-visible schema.
    let ask_tool = Some(shared_tools.snapshot().host_ask_tool());
    if enabled_tools.contains(&"ask")
        && let Some(ask) = &ask_tool
    {
        agent_session
            .agent
            .extend_tools(vec![Box::new(ask.clone()) as Box<dyn pi::tools::Tool>]);
    }
    // Approval prompts (issue #196): route calls the approval mode gates
    // through the ask surface the interactive/RPC hosts install, instead of
    // silently denying because no `tool_approval` handler existed. Surfaces
    // that never install an ask UI (print/JSON mode) still fail closed, and
    // record that on the shared approval state so the print driver can end the
    // run with a real error instead of exit 0 (gh #224).
    if let Some(ask) = &ask_tool {
        agent_session
            .agent
            .set_tool_approval(Some(pi::ask::approval_handler_via_ask(
                ask.clone(),
                approval_state.clone(),
            )));
    }

    // MCP client (bd-cv653.6.1): discover server configs (CLI > .pi >
    // .agents > global > foreign), eagerly connect already-acknowledged
    // servers under a bounded global budget, and mount their tools as
    // first-class mcp__<server>__<tool> tools. Pending/denied servers are
    // never spawned; /mcp shows provenance + health for everything. The
    // default FTUI launched above owns its manager through its SDK session.
    let mcp_manager = if cli.no_mcp {
        None
    } else {
        Some(std::sync::Arc::new(pi::mcp::McpManager::bootstrap(
            &cwd,
            &pi::config::Config::global_dir(),
            &cli.mcp_config,
            workspace_trusted && config.mcp_project_config_enabled(),
        )?))
    };
    let mut extension_bindings = Vec::new();
    let mut extension_model_entries = Vec::new();

    if !resources.extensions().is_empty() {
        // Await the pre-warmed extension runtime (spawned earlier to overlap with
        // auth refresh, model selection, and session creation).
        let pre_warmed = if let Some((mgr, tools, join_handle)) = extension_prewarm_handle {
            match join_handle.await {
                Ok(runtime) => {
                    tracing::info!(
                        event = "pi.extension_runtime.prewarm.success",
                        runtime = runtime.runtime_name(),
                        "Pre-warmed extension runtime ready"
                    );
                    Some(PreWarmedExtensionRuntime {
                        manager: mgr,
                        runtime,
                        tools,
                    })
                }
                Err(e) => {
                    tracing::warn!(
                        event = "pi.extension_runtime.prewarm.failed",
                        error = %e,
                        "Extension runtime pre-warm failed, falling back to inline creation"
                    );
                    None
                }
            }
        } else {
            None
        };

        let resolved_ext_policy =
            config.resolve_extension_policy_with_metadata(cli.extension_policy.as_deref());
        let resolved_repair_policy =
            config.resolve_repair_policy_with_metadata(cli.repair_policy.as_deref());
        let effective_repair_policy = if resolved_repair_policy.source.eq("default") {
            // Compatibility-first default for extension-heavy workloads:
            // if the user did not choose a repair policy explicitly, prefer
            // aggressive deterministic repairs while capability policy stays enforced.
            pi::extensions::RepairPolicyMode::AutoStrict
        } else {
            resolved_repair_policy.effective_mode
        };
        tracing::info!(
            event = "pi.extension_repair_policy.resolved",
            requested = %resolved_repair_policy.requested_mode,
            source = resolved_repair_policy.source,
            effective = ?effective_repair_policy,
            "Resolved extension repair policy for runtime"
        );
        maybe_print_extension_policy_migration_notice(&resolved_ext_policy);
        agent_session.set_extension_project_trust(&cwd, workspace_trusted);
        agent_session
            .enable_extensions_with_policy(
                &enabled_tools,
                &cwd,
                Some(&config),
                resources.extensions(),
                Some(resolved_ext_policy.policy),
                Some(effective_repair_policy),
                pre_warmed,
                pi::agent::ExtensionHostConfiguration {
                    ui_handler: None,
                    persist_permission_decisions: true,
                    cli_flags: extension_flags.clone(),
                },
            )
            .await
            .map_err(anyhow::Error::new)?;

        // Merge extension-registered providers into the model registry.
        if let Some(region) = &agent_session.extensions {
            // Bridge extension-registered MCP servers into the unified MCP
            // client registry (bd-cv653.6.1): same spawn path, same trust
            // gate, provenance=extension in /mcp.
            if let Some(mcp_manager) = &mcp_manager {
                for spec in region.manager().extension_mcp_servers() {
                    let name = spec
                        .get("name")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if !name.is_empty() {
                        mcp_manager.register_extension_server(&name, &spec);
                    }
                }
            }
            extension_bindings =
                extension_provider_bindings(&region.manager().extension_providers())?;
            extension_model_entries = region.manager().extension_model_entries();
            if !extension_bindings.is_empty() || !extension_model_entries.is_empty() {
                // Build the refresh map from provider bindings so OAuth-only
                // providers remain reachable without declared model rows.
                let ext_oauth_configs: std::collections::HashMap<String, pi::models::OAuthConfig> =
                    extension_bindings
                        .iter()
                        .filter_map(|binding| {
                            binding
                                .oauth_config
                                .as_ref()
                                .map(|cfg| (binding.provider.clone(), cfg.clone()))
                        })
                        .collect();

                model_registry.merge_extension_registry(
                    &extension_bindings,
                    extension_model_entries.clone(),
                )?;

                // Refresh expired OAuth tokens for extension-registered providers.
                if !ext_oauth_configs.is_empty() {
                    let client = pi::http::client::Client::new();
                    if let Err(e) = auth
                        .refresh_expired_extension_oauth_tokens(&client, &ext_oauth_configs)
                        .await
                    {
                        tracing::warn!(
                            event = "pi.auth.extension_oauth_refresh.failed",
                            error = %e,
                            "Failed to refresh extension OAuth tokens, continuing with existing credentials"
                        );
                    }
                }
            }

            let discovered = region.manager().discover_resources(&cwd, "startup").await;
            if !discovered.is_empty() {
                let diagnostic_cursor = ResourceDiagnosticCursor::at_end(&resources);
                if let Err(err) = resources.extend_with_paths(&cwd, &discovered) {
                    eprintln!(
                        "Warning: Failed to apply extension-discovered resource paths: {err}"
                    );
                } else {
                    let _ = write_resource_diagnostics_since(
                        &mut io::stderr().lock(),
                        &resources,
                        diagnostic_cursor,
                    );
                    let skills_prompt = if enabled_tools.contains(&"read") {
                        resources.format_skills_for_prompt()
                    } else {
                        String::new()
                    };
                    let system_prompt = pi::app::build_system_prompt(
                        &cli,
                        &cwd,
                        &enabled_tools,
                        if skills_prompt.is_empty() {
                            None
                        } else {
                            Some(skills_prompt.as_str())
                        },
                        &global_dir,
                        &package_dir,
                        test_mode,
                        !cli.hide_cwd_in_prompt,
                        Some(&foreign_rules),
                        &config,
                    )?;
                    agent_session.agent.set_system_prompt(Some(system_prompt));
                }
            }
        }
    } else if !extension_flags.is_empty() {
        let rendered = extension_flags
            .iter()
            .map(pi::cli::ExtensionCliFlag::display_name)
            .collect::<Vec<_>>()
            .join(", ");
        tracing::debug!(
            event = "pi.extensions.flags.ignored_no_extensions",
            flags = %rendered,
            "Extension flags provided but no extensions are loaded; ignoring."
        );
    }

    // The classic/RPC session owns this manager; FTUI's SDK-owned manager
    // performs its own connect-and-mount pass after that session's
    // extensions load (bd-vjfol).
    if let Some(mcp_manager) = &mcp_manager {
        mcp_manager.connect_trusted().await;
        pi::mcp::reconcile_tools(mcp_manager, &agent_session.agent.shared_tools());
    }

    if has_extensions {
        let session_snapshot = {
            let cx = pi::agent_cx::AgentCx::for_request();
            let session = agent_session
                .session
                .lock(cx.cx())
                .await
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;
            session.clone()
        };

        let final_selection = resolve_selection_with_auth(
            &mut cli,
            &config,
            &session_snapshot,
            &cwd,
            &mut model_registry,
            &scoped_patterns,
            &mut auth,
            &models_path,
            allow_setup_prompt,
            &extension_bindings,
            &extension_model_entries,
        )
        .await?;
        let Some((updated_selection, updated_key)) = final_selection else {
            return Ok(());
        };

        validate_startup_oauth_refresh(
            &cli,
            &startup_oauth_refresh,
            &updated_selection.model_entry.model.provider,
            &extension_bindings,
            false,
        )?;
        selection = updated_selection;
        resolved_key = updated_key;

        let provider = providers::create_provider_with_auth(
            &selection.model_entry,
            agent_session
                .extensions
                .as_ref()
                .map(ExtensionRegion::manager),
            Some(&auth),
        )
        .map_err(anyhow::Error::new)?;
        agent_session.agent.set_provider(provider);
        agent_session
            .agent
            .set_keyword_model(&selection.model_entry);
        agent_session
            .agent
            .set_tool_call_dialect(selection.model_entry.tool_call_dialect());
        agent_session.agent.set_model_accepts_images(
            selection
                .model_entry
                .model
                .input
                .contains(&InputType::Image),
        );
        {
            let stream_options = agent_session.agent.stream_options_mut();
            stream_options.api_key.clone_from(&resolved_key);
            stream_options
                .headers
                .clone_from(&selection.model_entry.headers);
            stream_options.thinking_level = Some(selection.thinking_level);
            stream_options.max_tokens = Some(selection.model_entry.model.max_tokens);
        }
        agent_session
            .set_compaction_context_window(context_window_tokens_for_entry(&selection.model_entry));
        agent_session.refresh_extension_completion_host_state();
        if let Some(region) = &agent_session.extensions {
            region.manager().set_current_model(
                Some(selection.model_entry.model.provider.clone()),
                Some(selection.model_entry.model.id.clone()),
            );
        }
    }

    {
        let cx = pi::agent_cx::AgentCx::for_request();
        let mut session = agent_session
            .session
            .lock(cx.cx())
            .await
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        pi::app::update_session_for_selection(&mut session, &selection, &model_registry);
    }

    if let Some(message) = &selection.fallback_message {
        eprintln!("Warning: {message}");
    }

    agent_session.set_model_registry(model_registry.clone());
    agent_session.set_auth_storage(auth.clone());

    let history = {
        let cx = pi::agent_cx::AgentCx::for_request();
        let session = agent_session
            .session
            .lock(cx.cx())
            .await
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        session.to_messages_for_current_path()
    };
    if !history.is_empty() {
        agent_session.agent.replace_messages(history);
    }

    if let Some(target) = prewalk_target {
        match agent_session.arm_prewalk(target).await? {
            Some(target) => eprintln!("Prewalk armed → {}", target.label()),
            None => {
                eprintln!("Prewalk: nothing to switch; target model and thinking already match");
            }
        }
    }

    // Clone session handle for shutdown flush (ensures autosave queue is drained).
    let session_handle = Arc::clone(&agent_session.session);

    let result = if mode.eq("rpc") {
        let available_models = rpc_available_models(&model_registry, cli.api_key.as_deref());
        let rpc_scoped_models = selection
            .scoped_models
            .iter()
            .map(|sm| pi::rpc::RpcScopedModel {
                model: sm.model.clone(),
                thinking_level: sm.thinking_level,
            })
            .collect::<Vec<_>>();
        // The RPC loop owns the session for the whole process, so it also
        // owns the MCP manager: servers extensions register after startup are
        // synced into the session at the next prompt (bd-1wr1n).
        let mut agent_session = agent_session;
        if let Some(mcp_manager) = &mcp_manager {
            agent_session.set_mcp_manager(mcp_manager.clone());
        }
        // Boxed: this future is large (clippy::large_futures); boxing keeps the
        // enclosing future small.
        Box::pin(run_rpc_mode(
            agent_session,
            cwd.clone(),
            resources,
            config.clone(),
            available_models,
            rpc_scoped_models,
            cli.api_key.clone(),
            auth.clone(),
            runtime_handle.clone(),
            ask_tool,
        ))
        .await
    } else if is_interactive {
        let model_scope = selection
            .scoped_models
            .iter()
            .map(|sm| sm.model.clone())
            .collect::<Vec<_>>();
        let available_models =
            pi::app::model_choices_for_workspace(model_registry.get_available(), &config, &cwd);
        let title_client =
            pi::app::titling_model_entry(&cli, &config, &model_registry).and_then(|entry| {
                pi::session_title::TitleClient::for_model_entry(
                    &entry,
                    &selection.model_entry,
                    cli.api_key.as_deref(),
                    &auth,
                    config.secrets.as_ref(),
                )
            });
        let failover = pi::sdk::FailoverOptions::from_config(
            &config,
            available_models.clone(),
            auth.clone(),
            cli.api_key.clone(),
        );
        // The /btw side-question client (bd-cv653.3.16): bound to the smol
        // role when it resolves AND credentials exist; interactive-only.
        let btw_client = pi::app::resolve_role_model(
            pi::models::ModelRole::Smol,
            &cli,
            &config,
            &model_registry,
        )
        .and_then(|resolution| {
            pi::btw::BtwClient::for_model_entry(
                &resolution.model_entry,
                &selection.model_entry,
                cli.api_key.as_deref(),
                &auth,
                config.secrets.as_ref(),
            )
        });
        // Rebinding factory (bd-9jgrt): lets `/model smol <spec>` rebuild the
        // /btw client mid-session against fresh on-disk credentials.
        let btw_api_key = cli.api_key.clone();
        let btw_primary_entry = selection.model_entry.clone();
        let btw_secrets_settings = config.secrets.clone();
        let btw_cwd = cwd.clone();
        let btw_factory: pi::btw::BtwClientFactory = std::sync::Arc::new(move |entry| {
            let Ok(mut auth) = pi::auth::AuthStorage::load(pi::config::Config::auth_path()) else {
                return None;
            };
            auth.set_command_working_directory(&btw_cwd).ok()?;
            pi::btw::BtwClient::for_model_entry(
                entry,
                &btw_primary_entry,
                btw_api_key.as_deref(),
                &auth,
                btw_secrets_settings.as_ref(),
            )
        });

        // Preserve launch role assignments in the classic command surface.
        // This is an in-memory view; command overrides never rewrite settings.
        let mut interactive_config = config.clone();
        // Auth recovery retains the effective CLI/workspace/global scope even
        // when no models match. Some(empty) also preserves --models '' clearing
        // configured patterns; this overlay never rewrites the settings file.
        interactive_config.enabled_models = Some(scoped_patterns.clone());
        let roles = interactive_config.model_roles.get_or_insert_default();
        roles.smol = cli.smol.clone().or_else(|| roles.smol.take());
        roles.slow = cli.slow.clone().or_else(|| roles.slow.take());
        roles.plan = cli.plan.clone().or_else(|| roles.plan.take());
        roles.advisor = cli.advisor.clone().or_else(|| roles.advisor.take());

        Box::pin(run_interactive_mode(
            agent_session,
            initial,
            messages,
            interactive_config,
            selection.model_entry.clone(),
            model_scope,
            available_models,
            title_client,
            !cli.no_session,
            resources,
            resource_cli,
            package_manager,
            Some(workspace_trust_guard),
            cwd.clone(),
            runtime_handle.clone(),
            workspace.clone(),
            ask_tool,
            btw_client,
            Some(btw_factory),
            mcp_manager,
            failover,
        ))
        .await
    } else {
        // Agent-hub steering (bd-cv653.5.3): when this process is a subagent
        // child, drain the parent's steering queue file between turns so
        // `hub agent steer` / peer bus messages reach the running child.
        if let Some(steer_file) = std::env::var_os("PI_SUBAGENT_STEER_FILE") {
            let steer_path = std::path::PathBuf::from(steer_file);
            let steering_fetcher: pi::agent::MessageFetcher = std::sync::Arc::new(move || {
                let path = steer_path.clone();
                Box::pin(async move {
                    pi::agent_hub::drain_steer_file(&path)
                        .into_iter()
                        .map(|body| {
                            pi::agent::QueuedAgentMessage::generated(pi::model::Message::User(
                                pi::model::UserMessage {
                                    content: pi::model::UserContent::Text(body),
                                    timestamp: std::time::SystemTime::now()
                                        .duration_since(std::time::UNIX_EPOCH)
                                        .map_or(0, |d| {
                                            i64::try_from(d.as_millis()).unwrap_or(i64::MAX)
                                        }),
                                },
                            ))
                        })
                        .collect()
                })
                    as futures::future::BoxFuture<'static, Vec<pi::agent::QueuedAgentMessage>>
            });
            agent_session
                .agent
                .register_message_fetchers(Some(steering_fetcher), None);
        }
        let result = run_print_mode(
            &mut agent_session,
            &mode,
            initial,
            messages,
            first_message_is_piped,
            &resources,
            runtime_handle.clone(),
            &config,
            &approval_state,
            Some(FailoverResolution {
                available_models: &model_registry.get_available(),
                auth: &auth,
                cli_api_key: cli.api_key.as_deref(),
            }),
            cli.wait_async || config.async_print_wake(),
            cli.max_time.map(Duration::from_secs),
        )
        .await;
        // Explicitly shut down extension runtimes before the session drops.
        // Without this, ExtensionRegion::drop() runs synchronously and cannot
        // coordinate with the QuickJS runtime thread, causing a GC assertion
        // failure (non-empty gc_obj_list) when 2+ JS extensions are loaded.
        if let Some(ref ext) = agent_session.extensions {
            ext.shutdown().await;
        }
        result
    };

    // Preserve the active account before final teardown. The shared tool
    // scope follows session switches, while a startup budget clone would
    // still refer to the original session. OwnedMutexGuard keeps this await
    // Send for the CLI driver.
    if !cli.no_session {
        let cx = pi::agent_cx::AgentCx::for_current_or_request();
        if let Ok(mut guard) = OwnedMutexGuard::lock(Arc::clone(&session_handle), &cx).await {
            let budget = shared_tools.snapshot().cost_scope().current();
            let flushed = async {
                if let Some(budget) = budget {
                    budget.checkpoint(&mut guard)?;
                    guard
                        .flush_autosave(pi::session::AutosaveFlushTrigger::Shutdown)
                        .await?;
                    let prepared = budget.prepare_handoff(&guard)?;
                    prepared.checkpoint(&mut guard)?;
                    guard
                        .flush_autosave(pi::session::AutosaveFlushTrigger::Shutdown)
                        .await?;
                    prepared.retire_session(&guard, cx.cx())
                } else {
                    guard.flush_autosave_on_shutdown().await
                }
            }
            .await;
            if let Err(e) = flushed {
                eprintln!("Warning: Failed to preserve session at shutdown: {e}");
            }
        }
    }

    result
}

/// Both browser modes use the normal local FTUI host with another output
/// surface. Remove the subcommand before any session/trust/bootstrap decision;
/// constructing a separate abbreviated session would bypass those policies.
fn prepare_web_companion_launch(cli: &mut cli::Cli, has_local_terminal: bool) -> Result<()> {
    let Some(cli::Commands::Web {
        terminal,
        port,
        bind,
        view_only,
        max_viewers,
        tls_cert,
        tls_key,
        allow_insecure_lan,
    }) = cli.command.as_ref()
    else {
        return Ok(());
    };
    if !cfg!(feature = "ftui") {
        bail!("`pi web` requires a build with FrankenTUI support");
    }
    if cli.classic
        || cli.print
        || cli.rpc
        || cli.acp
        || cli.mode.is_some()
        || cli.export.is_some()
        || cli.list_models.is_some()
        || cli.fetch_models.is_some()
        || cli.list_providers
        || cli.explain_extension_policy
        || cli.explain_repair_policy
    {
        bail!(
            "`pi web` runs the local FrankenTUI session; output/query modes and --classic cannot be combined with it"
        );
    }
    let parsed_bind: pi::web_remote::BindMode = bind.parse().map_err(anyhow::Error::msg)?;
    if tls_cert.is_some() != tls_key.is_some() {
        bail!("`pi web` TLS requires both --tls-cert <PATH> and --tls-key <PATH>");
    }
    if *terminal && cli.inline {
        bail!("`pi web --terminal` requires fullscreen rendering; remove --inline");
    }
    let (mode, bind_mode, viewer_limit) = if *terminal {
        (
            pi::web_remote::WebRemoteMode::Terminal,
            parsed_bind,
            pi::web_remote::MAX_WEB_VIEWERS,
        )
    } else {
        if parsed_bind != pi::web_remote::BindMode::Loopback {
            bail!(
                "`pi web` supports only --bind loopback; other bindings require --terminal with --tls-cert <PATH> and --tls-key <PATH> (or --allow-insecure-lan)"
            );
        }
        if tls_cert.is_some() {
            bail!("`pi web` TLS (--tls-cert/--tls-key) requires --terminal");
        }
        (
            pi::web_remote::WebRemoteMode::Companion,
            pi::web_remote::BindMode::Loopback,
            16,
        )
    };
    if !(1..=viewer_limit).contains(max_viewers) {
        bail!("`pi web --max-viewers` must be between 1 and {viewer_limit}");
    }
    if *terminal
        && parsed_bind != pi::web_remote::BindMode::Loopback
        && tls_cert.is_none()
        && !*allow_insecure_lan
    {
        bail!(
            "`pi web` refuses cleartext non-loopback binding (--bind {bind}) without TLS: pass --tls-cert <PATH> and --tls-key <PATH> (with --terminal), or pass --allow-insecure-lan to explicitly permit unencrypted network traffic"
        );
    }
    if !has_local_terminal {
        bail!(
            "`pi web` requires a local terminal for prompt and tool approvals; headless browser control is not supported"
        );
    }
    if bind_mode != pi::web_remote::BindMode::Loopback && tls_cert.is_none() && *allow_insecure_lan
    {
        eprintln!(
            "SECURITY WARNING: `pi web` is binding to {bind} WITHOUT TLS (--allow-insecure-lan); pairing bearer tokens and terminal frames will traverse the network in cleartext."
        );
    }
    cli.web_companion = Some(pi::web_remote::WebRemoteSettings {
        port: *port,
        bind_mode,
        view_only: *view_only,
        max_viewers: *max_viewers,
        tls_cert: tls_cert.clone(),
        tls_key: tls_key.clone(),
        allow_insecure_lan: *allow_insecure_lan,
        ..Default::default()
    });
    cli.web_remote_mode = mode;
    cli.command = None;
    #[cfg(feature = "ftui")]
    {
        cli.ftui = true;
    }
    Ok(())
}

const fn subcommand_uses_package_manager(command: &cli::Commands) -> bool {
    matches!(
        command,
        cli::Commands::Install { .. }
            | cli::Commands::Remove { .. }
            | cli::Commands::Update { .. }
            | cli::Commands::List
            | cli::Commands::Review { offline: false, .. }
            | cli::Commands::Config {
                show: true,
                paths: false,
                ..
            }
            | cli::Commands::Config {
                json: true,
                paths: false,
                ..
            }
            | cli::Commands::Config {
                show: false,
                paths: false,
                json: false,
            }
    )
}

fn establish_package_subcommand_trust(cwd: &Path, cli_trust: bool) -> Result<bool> {
    let trust_all_workspaces = Config::load_global_only()
        .ok()
        .and_then(|global| global.trust_all_workspaces)
        .unwrap_or(false);
    let inputs = pi::workspace_trust::TrustInputs {
        cli_trust,
        trust_all_workspaces,
        env_override: std::env::var(pi::workspace_trust::TRUST_ENV_VAR).ok(),
        // Package subcommands do not run the interactive agent UI. Project
        // configuration therefore requires a stored decision or an explicit
        // --trust/env/global override.
        interactive: false,
    };
    let state = pi::workspace_trust::establish(
        cwd,
        &pi::workspace_trust::WorkspaceTrustStore::default_path(),
        &inputs,
        prompt_workspace_trust,
    )?;
    if !state.trusted {
        eprintln!(
            "Warning: workspace not trusted; project-local package configuration is disabled for this subcommand. Pass --trust once or set {}=trusted to enable it.",
            pi::workspace_trust::TRUST_ENV_VAR
        );
    }
    Ok(state.trusted)
}

#[allow(clippy::too_many_lines)]
async fn handle_subcommand(
    command: cli::Commands,
    cwd: &Path,
    project_trusted: bool,
    cli: &mut cli::Cli,
) -> Result<()> {
    let manager = PackageManager::new(cwd.to_path_buf()).with_project_trust(project_trusted);
    match command {
        cli::Commands::Install { source, local } => {
            handle_package_install(&manager, &source, local).await?;
        }
        cli::Commands::Remove { source, local } => {
            handle_package_remove(&manager, &source, local).await?;
        }
        cli::Commands::Update { source } => {
            handle_package_update(&manager, source).await?;
        }
        cli::Commands::UpdateIndex => {
            handle_update_index().await?;
        }
        cli::Commands::Worktree {
            action,
            older_than_days,
        } => {
            handle_worktree(cwd, &action, older_than_days)?;
        }
        cli::Commands::Completions { shell } => {
            pi::completions::print_script(&shell, &mut std::io::stdout().lock())?;
        }
        cli::Commands::Complete { flag, prefix } => {
            pi::completions::complete(&flag, &prefix, &mut std::io::stdout().lock())?;
        }
        cli::Commands::Token { input } => {
            handle_token(&input)?;
        }
        cli::Commands::Profile { input, top } => {
            handle_profile(input.as_deref(), top)?;
        }
        cli::Commands::Import {
            from_claude,
            from_codex,
        } => {
            handle_import(from_claude.as_deref(), from_codex.as_deref())?;
        }
        cli::Commands::Recover {
            source,
            output,
            session_output,
            json,
            active,
            branch,
            root,
            allow_torn_tail,
        } => {
            let report = read_recovery_report(&source, allow_torn_tail)?;
            handle_recover_blocking(
                &report,
                output.as_deref(),
                session_output.as_deref(),
                json,
                active,
                branch.as_deref(),
                root,
            )?;
        }
        cli::Commands::Handoff {
            to,
            out,
            session,
            print,
        } => {
            handle_handoff(cwd, &to, out, session.as_deref(), print).await?;
        }
        cli::Commands::Rules { command } => {
            handle_rules(cwd, &command)?;
        }
        cli::Commands::Grievances { command } => {
            handle_grievances(cwd, &command)?;
        }
        cli::Commands::Commit {
            dry_run,
            include_lockfiles,
            all,
            bead,
            message,
        } => {
            handle_commit(
                cwd,
                dry_run,
                include_lockfiles,
                all,
                bead.as_deref(),
                message.as_deref(),
            )?;
        }
        cli::Commands::Stats {
            since,
            until,
            project,
            provider,
            model,
            format,
        } => {
            handle_stats(since, until, project.as_deref(), provider, model, &format)?;
        }
        cli::Commands::SelfUpdate { version, check } => {
            handle_self_update(version.as_deref(), check).await?;
        }
        cli::Commands::Review {
            target,
            focus,
            offline,
            fail_on,
            format,
            confidence_threshold,
            max_findings,
            out,
        } => {
            handle_review(
                cwd,
                &target,
                focus.as_deref(),
                fail_on.as_deref(),
                &format,
                confidence_threshold,
                max_findings,
                out,
                offline,
                project_trusted,
                cli,
            )
            .await?;
        }
        cli::Commands::Gc {
            older_than,
            keep_last,
            caches,
            dry_run,
            yes,
            empty_trash,
            restore,
            format,
        } => {
            handle_gc(
                &older_than,
                keep_last,
                caches,
                dry_run,
                yes,
                empty_trash,
                restore.as_deref(),
                &format,
            )?;
        }
        cli::Commands::ContextPreview {
            format,
            bead,
            changed_paths,
            failing_command,
            max_items,
            max_bytes,
            query,
        } => {
            handle_context_preview_blocking(
                cwd,
                &format,
                bead.as_deref(),
                &changed_paths,
                failing_command.as_deref(),
                max_items,
                max_bytes,
                &query,
            )?;
        }
        cli::Commands::SwarmProgress {
            input,
            since,
            format,
            out_json,
            out_text,
        } => {
            handle_swarm_progress_blocking(
                cwd,
                &input,
                since.as_deref(),
                &format,
                out_json.as_deref(),
                out_text.as_deref(),
            )?;
        }
        cli::Commands::SwarmReplayPreview {
            trace,
            policies,
            format,
            out_json,
            out_text,
            generated_at,
        } => {
            handle_swarm_replay_preview_blocking(
                cwd,
                &trace,
                &policies,
                &format,
                out_json.as_deref(),
                out_text.as_deref(),
                generated_at.as_deref(),
            )?;
        }
        cli::Commands::ValidationBroker { command } => {
            handle_validation_broker_blocking(cwd, &command)?;
        }
        cli::Commands::Search {
            query,
            tag,
            sort,
            limit,
        } => {
            handle_search(&query, tag.as_deref(), &sort, limit).await?;
        }
        cli::Commands::Info { name } => {
            handle_info_blocking(&name)?;
        }
        cli::Commands::List => {
            handle_package_list(&manager).await?;
        }
        cli::Commands::Config { show, paths, json } => {
            handle_config(&manager, cwd, show, paths, json).await?;
        }
        cli::Commands::Doctor {
            path,
            format,
            policy,
            fix,
            only,
        } => {
            handle_doctor(
                cwd,
                path.as_deref(),
                &format,
                policy.as_deref(),
                fix,
                only.as_deref(),
            )?;
        }
        cli::Commands::Usage { format, refresh } => {
            let auth = AuthStorage::load(Config::auth_path())?;
            let rows = pi::usage::gather_usage(&auth, refresh).await;
            if format == "json" {
                println!("{}", pi::usage::render_usage_json(&rows));
            } else {
                println!("{}", pi::usage::render_usage_text(&rows));
            }
        }
        cli::Commands::Web { .. } => {
            bail!("`pi web` must launch through the local FrankenTUI session");
        }
        cli::Commands::Gallery { format } => {
            let matrix = pi::gallery::GalleryMatrix::new();
            if format.eq_ignore_ascii_case("json") {
                println!("{}", matrix.render_report_json());
            } else {
                println!("Pi Component Gallery Matrix ({})", matrix.schema);
                println!("Total components: {}", matrix.items.len());
                for item in &matrix.items {
                    println!("\n[{:?}] {} ({:?})", item.category, item.name, item.state);
                    println!("  Description: {}", item.description);
                    println!("  Sample:\n{}", item.sample_output);
                }
            }
        }
        cli::Commands::Migrate { path, dry_run } => {
            handle_session_migrate(&path, dry_run)?;
        }
    }

    Ok(())
}

#[derive(Debug, Serialize)]
struct ValidationBrokerCommandReport {
    name: &'static str,
    action: String,
    cwd: String,
    store: String,
    output_writes: u8,
}

#[derive(Debug, Serialize)]
struct ValidationBrokerOutputPaths {
    json: Option<String>,
    text: Option<String>,
}

#[derive(Debug, Serialize)]
struct ValidationBrokerGuards {
    read_only_plan: bool,
    live_mutations: u8,
    refuses_output_overwrite: bool,
    destructive_actions: u8,
    provider_calls: u8,
}

#[derive(Debug, Serialize)]
struct ValidationBrokerStoreSummary {
    path: String,
    schema: String,
    status: String,
    total_records: usize,
    total_slots: usize,
    active_slots: usize,
    reusable_slots: usize,
    stale_slots: usize,
    expired_at_report_time_slots: usize,
    state_counts: BTreeMap<String, usize>,
    degraded_reasons: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ValidationBrokerStatusReport {
    schema: &'static str,
    generated_at_utc: String,
    command: ValidationBrokerCommandReport,
    store: ValidationBrokerStoreSummary,
    output_paths: ValidationBrokerOutputPaths,
    guards: ValidationBrokerGuards,
}

#[derive(Debug, Serialize)]
struct ValidationBrokerPlanReport {
    schema: &'static str,
    generated_at_utc: String,
    command: ValidationBrokerCommandReport,
    request_id: String,
    bead_id: String,
    read_only: bool,
    next_action: &'static str,
    decision: ValidationAdmissionDecisionRecord,
    store: ValidationBrokerStoreSummary,
    output_paths: ValidationBrokerOutputPaths,
    guards: ValidationBrokerGuards,
}

#[derive(Debug, Serialize)]
struct ValidationBrokerLeaseMutationReport {
    schema: &'static str,
    generated_at_utc: String,
    command: ValidationBrokerCommandReport,
    event: &'static str,
    lease: ValidationSlotLease,
    store: ValidationBrokerStoreSummary,
    output_paths: ValidationBrokerOutputPaths,
    guards: ValidationBrokerGuards,
}

#[allow(clippy::too_many_lines)]
fn handle_validation_broker_blocking(
    cwd: &Path,
    command: &cli::ValidationBrokerCommand,
) -> Result<()> {
    match command {
        cli::ValidationBrokerCommand::Status {
            store,
            format,
            out_json,
            out_text,
            generated_at,
        } => {
            let generated_at_utc = validation_broker_generated_at(
                "validation-broker status",
                generated_at.as_deref(),
            )?;
            let store_path = resolve_cli_path(cwd, store);
            let slot_store = ValidationSlotStore::new(&store_path);
            let snapshot = slot_store.load_snapshot();
            let output_paths =
                validation_broker_output_paths(out_json.as_deref(), out_text.as_deref());
            let report = ValidationBrokerStatusReport {
                schema: VALIDATION_BROKER_CLI_STATUS_SCHEMA,
                generated_at_utc: generated_at_utc.clone(),
                command: validation_broker_command_report(
                    cwd,
                    "status",
                    store,
                    output_paths.output_writes(),
                ),
                store: validation_store_summary(&store_path, &snapshot, &generated_at_utc),
                output_paths,
                guards: validation_broker_guards(true, 0),
            };
            emit_validation_broker_status(
                cwd,
                &report,
                format,
                out_json.as_deref(),
                out_text.as_deref(),
            )?;
        }
        cli::ValidationBrokerCommand::Plan {
            request,
            inputs,
            store,
            policy,
            format,
            out_json,
            out_text,
            generated_at,
        } => {
            let generated_at_utc =
                validation_broker_generated_at("validation-broker plan", generated_at.as_deref())?;
            let request_path = resolve_cli_path(cwd, request);
            let inputs_path = resolve_cli_path(cwd, inputs);
            let context =
                read_validation_broker_json::<ValidationAdmissionRequestContext>(&request_path)?;
            let input_snapshot =
                read_validation_broker_json::<ValidationBrokerInputSnapshot>(&inputs_path)?;
            if input_snapshot.schema != VALIDATION_BROKER_INPUT_SCHEMA {
                return Err(validation_broker_validation_error(format!(
                    "validation-broker plan requires inputs schema {VALIDATION_BROKER_INPUT_SCHEMA}, got {}",
                    input_snapshot.schema
                )));
            }
            let policy = match policy {
                Some(path) => read_validation_broker_json::<ValidationAdmissionPolicy>(
                    &resolve_cli_path(cwd, path),
                )?,
                None => ValidationAdmissionPolicy::default(),
            };
            let store_path = resolve_cli_path(cwd, store);
            let slot_store = ValidationSlotStore::new(&store_path);
            let snapshot = slot_store.load_snapshot();
            let decision = decide_validation_admission(
                context.clone(),
                &input_snapshot,
                &snapshot,
                &policy,
                &generated_at_utc,
            )?;
            if decision.schema != VALIDATION_BROKER_DECISION_SCHEMA {
                return Err(validation_broker_validation_error(format!(
                    "validation-broker plan produced unexpected decision schema {}",
                    decision.schema
                )));
            }
            let output_paths =
                validation_broker_output_paths(out_json.as_deref(), out_text.as_deref());
            let next_action = validation_broker_next_action(&decision.decision);
            let report = ValidationBrokerPlanReport {
                schema: VALIDATION_BROKER_CLI_PLAN_SCHEMA,
                generated_at_utc: generated_at_utc.clone(),
                command: validation_broker_command_report(
                    cwd,
                    "plan",
                    store,
                    output_paths.output_writes(),
                ),
                request_id: context.request_id,
                bead_id: context.request.bead_id,
                read_only: true,
                next_action,
                decision,
                store: validation_store_summary(&store_path, &snapshot, &generated_at_utc),
                output_paths,
                guards: validation_broker_guards(true, 0),
            };
            emit_validation_broker_plan(
                cwd,
                &report,
                format,
                out_json.as_deref(),
                out_text.as_deref(),
            )?;
        }
        cli::ValidationBrokerCommand::Acquire {
            request,
            store,
            started_at,
            expires_at,
            format,
            out_json,
            out_text,
        } => {
            let request_path = resolve_cli_path(cwd, request);
            let request = read_validation_broker_json::<ValidationSlotRequest>(&request_path)?;
            let lease =
                ValidationSlotLease::acquire(request, started_at.clone(), expires_at.clone())?;
            let store_path = resolve_cli_path(cwd, store);
            let slot_store = ValidationSlotStore::new(&store_path);
            let snapshot = slot_store.load_snapshot();
            ensure_validation_store_mutable(&snapshot)?;
            if snapshot.latest_by_slot_id.contains_key(&lease.slot_id) {
                return Err(validation_broker_validation_error(format!(
                    "validation-broker acquire refuses duplicate slot_id {}",
                    lease.slot_id
                )));
            }
            slot_store.append_lease("acquired", started_at.clone(), &lease)?;
            let updated = slot_store.load_snapshot();
            emit_validation_broker_lease_mutation(
                cwd,
                "acquire",
                "acquired",
                store,
                &store_path,
                &updated,
                lease,
                started_at,
                format,
                out_json.as_deref(),
                out_text.as_deref(),
            )?;
        }
        cli::ValidationBrokerCommand::Renew {
            store,
            slot_id,
            owner,
            heartbeat_at,
            expires_at,
            format,
            out_json,
            out_text,
        } => {
            let store_path = resolve_cli_path(cwd, store);
            let slot_store = ValidationSlotStore::new(&store_path);
            let snapshot = slot_store.load_snapshot();
            ensure_validation_store_mutable(&snapshot)?;
            let mut lease = validation_broker_latest_lease(&snapshot, slot_id)?;
            lease.renew(owner, heartbeat_at.clone(), expires_at.clone())?;
            slot_store.append_lease("renewed", heartbeat_at.clone(), &lease)?;
            let updated = slot_store.load_snapshot();
            emit_validation_broker_lease_mutation(
                cwd,
                "renew",
                "renewed",
                store,
                &store_path,
                &updated,
                lease,
                heartbeat_at,
                format,
                out_json.as_deref(),
                out_text.as_deref(),
            )?;
        }
        cli::ValidationBrokerCommand::Release {
            store,
            slot_id,
            owner,
            at,
            reason,
            format,
            out_json,
            out_text,
        } => {
            let store_path = resolve_cli_path(cwd, store);
            let slot_store = ValidationSlotStore::new(&store_path);
            let snapshot = slot_store.load_snapshot();
            ensure_validation_store_mutable(&snapshot)?;
            let mut lease = validation_broker_latest_lease(&snapshot, slot_id)?;
            lease.release(owner, at.clone(), reason.clone())?;
            slot_store.append_lease("released", at.clone(), &lease)?;
            let updated = slot_store.load_snapshot();
            emit_validation_broker_lease_mutation(
                cwd,
                "release",
                "released",
                store,
                &store_path,
                &updated,
                lease,
                at,
                format,
                out_json.as_deref(),
                out_text.as_deref(),
            )?;
        }
    }

    Ok(())
}

impl ValidationBrokerOutputPaths {
    fn output_writes(&self) -> u8 {
        u8::from(self.json.is_some()) + u8::from(self.text.is_some())
    }
}

fn validation_broker_output_paths(
    out_json: Option<&str>,
    out_text: Option<&str>,
) -> ValidationBrokerOutputPaths {
    ValidationBrokerOutputPaths {
        json: out_json.map(ToOwned::to_owned),
        text: out_text.map(ToOwned::to_owned),
    }
}

const fn validation_broker_guards(
    read_only_plan: bool,
    live_mutations: u8,
) -> ValidationBrokerGuards {
    ValidationBrokerGuards {
        read_only_plan,
        live_mutations,
        refuses_output_overwrite: true,
        destructive_actions: 0,
        provider_calls: 0,
    }
}

fn validation_broker_command_report(
    cwd: &Path,
    action: impl Into<String>,
    store: &str,
    output_writes: u8,
) -> ValidationBrokerCommandReport {
    ValidationBrokerCommandReport {
        name: "validation-broker",
        action: action.into(),
        cwd: cwd.display().to_string(),
        store: store.to_string(),
        output_writes,
    }
}

fn read_validation_broker_json<T>(path: &Path) -> Result<T>
where
    T: DeserializeOwned,
{
    let raw = fs::read_to_string(path)?;
    serde_json::from_str(&raw).map_err(Into::into)
}

fn validation_store_summary(
    path: &Path,
    snapshot: &ValidationSlotStoreSnapshot,
    now_utc: &str,
) -> ValidationBrokerStoreSummary {
    let mut state_counts = BTreeMap::new();
    let mut active_slots = 0usize;
    let mut reusable_slots = 0usize;
    let mut stale_slots = 0usize;
    let mut expired_at_report_time_slots = 0usize;
    for lease in snapshot.latest_by_slot_id.values() {
        let state_key = validation_slot_state_key(&lease.state);
        *state_counts.entry(state_key.to_string()).or_insert(0) += 1;
        match lease.state {
            ValidationSlotState::Requested | ValidationSlotState::Active => active_slots += 1,
            ValidationSlotState::Reusable => reusable_slots += 1,
            ValidationSlotState::Stale => stale_slots += 1,
            ValidationSlotState::Failed
            | ValidationSlotState::Released
            | ValidationSlotState::Expired
            | ValidationSlotState::Degraded => {}
        }
        if lease.is_stale_at(now_utc).unwrap_or(false) {
            expired_at_report_time_slots += 1;
        }
    }

    ValidationBrokerStoreSummary {
        path: path.display().to_string(),
        schema: snapshot.schema.clone(),
        status: format!("{:?}", snapshot.status).to_ascii_lowercase(),
        total_records: snapshot.leases.len(),
        total_slots: snapshot.latest_by_slot_id.len(),
        active_slots,
        reusable_slots,
        stale_slots,
        expired_at_report_time_slots,
        state_counts,
        degraded_reasons: snapshot.degraded_reasons.clone(),
    }
}

const fn validation_slot_state_key(state: &ValidationSlotState) -> &'static str {
    match state {
        ValidationSlotState::Requested => "requested",
        ValidationSlotState::Active => "active",
        ValidationSlotState::Reusable => "reusable",
        ValidationSlotState::Stale => "stale",
        ValidationSlotState::Failed => "failed",
        ValidationSlotState::Released => "released",
        ValidationSlotState::Expired => "expired",
        ValidationSlotState::Degraded => "degraded",
    }
}

const fn validation_decision_key(decision: &ValidationAdmissionDecision) -> &'static str {
    match decision {
        ValidationAdmissionDecision::Allow => "allow",
        ValidationAdmissionDecision::Wait => "wait",
        ValidationAdmissionDecision::Coalesce => "coalesce",
        ValidationAdmissionDecision::Narrow => "narrow",
        ValidationAdmissionDecision::DenyLocalFallback => "deny_local_fallback",
        ValidationAdmissionDecision::StaleRecover => "stale_recover",
        ValidationAdmissionDecision::DegradedBlock => "degraded_block",
    }
}

const fn validation_broker_next_action(decision: &ValidationAdmissionDecision) -> &'static str {
    match decision {
        ValidationAdmissionDecision::Allow => "run_now",
        ValidationAdmissionDecision::Wait => "wait",
        ValidationAdmissionDecision::Coalesce => "coalesce_with_reusable_slot",
        ValidationAdmissionDecision::Narrow => "narrow_scope",
        ValidationAdmissionDecision::DenyLocalFallback
        | ValidationAdmissionDecision::DegradedBlock => "surface_blocker",
        ValidationAdmissionDecision::StaleRecover => "recover_stale_slot_or_bead",
    }
}

fn validation_broker_generated_at(label: &str, generated_at: Option<&str>) -> Result<String> {
    let Some(value) = generated_at.and_then(non_empty_string) else {
        return Ok(chrono::Utc::now().to_rfc3339());
    };
    match chrono::DateTime::parse_from_rfc3339(&value) {
        Ok(parsed) if parsed.offset().local_minus_utc() == 0 => {}
        Ok(_) => {
            return Err(validation_broker_validation_error(format!(
                "{label} requires --generated-at to use UTC offset: {value}"
            )));
        }
        Err(_) => {
            return Err(validation_broker_validation_error(format!(
                "{label} requires --generated-at to be RFC3339: {value}"
            )));
        }
    }
    Ok(value)
}

fn ensure_validation_store_mutable(snapshot: &ValidationSlotStoreSnapshot) -> Result<()> {
    if snapshot.is_degraded() {
        Err(validation_broker_validation_error(format!(
            "refusing to mutate degraded validation slot store: {}",
            snapshot.degraded_reasons.join("; ")
        )))
    } else {
        Ok(())
    }
}

fn validation_broker_latest_lease(
    snapshot: &ValidationSlotStoreSnapshot,
    slot_id: &str,
) -> Result<ValidationSlotLease> {
    snapshot
        .latest_by_slot_id
        .get(slot_id)
        .cloned()
        .ok_or_else(|| {
            validation_broker_validation_error(format!(
                "validation-broker slot_id {slot_id} not found"
            ))
        })
}

fn validation_broker_validation_error(message: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(pi::error::Error::validation(message.into()))
}

fn emit_validation_broker_status(
    cwd: &Path,
    report: &ValidationBrokerStatusReport,
    format: &str,
    out_json: Option<&str>,
    out_text: Option<&str>,
) -> Result<()> {
    let json_output = serde_json::to_string_pretty(report)?;
    let text_output = render_validation_broker_status_text(report);
    emit_validation_broker_output(cwd, &json_output, &text_output, format, out_json, out_text)
}

fn emit_validation_broker_plan(
    cwd: &Path,
    report: &ValidationBrokerPlanReport,
    format: &str,
    out_json: Option<&str>,
    out_text: Option<&str>,
) -> Result<()> {
    let json_output = serde_json::to_string_pretty(report)?;
    let text_output = render_validation_broker_plan_text(report);
    emit_validation_broker_output(cwd, &json_output, &text_output, format, out_json, out_text)
}

#[allow(clippy::too_many_arguments)]
fn emit_validation_broker_lease_mutation(
    cwd: &Path,
    action: &str,
    event: &'static str,
    store_arg: &str,
    store_path: &Path,
    snapshot: &ValidationSlotStoreSnapshot,
    lease: ValidationSlotLease,
    generated_at_utc: &str,
    format: &str,
    out_json: Option<&str>,
    out_text: Option<&str>,
) -> Result<()> {
    let output_paths = validation_broker_output_paths(out_json, out_text);
    let report = ValidationBrokerLeaseMutationReport {
        schema: VALIDATION_BROKER_CLI_LEASE_MUTATION_SCHEMA,
        generated_at_utc: generated_at_utc.to_string(),
        command: validation_broker_command_report(
            cwd,
            action,
            store_arg,
            output_paths.output_writes(),
        ),
        event,
        lease,
        store: validation_store_summary(store_path, snapshot, generated_at_utc),
        output_paths,
        guards: validation_broker_guards(false, 1),
    };
    let json_output = serde_json::to_string_pretty(&report)?;
    let text_output = render_validation_broker_lease_text(&report);
    emit_validation_broker_output(cwd, &json_output, &text_output, format, out_json, out_text)
}

fn emit_validation_broker_output(
    cwd: &Path,
    json_output: &str,
    text_output: &str,
    format: &str,
    out_json: Option<&str>,
    out_text: Option<&str>,
) -> Result<()> {
    if let Some(path) = out_json {
        write_validation_broker_output(&resolve_cli_path(cwd, path), json_output, "JSON output")?;
    }
    if let Some(path) = out_text {
        write_validation_broker_output(&resolve_cli_path(cwd, path), text_output, "text output")?;
    }
    if out_json.is_none() && out_text.is_none() {
        match format {
            "json" => println!("{json_output}"),
            "text" => print!("{text_output}"),
            other => {
                return Err(validation_broker_validation_error(format!(
                    "unsupported validation-broker format: {other}"
                )));
            }
        }
    }
    Ok(())
}

fn write_validation_broker_output(path: &Path, content: &str, label: &str) -> Result<()> {
    if path.exists() {
        return Err(validation_broker_validation_error(format!(
            "refusing to overwrite existing validation-broker {label}: {}",
            path.display()
        )));
    }
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, content)?;
    Ok(())
}

fn render_validation_broker_status_text(report: &ValidationBrokerStatusReport) -> String {
    let mut output = String::new();
    let _ = writeln!(output, "Validation Broker Status");
    let _ = writeln!(output, "schema: {}", report.schema);
    let _ = writeln!(output, "generated_at_utc: {}", report.generated_at_utc);
    push_validation_store_summary_text(&mut output, &report.store);
    push_validation_list(
        &mut output,
        "degraded_reasons",
        &report.store.degraded_reasons,
    );
    output
}

fn render_validation_broker_plan_text(report: &ValidationBrokerPlanReport) -> String {
    let mut output = String::new();
    let _ = writeln!(output, "Validation Broker Plan");
    let _ = writeln!(output, "schema: {}", report.schema);
    let _ = writeln!(output, "generated_at_utc: {}", report.generated_at_utc);
    let _ = writeln!(output, "read_only: {}", report.read_only);
    let _ = writeln!(output, "request_id: {}", report.request_id);
    let _ = writeln!(output, "bead_id: {}", report.bead_id);
    let _ = writeln!(
        output,
        "decision: {}",
        validation_decision_key(&report.decision.decision)
    );
    let _ = writeln!(output, "next_action: {}", report.next_action);
    let _ = writeln!(output, "confidence: {}", report.decision.confidence);
    push_validation_list(&mut output, "reasons", &report.decision.reasons);
    push_validation_list(
        &mut output,
        "required_actions",
        &report.decision.required_actions,
    );
    push_validation_list(&mut output, "no_claims", &report.decision.no_claims);
    push_validation_store_summary_text(&mut output, &report.store);
    output
}

fn render_validation_broker_lease_text(report: &ValidationBrokerLeaseMutationReport) -> String {
    let mut output = String::new();
    let _ = writeln!(output, "Validation Broker Lease");
    let _ = writeln!(output, "schema: {}", report.schema);
    let _ = writeln!(output, "generated_at_utc: {}", report.generated_at_utc);
    let _ = writeln!(output, "event: {}", report.event);
    let _ = writeln!(output, "slot_id: {}", report.lease.slot_id);
    let _ = writeln!(
        output,
        "state: {}",
        validation_slot_state_key(&report.lease.state)
    );
    let _ = writeln!(output, "owner_agent: {}", report.lease.owner_agent);
    let _ = writeln!(output, "bead_id: {}", report.lease.bead_id);
    push_validation_store_summary_text(&mut output, &report.store);
    output
}

fn push_validation_store_summary_text(output: &mut String, store: &ValidationBrokerStoreSummary) {
    let _ = writeln!(output, "store: {}", store.path);
    let _ = writeln!(output, "store_status: {}", store.status);
    let _ = writeln!(output, "total_records: {}", store.total_records);
    let _ = writeln!(output, "total_slots: {}", store.total_slots);
    let _ = writeln!(output, "active_slots: {}", store.active_slots);
    let _ = writeln!(output, "reusable_slots: {}", store.reusable_slots);
    let _ = writeln!(output, "stale_slots: {}", store.stale_slots);
    let _ = writeln!(
        output,
        "expired_at_report_time_slots: {}",
        store.expired_at_report_time_slots
    );
}

fn push_validation_list(output: &mut String, label: &str, values: &[String]) {
    let _ = writeln!(output, "{label}:");
    if values.is_empty() {
        let _ = writeln!(output, "- none");
    } else {
        for value in values {
            let _ = writeln!(output, "- {value}");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_swarm_progress_blocking(
    cwd: &Path,
    input: &str,
    since: Option<&str>,
    format: &str,
    out_json: Option<&str>,
    out_text: Option<&str>,
) -> Result<()> {
    let input = read_swarm_progress_input(cwd, input)?;
    validate_swarm_progress_since(&input, since)?;
    let report = evaluate_progress_slo(input);
    if report.schema != SWARM_PROGRESS_SLO_SCHEMA {
        bail!(
            "swarm-progress produced unexpected schema {}, expected {SWARM_PROGRESS_SLO_SCHEMA}",
            report.schema
        );
    }
    emit_swarm_progress_output(cwd, &report, format, out_json, out_text)
}

fn read_swarm_progress_input(cwd: &Path, input: &str) -> Result<ProgressSloEvaluationInput> {
    let input_arg = non_empty_string(input)
        .ok_or_else(|| anyhow::anyhow!("swarm-progress requires --input"))?;
    let input_path = resolve_cli_path(cwd, &input_arg);
    let raw = fs::read_to_string(&input_path).map_err(|err| {
        anyhow::anyhow!(
            "swarm-progress failed to read --input {}: {err}",
            input_path.display()
        )
    })?;
    serde_json::from_str::<ProgressSloEvaluationInput>(&raw).map_err(|err| {
        anyhow::anyhow!(
            "swarm-progress requires normalized progress SLO input JSON at {}: {err}",
            input_path.display()
        )
    })
}

fn validate_swarm_progress_since(
    input: &ProgressSloEvaluationInput,
    since: Option<&str>,
) -> Result<()> {
    let Some(since) = since else {
        return Ok(());
    };
    let Some(since) = non_empty_string(since) else {
        bail!("swarm-progress requires non-empty --since values");
    };
    if input.time_window.comparison_baseline != since {
        bail!(
            "swarm-progress --since {since} does not match input time_window.comparison_baseline {}",
            input.time_window.comparison_baseline
        );
    }
    Ok(())
}

fn emit_swarm_progress_output(
    cwd: &Path,
    report: &ProgressSloReport,
    format: &str,
    out_json: Option<&str>,
    out_text: Option<&str>,
) -> Result<()> {
    let json_output = serde_json::to_string_pretty(report)?;
    let text_output = render_swarm_progress_text(report);
    if let Some(path) = out_json {
        write_swarm_progress_output(&resolve_cli_path(cwd, path), &json_output, "JSON output")?;
    }
    if let Some(path) = out_text {
        write_swarm_progress_output(&resolve_cli_path(cwd, path), &text_output, "text output")?;
    }
    if out_json.is_none() && out_text.is_none() {
        match format {
            "json" => println!("{json_output}"),
            "text" => print!("{text_output}"),
            other => bail!("unsupported swarm-progress format: {other}"),
        }
    }
    Ok(())
}

fn write_swarm_progress_output(path: &Path, content: &str, label: &str) -> Result<()> {
    if path.exists() {
        bail!(
            "refusing to overwrite existing swarm-progress {label}: {}",
            path.display()
        );
    }
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, content)?;
    Ok(())
}

fn render_swarm_progress_text(report: &ProgressSloReport) -> String {
    let mut output = String::new();
    let _ = writeln!(output, "Swarm Progress SLO");
    let _ = writeln!(output, "schema: {}", report.schema);
    let _ = writeln!(output, "generated_at: {}", report.generated_at);
    let _ = writeln!(
        output,
        "status: {}",
        swarm_progress_json_key(&report.status)
    );
    let _ = writeln!(output, "confidence: {:.3}", report.confidence);
    let _ = writeln!(
        output,
        "window: {} -> {} ({}s, baseline={})",
        report.time_window.start_utc,
        report.time_window.end_utc,
        report.time_window.duration_seconds,
        report.time_window.comparison_baseline
    );
    let _ = writeln!(output, "advisory_only: true");
    let _ = writeln!(output, "read_only: true");
    let _ = writeln!(output, "live_mutations: 0");
    let _ = writeln!(
        output,
        "authority_boundary: no live Beads/git/Agent Mail/RCH mutations"
    );
    push_swarm_progress_list(&mut output, "reasons", &report.reason_ids);
    push_swarm_progress_metrics(&mut output, report);
    push_swarm_progress_saturation(&mut output, report);
    push_swarm_progress_list(&mut output, "next_actions", &report.next_actions);
    push_swarm_progress_list(&mut output, "suppressed_claims", &report.suppressed_claims);
    let _ = writeln!(output, "source_statuses: {}", report.source_statuses.len());
    output
}

fn push_swarm_progress_metrics(output: &mut String, report: &ProgressSloReport) {
    let metrics = &report.progress_metrics;
    let _ = writeln!(output, "metrics:");
    let _ = writeln!(output, "- closed_beads: {}", metrics.closed_beads);
    let _ = writeln!(output, "- open_beads: {}", metrics.open_beads);
    let _ = writeln!(output, "- in_progress_beads: {}", metrics.in_progress_beads);
    let _ = writeln!(output, "- ready_beads: {}", metrics.ready_beads);
    let _ = writeln!(
        output,
        "- dependency_blocked_beads: {}",
        metrics.dependency_blocked_beads
    );
    let _ = writeln!(output, "- commits: {}", metrics.commits);
    let _ = writeln!(output, "- pushed_commits: {}", metrics.pushed_commits);
    let _ = writeln!(
        output,
        "- stale_in_progress_candidates: {}",
        metrics.stale_in_progress_candidates
    );
    let _ = writeln!(
        output,
        "- agent_mail_health: {}",
        swarm_progress_json_key(&metrics.agent_mail_health)
    );
    let _ = writeln!(
        output,
        "- rch_posture: {}",
        swarm_progress_json_key(&metrics.rch_posture)
    );
    let _ = writeln!(
        output,
        "- validation_broker_posture: {}",
        swarm_progress_json_key(&metrics.validation_broker_posture)
    );
}

fn push_swarm_progress_saturation(output: &mut String, report: &ProgressSloReport) {
    let saturation = &report.saturation_summary;
    let _ = writeln!(output, "saturation:");
    let _ = writeln!(
        output,
        "- coordination_saturation: {}",
        swarm_progress_json_key(&saturation.coordination_saturation)
    );
    let _ = writeln!(
        output,
        "- build_saturation: {}",
        swarm_progress_json_key(&saturation.build_saturation)
    );
    let _ = writeln!(
        output,
        "- validation_saturation: {}",
        swarm_progress_json_key(&saturation.validation_saturation)
    );
    let _ = writeln!(
        output,
        "- queue_convergence: {}",
        swarm_progress_json_key(&saturation.queue_convergence)
    );
    let _ = writeln!(
        output,
        "- recommended_operator_posture: {}",
        swarm_progress_json_key(&saturation.recommended_operator_posture)
    );
}

fn push_swarm_progress_list(output: &mut String, label: &str, values: &[String]) {
    let _ = writeln!(output, "{label}:");
    if values.is_empty() {
        let _ = writeln!(output, "- none");
    } else {
        for value in values {
            let _ = writeln!(output, "- {value}");
        }
    }
}

fn swarm_progress_json_key(value: &impl Serialize) -> String {
    serde_json::to_string(value).map_or_else(
        |_| "unknown".to_string(),
        |raw| raw.trim_matches('"').to_string(),
    )
}

const SWARM_REPLAY_PREVIEW_SCHEMA: &str = "pi.swarm.replay_preview.v1";

#[derive(Debug, Serialize)]
struct SwarmReplayPreviewReport<'a> {
    schema: &'static str,
    generated_at_utc: String,
    command: SwarmReplayPreviewCommand,
    trace: SwarmReplayPreviewTraceSummary,
    replay: SwarmReplayPreviewReplaySummary,
    policies: SwarmReplayPreviewPolicySection<'a>,
    recommendation: Option<SwarmReplayPreviewPolicySummary<'a>>,
    output_paths: SwarmReplayPreviewOutputPaths,
    guards: SwarmReplayPreviewGuards,
}

#[derive(Debug, Serialize)]
struct SwarmReplayPreviewCommand {
    invocation: &'static str,
    cwd: String,
    read_only_replay: bool,
    provider_calls: u8,
    live_mutations: u8,
    output_writes: u8,
}

#[derive(Debug, Serialize)]
struct SwarmReplayPreviewTraceSummary {
    path: String,
    schema: String,
    trace_id: String,
    generated_at: String,
    source_count: u64,
    event_count: u64,
    first_event_id: Option<String>,
    last_event_id: Option<String>,
    redaction_status: String,
    uncertainty_state: String,
}

#[derive(Debug, Serialize)]
struct SwarmReplayPreviewReplaySummary {
    schema: &'static str,
    replayed_event_count: u64,
    final_logical_clock: u64,
    snapshot_count: u64,
    diagnostic_count: u64,
    diagnostics: Vec<SwarmReplayPreviewDiagnosticSummary>,
    final_state: SwarmReplayPreviewStateSummary,
    resource_saturation_points: u64,
    first_saturation_reasons: Vec<String>,
}

#[derive(Debug, Serialize)]
struct SwarmReplayPreviewDiagnosticSummary {
    code: String,
    severity: String,
    event_id: Option<String>,
    message: String,
}

#[derive(Debug, Serialize)]
struct SwarmReplayPreviewStateSummary {
    bead_count: u64,
    agent_count: u64,
    active_reservation_count: u64,
    active_build_slot_count: u64,
    rch_job_count: u64,
    validation_gate_count: u64,
    runpack_recommendation_count: u64,
    operator_handoff_count: u64,
    reservation_conflict_count: u64,
    agent_mail_available: bool,
    missing_agent_mail_evidence: bool,
    dirty_worktree: Option<bool>,
}

#[derive(Debug, Serialize)]
struct SwarmReplayPreviewPolicySection<'a> {
    schema: &'static str,
    requested_policy_ids: Vec<String>,
    evaluated_policy_ids: Vec<String>,
    decision_count: u64,
    comparison_count: u64,
    distinct_action_count: u64,
    score_spread: Option<i64>,
    comparisons: Vec<SwarmReplayPreviewPolicySummary<'a>>,
}

#[derive(Debug, Clone, Serialize)]
struct SwarmReplayPreviewPolicySummary<'a> {
    policy_id: &'a str,
    rank: u64,
    score: i64,
    confidence: &'a str,
    confidence_score: u64,
    throughput_actions: u64,
    validation_commands_deferred: u64,
    local_fallback_risk: &'a str,
    reservation_conflicts_avoided: u64,
    stale_work_reclaimed: u64,
    missing_data_claims: Vec<&'a str>,
    rationale: Vec<&'a str>,
}

#[derive(Debug, Serialize)]
struct SwarmReplayPreviewOutputPaths {
    json: Option<String>,
    text: Option<String>,
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Serialize)]
struct SwarmReplayPreviewGuards {
    read_only_replay: bool,
    no_live_mutation: bool,
    no_network_required: bool,
    output_artifacts_only: bool,
    runpack_not_source_of_truth: bool,
}

#[allow(clippy::too_many_arguments)]
fn handle_swarm_replay_preview_blocking(
    cwd: &Path,
    trace: &str,
    policy_names: &[String],
    format: &str,
    out_json: Option<&str>,
    out_text: Option<&str>,
    generated_at: Option<&str>,
) -> Result<()> {
    let trace_arg = non_empty_string(trace)
        .ok_or_else(|| anyhow::anyhow!("swarm-replay-preview requires --trace"))?;
    let trace_path = resolve_cli_path(cwd, &trace_arg);
    let trace_raw = fs::read_to_string(&trace_path)?;
    let trace = serde_json::from_str::<SwarmReplayTrace>(&trace_raw)?;
    if trace.schema != SWARM_REPLAY_TRACE_SCHEMA {
        bail!(
            "swarm-replay-preview requires trace schema {SWARM_REPLAY_TRACE_SCHEMA}, got {}",
            trace.schema
        );
    }
    let selected_policies = selected_swarm_replay_policies(policy_names)?;
    let replay_report = replay_swarm_trace(&trace)?;
    let policy_report =
        evaluate_swarm_replay_baseline_policies(&replay_report, &selected_policies)?;
    let generated_at_utc = swarm_replay_preview_generated_at(generated_at)?;
    let output_writes = u8::from(out_json.is_some()) + u8::from(out_text.is_some());
    let output_paths = SwarmReplayPreviewOutputPaths {
        json: out_json.map(ToString::to_string),
        text: out_text.map(ToString::to_string),
    };
    let report = build_swarm_replay_preview_report(
        cwd,
        &trace_arg,
        generated_at_utc,
        output_writes,
        output_paths,
        &trace,
        &replay_report,
        &policy_report,
    );
    let json_output = serde_json::to_string_pretty(&report)?;
    let text_output = render_swarm_replay_preview_text(&report);

    if let Some(path) = out_json {
        write_swarm_replay_preview_output(
            &resolve_cli_path(cwd, path),
            &json_output,
            "JSON preview",
        )?;
    }
    if let Some(path) = out_text {
        write_swarm_replay_preview_output(
            &resolve_cli_path(cwd, path),
            &text_output,
            "text preview",
        )?;
    }
    if out_json.is_none() && out_text.is_none() {
        match format {
            "json" => println!("{json_output}"),
            "text" => print!("{text_output}"),
            other => bail!("unsupported swarm-replay-preview format: {other}"),
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn build_swarm_replay_preview_report<'a>(
    cwd: &Path,
    trace_path: &str,
    generated_at_utc: String,
    output_writes: u8,
    output_paths: SwarmReplayPreviewOutputPaths,
    trace: &SwarmReplayTrace,
    replay_report: &pi::swarm_replay::SwarmReplayReport,
    policy_report: &'a pi::swarm_replay::SwarmReplayPolicyReport,
) -> SwarmReplayPreviewReport<'a> {
    let comparisons = policy_report
        .policy_comparisons
        .iter()
        .map(summarize_swarm_replay_policy_comparison)
        .collect::<Vec<_>>();
    let recommendation = policy_report
        .policy_comparisons
        .first()
        .map(summarize_swarm_replay_policy_comparison);
    let score_spread = policy_score_spread(&policy_report.policy_comparisons);
    let distinct_action_count = {
        let actions = policy_report
            .decisions
            .iter()
            .map(|decision| decision.action.as_str())
            .collect::<BTreeSet<_>>();
        u64::try_from(actions.len()).unwrap_or(u64::MAX)
    };
    let first_saturation_reasons = replay_report
        .resource_pressure_timeline
        .iter()
        .find(|snapshot| !snapshot.saturation_reasons.is_empty())
        .map(|snapshot| snapshot.saturation_reasons.clone())
        .unwrap_or_default();

    SwarmReplayPreviewReport {
        schema: SWARM_REPLAY_PREVIEW_SCHEMA,
        generated_at_utc,
        command: SwarmReplayPreviewCommand {
            invocation: "pi swarm-replay-preview",
            cwd: normalize_display_path(cwd),
            read_only_replay: true,
            provider_calls: 0,
            live_mutations: 0,
            output_writes,
        },
        trace: SwarmReplayPreviewTraceSummary {
            path: trace_path.to_string(),
            schema: trace.schema.clone(),
            trace_id: trace.trace_id.clone(),
            generated_at: trace.generated_at.clone(),
            source_count: u64::try_from(trace.source_inventory.len()).unwrap_or(u64::MAX),
            event_count: u64::try_from(trace.events.len()).unwrap_or(u64::MAX),
            first_event_id: trace.events.first().map(|event| event.event_id.clone()),
            last_event_id: trace.events.last().map(|event| event.event_id.clone()),
            redaction_status: swarm_replay_redaction_status(trace),
            uncertainty_state: swarm_replay_uncertainty_state(trace),
        },
        replay: SwarmReplayPreviewReplaySummary {
            schema: SWARM_REPLAY_REPORT_SCHEMA,
            replayed_event_count: replay_report.replayed_event_count,
            final_logical_clock: replay_report.final_logical_clock,
            snapshot_count: u64::try_from(replay_report.snapshots.len()).unwrap_or(u64::MAX),
            diagnostic_count: u64::try_from(replay_report.diagnostics.len()).unwrap_or(u64::MAX),
            diagnostics: replay_report
                .diagnostics
                .iter()
                .take(8)
                .map(|diagnostic| SwarmReplayPreviewDiagnosticSummary {
                    code: diagnostic.code.clone(),
                    severity: diagnostic.severity.clone(),
                    event_id: diagnostic.event_id.clone(),
                    message: diagnostic.message.clone(),
                })
                .collect(),
            final_state: SwarmReplayPreviewStateSummary {
                bead_count: u64::try_from(replay_report.final_state.beads.len())
                    .unwrap_or(u64::MAX),
                agent_count: u64::try_from(replay_report.final_state.agents.len())
                    .unwrap_or(u64::MAX),
                active_reservation_count: u64::try_from(
                    replay_report
                        .final_state
                        .reservations
                        .values()
                        .filter(|reservation| reservation.active)
                        .count(),
                )
                .unwrap_or(u64::MAX),
                active_build_slot_count: u64::try_from(replay_report.final_state.build_slots.len())
                    .unwrap_or(u64::MAX),
                rch_job_count: u64::try_from(replay_report.final_state.rch_jobs.len())
                    .unwrap_or(u64::MAX),
                validation_gate_count: u64::try_from(
                    replay_report.final_state.validation_gates.len(),
                )
                .unwrap_or(u64::MAX),
                runpack_recommendation_count: u64::try_from(
                    replay_report.final_state.runpack_recommendations.len(),
                )
                .unwrap_or(u64::MAX),
                operator_handoff_count: u64::try_from(
                    replay_report.final_state.operator_handoffs.len(),
                )
                .unwrap_or(u64::MAX),
                reservation_conflict_count: replay_report
                    .final_state
                    .coordination
                    .reservation_conflict_count,
                agent_mail_available: replay_report.final_state.coordination.agent_mail_available,
                missing_agent_mail_evidence: replay_report
                    .final_state
                    .coordination
                    .missing_agent_mail_evidence,
                dirty_worktree: replay_report
                    .final_state
                    .worktree
                    .as_ref()
                    .map(|worktree| worktree.dirty),
            },
            resource_saturation_points: u64::try_from(
                replay_report
                    .resource_pressure_timeline
                    .iter()
                    .filter(|snapshot| !snapshot.saturation_reasons.is_empty())
                    .count(),
            )
            .unwrap_or(u64::MAX),
            first_saturation_reasons,
        },
        policies: SwarmReplayPreviewPolicySection {
            schema: SWARM_REPLAY_POLICY_REPORT_SCHEMA,
            requested_policy_ids: policy_report.policy_ids.clone(),
            evaluated_policy_ids: policy_report.policy_ids.clone(),
            decision_count: policy_report.decision_count,
            comparison_count: policy_report.comparison_count,
            distinct_action_count,
            score_spread,
            comparisons,
        },
        recommendation,
        output_paths,
        guards: SwarmReplayPreviewGuards {
            read_only_replay: true,
            no_live_mutation: true,
            no_network_required: true,
            output_artifacts_only: true,
            runpack_not_source_of_truth: true,
        },
    }
}

fn swarm_replay_redaction_status(trace: &SwarmReplayTrace) -> String {
    if trace.redaction_summary.raw_secret_bytes_emitted > 0 {
        "unsafe_raw_secret_bytes_emitted".to_string()
    } else if trace.redaction_summary.redacted_count > 0
        || trace.redaction_summary.sensitive_omitted_count > 0
    {
        "redacted".to_string()
    } else {
        "clean".to_string()
    }
}

fn swarm_replay_uncertainty_state(trace: &SwarmReplayTrace) -> String {
    if !trace.uncertainty_summary.malformed_sources.is_empty() {
        "malformed_sources".to_string()
    } else if !trace.uncertainty_summary.missing_sources.is_empty() {
        "missing_sources".to_string()
    } else if !trace.uncertainty_summary.suppressed_claims.is_empty() {
        "suppressed_claims".to_string()
    } else if !trace.uncertainty_summary.stale_sources.is_empty() {
        "stale_sources".to_string()
    } else if trace
        .uncertainty_summary
        .event_count_by_uncertainty
        .keys()
        .any(|state| state != "certain")
    {
        "uncertain_events".to_string()
    } else {
        "certain".to_string()
    }
}

fn summarize_swarm_replay_policy_comparison(
    comparison: &SwarmReplayPolicyComparison,
) -> SwarmReplayPreviewPolicySummary<'_> {
    SwarmReplayPreviewPolicySummary {
        policy_id: comparison.policy_id.as_str(),
        rank: comparison.rank,
        score: comparison.score,
        confidence: comparison.confidence.level.as_str(),
        confidence_score: comparison.confidence.score,
        throughput_actions: comparison.metrics.throughput_actions,
        validation_commands_deferred: comparison.metrics.validation_commands_deferred,
        local_fallback_risk: comparison.metrics.local_fallback_risk.as_str(),
        reservation_conflicts_avoided: comparison.metrics.reservation_conflicts_avoided,
        stale_work_reclaimed: comparison.metrics.stale_work_reclaimed,
        missing_data_claims: comparison
            .missing_data
            .iter()
            .map(|missing| missing.claim.as_str())
            .collect(),
        rationale: comparison
            .rationale
            .iter()
            .take(4)
            .map(String::as_str)
            .collect(),
    }
}

fn policy_score_spread(comparisons: &[SwarmReplayPolicyComparison]) -> Option<i64> {
    let min = comparisons
        .iter()
        .map(|comparison| comparison.score)
        .min()?;
    let max = comparisons
        .iter()
        .map(|comparison| comparison.score)
        .max()?;
    Some(max.saturating_sub(min))
}

fn selected_swarm_replay_policies(
    policy_names: &[String],
) -> Result<Vec<SwarmReplayBaselinePolicy>> {
    if policy_names.is_empty() {
        return Ok(default_swarm_replay_baseline_policies().to_vec());
    }

    let mut seen = BTreeSet::new();
    let mut policies = Vec::new();
    for raw in policy_names {
        let Some(value) = non_empty_string(raw) else {
            bail!("swarm-replay-preview requires non-empty --policy values");
        };
        let Some(policy) = parse_swarm_replay_policy(&value) else {
            bail!(
                "unsupported swarm-replay-preview policy {value}; valid policies: {}",
                swarm_replay_policy_help()
            );
        };
        if seen.insert(policy) {
            policies.push(policy);
        }
    }
    Ok(policies)
}

fn parse_swarm_replay_policy(value: &str) -> Option<SwarmReplayBaselinePolicy> {
    let normalized = value.trim().replace('-', "_");
    match normalized.as_str() {
        "conservative_manual" => Some(SwarmReplayBaselinePolicy::ConservativeManual),
        "existing_autopilot" => Some(SwarmReplayBaselinePolicy::ExistingAutopilot),
        "rch_fanout_limited" => Some(SwarmReplayBaselinePolicy::RchFanoutLimited),
        "stale_bead_reclaiming" => Some(SwarmReplayBaselinePolicy::StaleBeadReclaiming),
        "build_slot_protective" => Some(SwarmReplayBaselinePolicy::BuildSlotProtective),
        _ => None,
    }
}

fn swarm_replay_policy_help() -> String {
    default_swarm_replay_baseline_policies()
        .iter()
        .map(SwarmReplayPolicyAdapter::policy_id)
        .collect::<Vec<_>>()
        .join(", ")
}

fn swarm_replay_preview_generated_at(generated_at: Option<&str>) -> Result<String> {
    let Some(value) = generated_at.and_then(non_empty_string) else {
        return Ok(chrono::Utc::now().to_rfc3339());
    };
    if chrono::DateTime::parse_from_rfc3339(&value).is_err() {
        bail!("swarm-replay-preview requires --generated-at to be RFC3339: {value}");
    }
    Ok(value)
}

fn resolve_cli_path(cwd: &Path, raw: &str) -> PathBuf {
    let path = PathBuf::from(raw);
    if path.is_absolute() {
        path
    } else {
        cwd.join(path)
    }
}

fn write_swarm_replay_preview_output(path: &Path, content: &str, label: &str) -> Result<()> {
    if path.exists() {
        bail!("refusing to overwrite existing {label}: {}", path.display());
    }
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, content)?;
    Ok(())
}

fn render_swarm_replay_preview_text(report: &SwarmReplayPreviewReport<'_>) -> String {
    let mut output = String::new();
    let _ = writeln!(output, "Swarm Replay Preview");
    let _ = writeln!(output, "schema: {}", report.schema);
    let _ = writeln!(output, "trace: {}", report.trace.trace_id);
    let _ = writeln!(
        output,
        "events: {} replayed, {} snapshots",
        report.replay.replayed_event_count, report.replay.snapshot_count
    );
    let _ = writeln!(
        output,
        "sources: {} ({})",
        report.trace.source_count, report.trace.uncertainty_state
    );
    let _ = writeln!(
        output,
        "final_state: {} beads, {} agents, {} active reservations, {} reservation conflicts",
        report.replay.final_state.bead_count,
        report.replay.final_state.agent_count,
        report.replay.final_state.active_reservation_count,
        report.replay.final_state.reservation_conflict_count
    );
    let _ = writeln!(
        output,
        "policies: {} evaluated, {} decisions, {} distinct actions",
        report.policies.evaluated_policy_ids.len(),
        report.policies.decision_count,
        report.policies.distinct_action_count
    );
    if let Some(recommendation) = &report.recommendation {
        let _ = writeln!(
            output,
            "top_policy: {} rank {} score {} confidence {}",
            recommendation.policy_id,
            recommendation.rank,
            recommendation.score,
            recommendation.confidence
        );
        for reason in &recommendation.rationale {
            let _ = writeln!(output, "rationale: {reason}");
        }
    }
    if report.replay.diagnostic_count > 0 {
        let _ = writeln!(output, "diagnostics: {}", report.replay.diagnostic_count);
        for diagnostic in &report.replay.diagnostics {
            let _ = writeln!(
                output,
                "- {} {}: {}",
                diagnostic.severity, diagnostic.code, diagnostic.message
            );
        }
    } else {
        let _ = writeln!(output, "diagnostics: 0");
    }
    if report.replay.resource_saturation_points > 0 {
        let _ = writeln!(
            output,
            "resource_saturation_points: {}",
            report.replay.resource_saturation_points
        );
        for reason in &report.replay.first_saturation_reasons {
            let _ = writeln!(output, "saturation: {reason}");
        }
    }
    let _ = writeln!(
        output,
        "guards: read_only={} no_live_mutation={} no_network_required={} runpack_not_source_of_truth={}",
        report.guards.read_only_replay,
        report.guards.no_live_mutation,
        report.guards.no_network_required,
        report.guards.runpack_not_source_of_truth
    );
    output
}

#[derive(Debug, Serialize)]
struct ContextPreviewReport<'a> {
    schema: &'static str,
    generated_at_utc: String,
    command: ContextPreviewCommandProvenance,
    graph: ContextPreviewGraphSummary,
    request: &'a pi::semantic_workspace_graph::ContextBundleRequest,
    bundle: &'a pi::semantic_workspace_graph::SemanticContextBundle,
}

#[derive(Debug, Serialize)]
struct ContextPreviewCommandProvenance {
    invocation: &'static str,
    cwd: String,
    read_only: bool,
    provider_calls: u8,
    writes: u8,
}

#[derive(Debug, Serialize)]
struct ContextPreviewGraphSummary {
    root: String,
    nodes: usize,
    edges: usize,
    input_fingerprints: usize,
}

#[allow(clippy::too_many_arguments)]
fn handle_context_preview_blocking(
    cwd: &Path,
    format: &str,
    bead: Option<&str>,
    changed_paths: &[String],
    failing_command: Option<&str>,
    max_items: usize,
    max_bytes: u64,
    query: &[String],
) -> Result<()> {
    let query = non_empty_string(&query.join(" "));
    let bead_id = bead.and_then(non_empty_string);
    let failing_command = failing_command.and_then(non_empty_string);
    let changed_paths: Vec<String> = changed_paths
        .iter()
        .filter_map(|path| non_empty_string(path))
        .collect();

    if query.is_none() && bead_id.is_none() && changed_paths.is_empty() && failing_command.is_none()
    {
        bail!(
            "context-preview requires at least one context signal: query text, --bead, --changed-path, or --failing-command"
        );
    }

    let graph = pi::semantic_workspace_graph::SemanticWorkspaceGraphBuilder::new(cwd).build()?;
    let generated_at_utc = chrono::Utc::now().to_rfc3339();
    let request = pi::semantic_workspace_graph::ContextBundleRequest {
        query,
        bead_id,
        changed_paths,
        failing_command,
        workspace_id: Some(context_preview_workspace_id(cwd)),
        branch: context_preview_git_branch(cwd),
        session_id: None,
        generated_at_utc: Some(generated_at_utc.clone()),
        cache_ttl_seconds: 15 * 60,
        budget: pi::semantic_workspace_graph::ContextBundleBudget {
            max_items,
            max_bytes,
        },
    };
    let planner = pi::semantic_workspace_graph::SemanticContextBundlePlanner::new(&graph);
    let bundle = planner.plan(&request);
    let report = ContextPreviewReport {
        schema: "pi.context_bundle_preview.v1",
        generated_at_utc,
        command: ContextPreviewCommandProvenance {
            invocation: "pi context-preview",
            cwd: normalize_display_path(cwd),
            read_only: true,
            provider_calls: 0,
            writes: 0,
        },
        graph: ContextPreviewGraphSummary {
            root: graph.root.clone(),
            nodes: graph.nodes.len(),
            edges: graph.edges.len(),
            input_fingerprints: graph.input_fingerprints.len(),
        },
        request: &request,
        bundle: &bundle,
    };

    match format {
        "json" => {
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        "text" => print_context_preview_text(&report),
        other => bail!("unsupported context-preview format: {other}"),
    }

    Ok(())
}

fn non_empty_string(value: &str) -> Option<String> {
    let trimmed = value.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn context_preview_workspace_id(cwd: &Path) -> String {
    format!("workspace:{}", normalize_display_path(cwd))
}

fn context_preview_git_branch(cwd: &Path) -> Option<String> {
    let head_path = context_preview_git_head_path(cwd)?;
    let head = fs::read_to_string(head_path).ok()?;
    let head = head.trim();
    head.strip_prefix("ref: refs/heads/").map_or_else(
        || {
            head.get(..12.min(head.len()))
                .and_then(|short| non_empty_string(&format!("detached:{short}")))
        },
        non_empty_string,
    )
}

fn context_preview_git_head_path(cwd: &Path) -> Option<PathBuf> {
    let dot_git = cwd.join(".git");
    if dot_git.is_dir() {
        return Some(dot_git.join("HEAD"));
    }
    let git_file = fs::read_to_string(&dot_git).ok()?;
    let git_dir = git_file
        .trim()
        .strip_prefix("gitdir:")
        .map(str::trim)
        .filter(|value| !value.is_empty())?;
    let git_dir = PathBuf::from(git_dir);
    let git_dir = if git_dir.is_absolute() {
        git_dir
    } else {
        cwd.join(git_dir)
    };
    Some(git_dir.join("HEAD"))
}

fn print_context_preview_text(report: &ContextPreviewReport<'_>) {
    let bundle = report.bundle;
    println!("Context Bundle Preview");
    println!("schema: {}", report.schema);
    println!("read_only: true");
    println!("provider_calls: 0");
    println!("writes: 0");
    println!(
        "graph: {} nodes, {} edges, {} inputs",
        report.graph.nodes, report.graph.edges, report.graph.input_fingerprints
    );
    println!(
        "selected: {}  excluded: {}  stale_suppressions: {}",
        bundle.selected_items.len(),
        bundle.excluded_items.len(),
        bundle.stale_evidence_suppressions.len()
    );
    println!(
        "estimated: {} bytes / {} tokens",
        bundle.estimated_bytes, bundle.estimated_tokens
    );
    println!(
        "redaction: {:?}  selected_redacted={}  unsafe_suppressed={}",
        bundle.redaction_summary.overall_status,
        bundle.redaction_summary.selected_redacted_nodes,
        bundle.redaction_summary.suppressed_unsafe_nodes
    );
    println!(
        "cache: cacheable={} ttl_seconds={} expires_at={}",
        bundle.invalidation_policy.cacheable,
        bundle.invalidation_policy.cache_ttl_seconds,
        bundle
            .invalidation_policy
            .expires_at_utc
            .as_deref()
            .unwrap_or("(none)")
    );

    if !bundle.path_normalization.is_empty() {
        println!();
        println!("Changed Paths");
        for path in &bundle.path_normalization {
            let normalized = path.normalized_path.as_deref().unwrap_or("(rejected)");
            println!(
                "- {} -> {} [{}]",
                terminal_safe(&path.raw_path),
                terminal_safe(normalized),
                terminal_safe(&path.reason)
            );
        }
    }

    println!();
    println!("Selected Items");
    if bundle.selected_items.is_empty() {
        println!("- (none)");
    } else {
        for item in &bundle.selected_items {
            println!(
                "- {} {} score={} reason={}",
                terminal_safe(&item.source_path),
                terminal_safe(&item.title),
                item.score,
                terminal_safe(&item.reason)
            );
        }
    }

    println!();
    println!("Excluded Items");
    if bundle.excluded_items.is_empty() {
        println!("- (none)");
    } else {
        for item in bundle.excluded_items.iter().take(12) {
            println!(
                "- {} {} reason={}",
                terminal_safe(&item.source_path),
                terminal_safe(&item.title),
                terminal_safe(&item.reason)
            );
        }
        if bundle.excluded_items.len() > 12 {
            println!("- ... {} more", bundle.excluded_items.len() - 12);
        }
    }

    print_context_preview_stale_suppressions(&bundle.stale_evidence_suppressions);

    println!();
    println!("Suggested Validation Commands");
    if bundle.suggested_validation_commands.is_empty() {
        println!("- (none)");
    } else {
        for command in &bundle.suggested_validation_commands {
            println!("- {}", terminal_safe(command));
        }
    }
}

fn print_context_preview_stale_suppressions(
    suppressions: &[pi::semantic_workspace_graph::ContextBundleExclusion],
) {
    println!();
    println!("Stale Evidence Suppressions");
    if suppressions.is_empty() {
        println!("- (none)");
        return;
    }

    for item in suppressions {
        println!(
            "- {} {} reason={} freshness={}",
            terminal_safe(&item.source_path),
            terminal_safe(&item.title),
            terminal_safe(&item.reason),
            item.freshness_status
                .map_or_else(|| "unknown".to_string(), |status| format!("{status:?}"))
        );
    }
}

fn terminal_safe(value: &str) -> String {
    let mut output = String::with_capacity(value.len());
    for ch in value.chars() {
        if matches!(ch, '\n' | '\r' | '\t') {
            output.push(' ');
        } else if ch.is_control() {
            output.push('?');
        } else {
            output.push(ch);
        }
    }
    output
}

fn normalize_display_path(path: &Path) -> String {
    path.canonicalize()
        .unwrap_or_else(|_| path.to_path_buf())
        .display()
        .to_string()
}

fn spawn_session_index_maintenance() {
    const MAX_INDEX_AGE: Duration = Duration::from_mins(30);
    let index = SessionIndex::new();

    // Always spawn the background thread to handle cleanup, regardless of reindexing needs.
    // Cleanup can be slow if there are many temp files, so we don't want to block main.
    std::thread::spawn(move || {
        // Clean up old bash tool logs in background
        pi::tools::cleanup_temp_files();

        if index.should_reindex(MAX_INDEX_AGE)
            && let Err(err) = index.reindex_all()
        {
            eprintln!("Warning: failed to reindex session index: {err}");
        }
    });
}

const fn scope_from_flag(local: bool) -> PackageScope {
    if local {
        PackageScope::Project
    } else {
        PackageScope::User
    }
}

async fn handle_package_install(manager: &PackageManager, source: &str, local: bool) -> Result<()> {
    let scope = scope_from_flag(local);
    let resolved_source = manager.resolve_install_source_alias(source);
    let safety_index = load_extension_safety_index();
    print_install_safety_advisory(&resolved_source, safety_index.as_ref());
    manager.install(&resolved_source, scope).await?;
    manager.add_package_source(&resolved_source, scope).await?;
    if resolved_source.eq(source) {
        println!("Installed {source}");
    } else {
        println!("Installed {source} (resolved to {resolved_source})");
    }
    Ok(())
}

fn handle_package_install_blocking(
    manager: &PackageManager,
    source: &str,
    local: bool,
) -> Result<()> {
    let scope = scope_from_flag(local);
    let resolved_source = manager.resolve_install_source_alias(source);
    let safety_index = load_extension_safety_index();
    print_install_safety_advisory(&resolved_source, safety_index.as_ref());
    manager.install_blocking(&resolved_source, scope)?;
    manager.add_package_source_blocking(&resolved_source, scope)?;
    if resolved_source.eq(source) {
        println!("Installed {source}");
    } else {
        println!("Installed {source} (resolved to {resolved_source})");
    }
    Ok(())
}

async fn handle_package_remove(manager: &PackageManager, source: &str, local: bool) -> Result<()> {
    let scope = scope_from_flag(local);
    let resolved_source = manager.resolve_install_source_alias(source);
    manager.remove(&resolved_source, scope).await?;
    manager
        .remove_package_source(&resolved_source, scope)
        .await?;
    if resolved_source.eq(source) {
        println!("Removed {source}");
    } else {
        println!("Removed {source} (resolved to {resolved_source})");
    }
    Ok(())
}

fn handle_package_remove_blocking(
    manager: &PackageManager,
    source: &str,
    local: bool,
) -> Result<()> {
    let scope = scope_from_flag(local);
    let resolved_source = manager.resolve_install_source_alias(source);
    manager.remove_blocking(&resolved_source, scope)?;
    manager.remove_package_source_blocking(&resolved_source, scope)?;
    if resolved_source.eq(source) {
        println!("Removed {source}");
    } else {
        println!("Removed {source} (resolved to {resolved_source})");
    }
    Ok(())
}

async fn handle_package_update(manager: &PackageManager, source: Option<String>) -> Result<()> {
    let entries = manager.list_packages().await?;

    if let Some(source) = source {
        let source = source.trim();
        if source.is_empty() {
            bail!(pi::error::Error::validation(
                "Package source must be non-empty"
            ));
        }

        let resolved_source = manager.resolve_install_source_alias(source);
        let identity = manager.package_identity(&resolved_source);
        let mut matched = false;
        for entry in entries {
            if manager.package_identity(&entry.source).ne(&identity) {
                continue;
            }
            matched = true;
            manager.update_source(&entry.source, entry.scope).await?;
        }
        if !matched {
            bail!(pi::error::Error::validation(format!(
                "Package source not found: {source}"
            )));
        }
        if resolved_source.eq(source) {
            println!("Updated {source}");
        } else {
            println!("Updated {source} (resolved to {resolved_source})");
        }
        return Ok(());
    }

    let mut failed = 0;
    for entry in entries {
        if let Err(e) = manager.update_source(&entry.source, entry.scope).await {
            eprintln!("Failed to update {}: {}", entry.source, e);
            failed += 1;
        }
    }

    if failed > 0 {
        bail!("Failed to update {failed} packages");
    }
    println!("Updated packages");
    Ok(())
}

fn handle_package_update_blocking(manager: &PackageManager, source: Option<&str>) -> Result<()> {
    let entries = manager.list_packages_blocking()?;

    if let Some(source) = source {
        let source = source.trim();
        if source.is_empty() {
            bail!(pi::error::Error::validation(
                "Package source must be non-empty"
            ));
        }

        let resolved_source = manager.resolve_install_source_alias(source);
        let identity = manager.package_identity(&resolved_source);
        let mut matched = false;
        for entry in entries {
            if manager.package_identity(&entry.source).ne(&identity) {
                continue;
            }
            matched = true;
            manager.update_source_blocking(&entry.source, entry.scope)?;
        }
        if !matched {
            bail!(pi::error::Error::validation(format!(
                "Package source not found: {source}"
            )));
        }
        if resolved_source.eq(source) {
            println!("Updated {source}");
        } else {
            println!("Updated {source} (resolved to {resolved_source})");
        }
        return Ok(());
    }

    let mut failed = 0;
    for entry in entries {
        if let Err(e) = manager.update_source_blocking(&entry.source, entry.scope) {
            eprintln!("Failed to update {}: {}", entry.source, e);
            failed += 1;
        }
    }

    if failed > 0 {
        bail!("Failed to update {failed} packages");
    }
    println!("Updated packages");
    Ok(())
}

async fn handle_package_list(manager: &PackageManager) -> Result<()> {
    let entries = manager.list_packages().await?;
    let (user, project) = split_package_entries(entries);
    let safety_index = load_extension_safety_index();

    if user.is_empty() && project.is_empty() {
        println!("No packages installed.");
        return Ok(());
    }

    if !user.is_empty() {
        println!("User packages:");
        for entry in &user {
            print_package_entry(manager, entry, safety_index.as_ref()).await?;
        }
    }

    if !project.is_empty() {
        if !user.is_empty() {
            println!();
        }
        println!("Project packages:");
        for entry in &project {
            print_package_entry(manager, entry, safety_index.as_ref()).await?;
        }
    }

    Ok(())
}

fn handle_package_list_blocking(manager: &PackageManager) -> Result<()> {
    let entries = manager.list_packages_blocking()?;
    let safety_index = load_extension_safety_index();
    print_package_list_entries_blocking(manager, entries, |manager, entry| {
        print_package_entry_blocking(manager, entry, safety_index.as_ref())
    })
}

fn split_package_entries(entries: Vec<PackageEntry>) -> (Vec<PackageEntry>, Vec<PackageEntry>) {
    let mut user = Vec::new();
    let mut project = Vec::new();
    for entry in entries {
        match entry.scope {
            PackageScope::User => user.push(entry),
            PackageScope::Project | PackageScope::Temporary => project.push(entry),
        }
    }
    (user, project)
}

fn print_package_list_entries_blocking<F>(
    manager: &PackageManager,
    entries: Vec<PackageEntry>,
    mut print_entry: F,
) -> Result<()>
where
    F: FnMut(&PackageManager, &PackageEntry) -> Result<()>,
{
    let (user, project) = split_package_entries(entries);

    if user.is_empty() && project.is_empty() {
        println!("No packages installed.");
        return Ok(());
    }

    if !user.is_empty() {
        println!("User packages:");
        for entry in &user {
            print_entry(manager, entry)?;
        }
    }

    if !project.is_empty() {
        if !user.is_empty() {
            println!();
        }
        println!("Project packages:");
        for entry in &project {
            print_entry(manager, entry)?;
        }
    }

    Ok(())
}

/// `pi import --from-claude|--from-codex [PATH]` (bd-cv653.6.4): convert a
/// foreign session into a native continuable pi session and print the new
/// session path.
fn handle_import(from_claude: Option<&str>, from_codex: Option<&str>) -> Result<()> {
    let (path, source) = match (from_claude, from_codex) {
        (Some(path), None) => (path, "claude"),
        (None, Some(path)) => (path, "codex"),
        _ => {
            return Err(anyhow::anyhow!(
                "pi import requires exactly one of --from-claude <path> or --from-codex <path>"
            ));
        }
    };
    let outcome = match source {
        "claude" => pi::session_import::import_claude(std::path::Path::new(path), None)?,
        _ => pi::session_import::import_codex(std::path::Path::new(path), None)?,
    };
    for line in &outcome.report {
        println!("{line}");
    }
    println!(
        "{} session {} -> {}",
        if outcome.already_imported {
            "already imported:"
        } else {
            "imported:"
        },
        outcome.session_id,
        outcome.session_path
    );
    Ok(())
}

/// `pi token <text|@file>` (bd-cv653.7.1): count tokens against the active
/// counter, printing per-table counts so users can price a prompt before
/// sending it.
fn handle_token(input: &str) -> Result<()> {
    let text = if let Some(path) = input.strip_prefix('@') {
        std::fs::read_to_string(path).map_err(|e| anyhow::anyhow!("failed to read {path}: {e}"))?
    } else {
        input.to_string()
    };
    for (table, count) in pi::token_count::count_all_tables(&text) {
        println!("{}: {} tokens", table.as_str(), count);
    }
    Ok(())
}

/// `pi profile [--input folded] [--top N]` (bd-cv653.7.12.1): render the
/// newest (or given) folded profiler snapshot as a top-functions table.
fn handle_profile(input: Option<&Path>, top: usize) -> Result<()> {
    let path = if let Some(path) = input {
        path.to_path_buf()
    } else {
        let dir = pi::profiler::profiles_dir(&pi::config::Config::global_dir());
        let mut snapshots: Vec<PathBuf> = std::fs::read_dir(&dir)
            .map_err(|e| {
                anyhow::anyhow!(
                    "no profiles directory ({}): {e}; run with --profile first",
                    dir.display()
                )
            })?
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "folded"))
            .collect();
        snapshots.sort();
        snapshots
            .pop()
            .ok_or_else(|| anyhow::anyhow!("no folded snapshots under {}", dir.display()))?
    };
    let content = std::fs::read_to_string(&path)
        .map_err(|e| anyhow::anyhow!("failed to read {}: {e}", path.display()))?;
    let (grand, rows) = pi::profiler::top_from_folded(&content, top);
    println!("{}: {grand} samples total", path.display());
    println!("{:<6}  INCLUSIVE STACK", "SAMPLES");
    for (stack, count) in &rows {
        let tail = stack.rsplit(';').next().unwrap_or(stack);
        println!("{count:<6}  …{tail}");
    }
    Ok(())
}

/// `pi handoff [--to human|bead:<id>|agent:<thread_id>] [--out PATH] [--session ID]` (bd-cv653.3.17):
/// generates a structured handoff brief from a session.
async fn handle_handoff(
    cwd: &Path,
    to: &str,
    out: Option<PathBuf>,
    session_id_or_path: Option<&str>,
    print_stdout: bool,
) -> Result<()> {
    let target = pi::handoff::HandoffTarget::parse(to);
    let session = if let Some(spec) = session_id_or_path {
        let path = PathBuf::from(spec);
        if path.exists() {
            Session::open(&path.to_string_lossy()).await?
        } else {
            let index = pi::session_index::SessionIndex::new();
            let cwd_str = cwd.display().to_string();
            let sessions = index.discover_sessions(&cwd_str);
            if let Some(matching) = sessions.iter().find(|s| s.id == spec) {
                Session::open(&matching.path).await?
            } else {
                bail!("Session '{spec}' not found in index for {}", cwd.display());
            }
        }
    } else {
        let index = pi::session_index::SessionIndex::new();
        let cwd_str = cwd.display().to_string();
        let sessions = index.discover_sessions(&cwd_str);
        if let Some(latest) = sessions.first() {
            Session::open(&latest.path).await?
        } else {
            bail!("No active or previous sessions found in {}", cwd.display());
        }
    };

    let doc = pi::handoff::HandoffGenerator::generate_from_session(&session);
    let report = pi::handoff::HandoffGenerator::deliver(&doc, &target, out.as_deref())?;

    if print_stdout || (out.is_none() && matches!(target, pi::handoff::HandoffTarget::Human)) {
        println!("{}", doc.to_markdown());
    }

    println!("{}", report.status);
    Ok(())
}

/// `pi stats [--since TS] [--until TS] [--project NAME] [--provider P]
/// [--model M] [--format text|json|markdown]` (bd-cv653.7.7): aggregate
/// local session usage. All data stays local — no network.
fn handle_stats(
    since: Option<String>,
    until: Option<String>,
    project: Option<&str>,
    provider: Option<String>,
    model: Option<String>,
    format: &str,
) -> Result<()> {
    // Test/e2e seam (bd-cv653.7.7): lanes point this at a synthetic corpus.
    let sessions_dir = std::env::var("PI_STATS_SESSIONS_DIR")
        .map_or_else(|_| pi::config::Config::sessions_dir(), PathBuf::from);
    let files = pi::stats::collect_session_files(&sessions_dir, project);
    let filter = pi::stats::StatsFilter {
        since,
        until,
        provider,
        model,
    };
    let report = pi::stats::aggregate(&files, &filter);
    let rendered = match format {
        "json" => serde_json::to_string_pretty(&report)
            .map_err(|e| anyhow::anyhow!("stats serialization failed: {e}"))?,
        "markdown" | "md" => pi::stats::render_markdown(&report),
        _ => pi::stats::render_text(&report),
    };
    println!("{rendered}");
    Ok(())
}

/// `pi rules list|add|remove|test|export|import` (bd-cv653.3.4):
/// user-facing stream rules manager.
fn handle_rules(cwd: &Path, command: &cli::RulesCommands) -> Result<()> {
    let mut store = pi::stream_rules::StreamRuleStore::load_for_project(cwd)?;

    match command {
        cli::RulesCommands::List { global } => {
            let rules = if *global {
                store.list_all_rules()
            } else {
                store.list_project_rules().to_vec()
            };

            if rules.is_empty() {
                println!("No stream rules configured.");
            } else {
                println!("Stream Rules ({}):", rules.len());
                for r in &rules {
                    let status = if r.enabled { "enabled" } else { "disabled" };
                    println!("  • {} [{status}] (pattern: /{}/)", r.id, r.pattern);
                    println!("    Name: {}", r.name);
                    println!("    Directive: {}", r.body);
                    if let Some(cd) = r.cooldown_turns {
                        println!("    Cooldown: {cd} turns");
                    }
                }
            }
        }
        cli::RulesCommands::Add {
            id,
            name,
            pattern,
            body,
            global,
            cooldown,
        } => {
            let rule = pi::stream_rules::StreamRule {
                id: id.clone(),
                name: name.clone(),
                pattern: pattern.clone(),
                body: body.clone(),
                enabled: true,
                created_from: None,
                cooldown_turns: *cooldown,
            };
            store.add_rule(rule, *global)?;
            let scope = if *global { "global" } else { "project" };
            println!("Added stream rule '{id}' ({scope}).");
        }
        cli::RulesCommands::Remove { id } => {
            if store.remove_rule(id)? {
                println!("Removed stream rule '{id}'.");
            } else {
                println!("Stream rule '{id}' not found.");
            }
        }
        cli::RulesCommands::Test { pattern, sample } => match store.test_pattern(pattern, sample) {
            Ok(Some(matched)) => {
                println!("Match found: \"{matched}\"");
            }
            Ok(None) => {
                println!("No match.");
            }
            Err(e) => {
                eprintln!("Error testing pattern: {e}");
            }
        },
        cli::RulesCommands::Export => {
            let json = store.export_json()?;
            println!("{json}");
        }
        cli::RulesCommands::Import { path, global } => {
            let json_content = if path == "-" {
                std::io::read_to_string(std::io::stdin())?
            } else {
                fs::read_to_string(path)?
            };
            let count = store.import_json(&json_content, *global)?;
            let scope = if *global { "global" } else { "project" };
            println!("Imported {count} stream rules ({scope}).");
        }
    }
    Ok(())
}

/// `pi grievances list|add|forge-rule` (bd-cv653.3.4):
/// user complaints ledger and candidate rule generator.
fn handle_grievances(cwd: &Path, command: &cli::GrievancesCommands) -> Result<()> {
    match command {
        cli::GrievancesCommands::List => {
            let grievances = pi::stream_rules::GrievancesLedger::list_grievances(cwd)?;
            if grievances.is_empty() {
                println!("No grievances recorded in .pi/grievances.jsonl.");
            } else {
                println!("Project Grievances ({}):", grievances.len());
                for g in &grievances {
                    let status = if g.resolved { "resolved" } else { "open" };
                    println!("  • {} [{status}] ({})", g.id, g.timestamp);
                    println!("    Complaint: {}", g.complaint);
                    if let Some(ref rid) = g.suggested_rule_id {
                        println!("    Suggested Rule: {rid}");
                    }
                }
            }
        }
        cli::GrievancesCommands::Add { complaint } => {
            let g = pi::stream_rules::GrievancesLedger::record_complaint(cwd, complaint, None)?;
            println!("Recorded grievance {} in .pi/grievances.jsonl", g.id);
        }
        cli::GrievancesCommands::ForgeRule { id } => {
            let grievances = pi::stream_rules::GrievancesLedger::list_grievances(cwd)?;
            let Some(target) = grievances.iter().find(|g| &g.id == id) else {
                bail!("Grievance '{id}' not found in .pi/grievances.jsonl");
            };
            let candidate = pi::stream_rules::GrievancesLedger::forge_candidate_rule(target);
            println!("Candidate Stream Rule forged from grievance {}:", target.id);
            println!("  ID: {}", candidate.id);
            println!("  Name: {}", candidate.name);
            println!("  Pattern: {}", candidate.pattern);
            println!("  Body: {}", candidate.body);

            let mut store = pi::stream_rules::StreamRuleStore::load_for_project(cwd)?;
            store.add_rule(candidate, false)?;
            println!("Saved candidate rule to project .pi/stream-rules.json");
        }
    }
    Ok(())
}

/// `pi commit [-n|--dry-run] [--include-lockfiles] [-a|--all] [-b|--bead <id>]` (bd-cv653.3.14):
/// creates dependency-ordered atomic commits from working tree changes.
fn handle_commit(
    cwd: &Path,
    dry_run: bool,
    include_lockfiles: bool,
    stage_all: bool,
    bead_ref: Option<&str>,
    custom_msg: Option<&str>,
) -> Result<()> {
    // 1. If --all specified, stage untracked files
    if stage_all {
        let mut add_cmd = std::process::Command::new("git");
        add_cmd
            .env_remove("OSC7577_TOKEN")
            .arg("add")
            .arg("-A")
            .current_dir(cwd);
        let _ = add_cmd.status();
    }

    // 2. Query git status --porcelain
    let status_out = std::process::Command::new("git")
        .env_remove("OSC7577_TOKEN")
        .arg("status")
        .arg("--porcelain")
        .current_dir(cwd)
        .output()
        .map_err(|e| {
            pi::error::Error::Io(Box::new(std::io::Error::other(format!(
                "Failed to run git status: {e}"
            ))))
        })?;

    if !status_out.status.success() {
        bail!("Failed to get working tree status in {}", cwd.display());
    }

    let status_str = String::from_utf8_lossy(&status_out.stdout);
    let mut changed_files = Vec::new();
    for line in status_str.lines() {
        // Porcelain v1 is fixed-width: `XY<space><path>`. Trimming first
        // would eat the leading space of an unstaged-only entry (" M path")
        // and shift the slice into the path itself.
        if line.len() > 3 {
            let file_path = &line[3..].trim();
            // Handle renames: R  orig -> new
            let actual_path = if let Some((_, new_p)) = file_path.split_once(" -> ") {
                new_p.trim()
            } else {
                file_path
            };
            changed_files.push(actual_path.to_string());
        }
    }

    if changed_files.is_empty() {
        println!("Nothing to commit, working tree clean.");
        return Ok(());
    }

    // 3. Check for conflict markers in changed files
    for file in &changed_files {
        let p = cwd.join(file);
        if p.is_file()
            && let Ok(content) = fs::read_to_string(&p)
        {
            pi::commit_split::ConflictScanner::check_content(&content, file)?;
        }
    }

    // 4. Query git diff (staged + unstaged)
    let diff_out = std::process::Command::new("git")
        .env_remove("OSC7577_TOKEN")
        .arg("diff")
        .arg("HEAD")
        .current_dir(cwd)
        .output()
        .map_err(|e| {
            pi::error::Error::Io(Box::new(std::io::Error::other(format!(
                "Failed to run git diff: {e}"
            ))))
        })?;

    let diff_str = String::from_utf8_lossy(&diff_out.stdout);
    let hunks = pi::commit_split::DiffParser::parse_unified_diff(&diff_str).unwrap_or_default();

    // 5. Plan commits
    let options = pi::commit_split::CommitOptions {
        dry_run,
        include_lockfiles,
        all_untracked: stage_all,
        bead_reference: bead_ref.map(ToString::to_string),
        custom_prefix: custom_msg.map(ToString::to_string),
    };

    let plan = pi::commit_split::CommitPlanner::plan(&hunks, &changed_files, &options)?;

    if plan.units.is_empty() {
        println!("No eligible files to commit (check --include-lockfiles if lockfiles only).");
        return Ok(());
    }

    println!("Planned Atomic Commits ({}):", plan.units.len());
    for (idx, unit) in plan.units.iter().enumerate() {
        let msg = unit.formatted_message(options.bead_reference.as_deref());
        println!("  {}. [{:?}] {}", idx + 1, unit.category, msg);
        for f in &unit.files {
            println!("     - {f}");
        }
    }

    if dry_run {
        println!("\n[DRY RUN] No commits created.");
        return Ok(());
    }

    // 6. Execute commits
    let results = pi::commit_split::CommitExecutor::execute(cwd, &plan, &options)?;
    let successful = results.iter().filter(|r| r.success).count();
    println!(
        "\nSuccessfully created {successful}/{} atomic commits.",
        plan.units.len()
    );
    for res in results {
        if res.success {
            let sha = res.commit_sha.as_deref().unwrap_or("unknown");
            println!("  ✓ [{sha}] {}", res.message);
        } else if let Some(ref err) = res.error {
            eprintln!("  ✗ Failed on unit {}: {err}", res.unit_id);
        }
    }

    Ok(())
}

/// `pi self-update [--version vX.Y.Z] [--check]` (bd-cv653.7.10): verified in-place
/// binary upgrades with package manager detection and fail-closed SHA-256 verification.
async fn handle_self_update(version: Option<&str>, check: bool) -> Result<()> {
    let updater = pi::self_update::SelfUpdater::new();
    let options = pi::self_update::SelfUpdateOptions {
        version: version.map(ToString::to_string),
        check,
        custom_manifest_url: None,
        custom_download_base: None,
    };

    let status = updater.run(&options).await?;
    match status {
        pi::self_update::SelfUpdateStatus::AlreadyUpToDate { current_version } => {
            println!("Pi is already up to date (v{current_version}).");
        }
        pi::self_update::SelfUpdateStatus::CheckResult {
            current_version,
            latest_version,
            is_newer,
            manager,
        } => {
            println!("Current version : v{current_version}");
            println!("Latest release  : v{latest_version}");
            if is_newer {
                println!("An update is available (v{current_version} -> v{latest_version}).");
                if manager == pi::self_update::PackageManager::Manual {
                    println!("Run `pi self-update` to perform an in-place upgrade.");
                } else if let Some(cmd) = manager.upgrade_command() {
                    println!("Pi is installed via package manager. Run `{cmd}` to update.");
                }
            } else {
                println!("You are on the latest version.");
            }
        }
        pi::self_update::SelfUpdateStatus::ManagedExternally {
            manager: _,
            upgrade_command,
        } => {
            println!("Pi is installed via a package manager.");
            println!("Please update via: {upgrade_command}");
        }
        pi::self_update::SelfUpdateStatus::Updated {
            previous_version,
            new_version,
            backup_path,
        } => {
            println!("Successfully updated Pi from v{previous_version} to v{new_version}!");
            println!(
                "Backup of previous binary saved at: {}",
                backup_path.display()
            );
        }
    }

    Ok(())
}

/// `pi review [CHECKOUT] [TARGET] [FOCUS]`: prioritized code review with ship verdict.
#[allow(clippy::too_many_arguments)]
async fn handle_review(
    cwd: &Path,
    target: &[String],
    focus: Option<&str>,
    fail_on: Option<&str>,
    format: &str,
    confidence_threshold: f64,
    max_findings: usize,
    out: Option<PathBuf>,
    offline: bool,
    project_trusted: bool,
    cli: &mut cli::Cli,
) -> Result<()> {
    let mut request = pi::review::ReviewRequest::parse(cwd, target)?;
    if let Some(focus) = focus {
        request.append_focus(focus)?;
    }
    // An unparseable --fail-on must not silently disable the gate (CI would
    // pass with P0 findings present).
    let fail_severity = match fail_on {
        None => None,
        Some(raw) => Some(pi::review::ReviewSeverity::parse(raw).ok_or_else(|| {
            pi::error::Error::Validation(format!(
                "Invalid --fail-on value '{raw}'. Expected one of: P0, P1, P2, P3."
            ))
        })?),
    };
    let options = pi::review::ReviewOptions {
        target: request.target,
        focus: request.focus,
        fail_on: fail_severity,
        confidence_threshold,
        format: format.to_string(),
        max_findings,
        out_file: out,
    };
    options.validate()?;

    let report = if offline {
        pi::review::CodeReviewer::review(&request.cwd, &options)?
    } else {
        // Keep the invoking project's model, trust and privacy policy. Selecting
        // another checkout authorizes a diff read, not its Pi configuration.
        let client = review_model_client(cli, cwd, project_trusted).await?;
        client.review(&request.cwd, &options, None).await?
    };

    match format {
        "json" => {
            println!("{}", report.format_json()?);
        }
        "markdown" => {
            println!("{}", report.format_markdown());
        }
        _ => {
            println!("{}", report.format_text());
        }
    }

    if let Some(threshold_sev) = fail_severity
        && report.failing_findings > 0
    {
        return Err(anyhow::anyhow!(
            "Review failed: findings met or exceeded severity threshold {threshold_sev}"
        ));
    }

    Ok(())
}

/// Reuse the normal headless model/credential resolver without constructing a
/// second agent, loading tools/extensions, or creating a durable conversation.
async fn review_model_client(
    cli: &mut cli::Cli,
    cwd: &Path,
    project_trusted: bool,
) -> Result<pi::review::ModelReviewer> {
    let global = Config::global_dir();
    let config_path = Config::config_path_override_from_env(cwd);
    let config = Config::load_with_roots_and_project_trust(
        config_path.as_deref(),
        &global,
        cwd,
        project_trusted,
    )?;
    for warning in pi::http::proxy::configure(config.http.as_ref()) {
        tracing::warn!("{warning}");
    }
    if cli.request_timeout.is_none()
        && let Some(seconds) = config.request_timeout_secs
    {
        pi::http::client::set_request_timeout_override(seconds);
    }
    let mut auth = AuthStorage::load_async(Config::auth_path()).await?;
    let refresh = if startup_oauth_refresh_required(cli) {
        auth.refresh_expired_oauth_tokens_report().await
    } else {
        pi::auth::OAuthRefreshReport::default()
    };
    let models_path = default_models_path(&global);
    let mut registry = ModelRegistry::load(&auth, Some(models_path.clone()));
    if let Some(error) = registry.error() {
        return Err(anyhow::anyhow!("Cannot load review model catalog: {error}"));
    }
    let scope = config
        .model_scope_overrides
        .as_deref()
        .and_then(|overrides| pi::failover::best_scope_override(overrides, cwd));
    let patterns = cli
        .models
        .as_deref()
        .map(pi::app::parse_models_arg)
        .or_else(|| scope.and_then(|scope| scope.enabled_models.clone()))
        .unwrap_or_else(|| config.enabled_models.clone().unwrap_or_default());
    validate_startup_api_key_scope(cli, &patterns)?;
    let session = Session::in_memory();
    let (selection, key) = resolve_selection_with_auth(
        cli,
        &config,
        &session,
        cwd,
        &mut registry,
        &patterns,
        &mut auth,
        &models_path,
        false,
        &[],
        &[],
    )
    .await?
    .ok_or_else(|| anyhow::anyhow!("No review model selected"))?;
    validate_startup_oauth_refresh(
        cli,
        &refresh,
        &selection.model_entry.model.provider,
        &[],
        false,
    )?;
    if let Some(warning) = &selection.fallback_message {
        eprintln!("{warning}");
    }
    let provider =
        pi::providers::create_provider_with_auth(&selection.model_entry, None, Some(&auth))?;
    let provider = match pi::cost::resolve_budget(
        &session,
        config.session.as_ref(),
        cli.warn_cost,
        cli.max_cost,
        None,
    )? {
        Some(budget) => pi::provider::guard_with_cost_budget(provider, budget),
        None => provider,
    };
    let stream_options = pi::app::build_stream_options(&config, key, &selection, &session);
    Ok(pi::review::ModelReviewer::new(
        provider,
        stream_options,
        config.secrets.as_ref(),
    ))
}

/// `pi gc` (bd-cv653.7.11): retention-policy pruning for sessions, artifacts, and caches.
// The bools mirror independent `pi gc` CLI flags one-to-one.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
fn handle_gc(
    older_than: &str,
    keep_last: usize,
    caches: bool,
    dry_run: bool,
    yes: bool,
    empty_trash: bool,
    restore: Option<&str>,
    format: &str,
) -> Result<()> {
    let days = pi::gc::parse_retention_days(older_than).ok_or_else(|| {
        pi::error::Error::Validation(format!(
            "Invalid retention window format '{older_than}'. Expected e.g. 30d, 7d, 24h, 14."
        ))
    })?;

    // Restore is inherently non-destructive, so it always runs live.
    // --empty-trash is the ONE permanently destructive gc action: it must
    // honor an explicit --dry-run and still requires --yes to go live.
    let effective_dry_run = if restore.is_some() {
        false
    } else {
        dry_run || !yes
    };

    let options = pi::gc::GcOptions {
        older_than_days: days,
        keep_last,
        prune_caches: caches,
        dry_run: effective_dry_run,
        empty_trash,
        restore_target: restore.map(ToString::to_string),
        custom_sessions_dir: None,
        custom_trash_dir: None,
        custom_ledger_path: None,
    };

    let result = pi::gc::GarbageCollector::run(&options)?;

    match format {
        "json" => {
            println!("{}", result.format_json()?);
        }
        _ => {
            if effective_dry_run {
                println!("{}", result.plan.format_text());
                println!("Pass `--yes` / `-y` to apply these pruning actions.");
            } else {
                println!("{}", result.format_text());
            }
        }
    }

    Ok(())
}

/// `pi worktree list|clean` (bd-cv653.5.2): the user-facing worktree
/// manager. Shares the reaper with the subagent isolation machinery so
/// policy can't drift.
fn handle_worktree(cwd: &std::path::Path, action: &str, older_than_days: u64) -> Result<()> {
    match action {
        "list" => {
            let mine = pi::worktree_iso::list_mine(cwd)?;
            if mine.is_empty() {
                println!("No pi-iso agent worktrees under {}", cwd.display());
            } else {
                for info in &mine {
                    let age_hours = info.age_ms / 3_600_000;
                    println!("{} (branch {}, age {}h)", info.path, info.branch, age_hours);
                }
            }
        }
        "clean" => {
            let reaped = pi::worktree_iso::reap_stale(
                cwd,
                std::time::Duration::from_secs(older_than_days.saturating_mul(86_400)),
            )?;
            if reaped.is_empty() {
                println!("No stale pi-iso worktrees to reap.");
            } else {
                for path in &reaped {
                    println!("reaped {path}");
                }
            }
        }
        other => {
            return Err(anyhow::anyhow!(
                "Unknown worktree action '{other}'; expected list or clean"
            ));
        }
    }
    Ok(())
}

async fn handle_update_index() -> Result<()> {
    let store = ExtensionIndexStore::default_store();
    let client = pi::http::client::Client::new();
    let (_, stats) = store.refresh_best_effort(&client).await?;

    if !stats.refreshed {
        println!(
            "Extension index refresh skipped: remote sources unavailable; using existing seed/cache."
        );
        return Ok(());
    }

    println!(
        "Extension index refreshed: {} merged entries (npm: {}, github: {}) at {}",
        stats.merged_entries,
        stats.npm_entries,
        stats.github_entries,
        store.path().display()
    );
    Ok(())
}

async fn handle_search(query: &str, tag: Option<&str>, sort: &str, limit: usize) -> Result<()> {
    let store = ExtensionIndexStore::default_store();

    // Load cached index; auto-refresh only if a cache file exists but is stale.
    // If no cache exists, use the built-in seed index without a network call.
    let mut index = store.load_or_seed()?;
    let has_cache = store.path().exists();
    if has_cache && index.is_stale(chrono::Utc::now(), DEFAULT_INDEX_MAX_AGE) {
        println!("Refreshing extension index...");
        let client = pi::http::client::Client::new();
        match store.refresh_best_effort(&client).await {
            Ok((refreshed, _)) => index = refreshed,
            Err(_) => {
                println!(
                    "Warning: Could not refresh index (network unavailable). Using cached results."
                );
            }
        }
    }

    render_search_results(&index, query, tag, sort, limit);
    Ok(())
}

fn handle_search_blocking(
    query: &str,
    tag: Option<&str>,
    sort: &str,
    limit: usize,
) -> Result<bool> {
    let store = ExtensionIndexStore::default_store();
    let index = store.load_or_seed()?;

    // Preserve refresh semantics: if cache is stale, fall back to async path so we can
    // attempt network refresh before searching.
    let has_cache = store.path().exists();
    if has_cache && index.is_stale(chrono::Utc::now(), DEFAULT_INDEX_MAX_AGE) {
        return Ok(false);
    }

    render_search_results(&index, query, tag, sort, limit);
    Ok(true)
}

fn render_search_results(
    index: &pi::extension_index::ExtensionIndex,
    query: &str,
    tag: Option<&str>,
    sort: &str,
    limit: usize,
) {
    let hits = collect_search_hits(index, tag, sort, limit, query);
    if hits.is_empty() {
        println!("No extensions found for \"{query}\".");
        return;
    }

    print_search_results(&hits, index);
}

fn collect_search_hits(
    index: &pi::extension_index::ExtensionIndex,
    tag: Option<&str>,
    sort: &str,
    limit: usize,
    query: &str,
) -> Vec<pi::extension_index::ExtensionSearchHit> {
    if limit.eq(&0) {
        return Vec::new();
    }

    let mut hits = index.search(query, index.entries.len());

    // Filter by tag if requested
    if let Some(tag_filter) = tag {
        let tag_lower = tag_filter.to_ascii_lowercase();
        hits.retain(|hit| {
            hit.entry
                .tags
                .iter()
                .any(|t| t.to_ascii_lowercase().eq(&tag_lower))
        });
    }

    // Sort by name if requested (relevance is the default from search())
    if sort.eq("name") {
        hits.sort_by(|a, b| {
            a.entry
                .name
                .to_ascii_lowercase()
                .cmp(&b.entry.name.to_ascii_lowercase())
        });
    }

    hits.truncate(limit);
    hits
}

fn truncate_chars(value: &str, max_chars: usize) -> String {
    if value.chars().count() <= max_chars {
        return value.to_string();
    }
    let keep = max_chars.saturating_sub(3);
    let truncated = value.chars().take(keep).collect::<String>();
    format!("{truncated}...")
}

#[allow(clippy::uninlined_format_args)]
fn print_search_results(hits: &[pi::extension_index::ExtensionSearchHit], index: &ExtensionIndex) {
    // Column widths
    let name_w = hits
        .iter()
        .map(|h| h.entry.name.len())
        .max()
        .unwrap_or(0)
        .max(4); // "Name"
    let desc_w = hits
        .iter()
        .map(|h| h.entry.description.as_deref().unwrap_or("").len().min(50))
        .max()
        .unwrap_or(0)
        .max(11); // "Description"
    let tags_w = hits
        .iter()
        .map(|h| h.entry.tags.join(", ").len().min(30))
        .max()
        .unwrap_or(0)
        .max(4); // "Tags"
    let source_w = 6; // "Source"
    let safety_w = hits
        .iter()
        .map(|h| {
            ExtensionSafetyProvenance::from_index_entry(&h.entry, index, DEFAULT_INDEX_MAX_AGE)
                .compact_label()
                .len()
                .min(44)
        })
        .max()
        .unwrap_or(0)
        .max(6); // "Safety"

    // Header
    println!(
        "  {:<name_w$}  {:<desc_w$}  {:<tags_w$}  {:<source_w$}  {:<safety_w$}",
        "Name", "Description", "Tags", "Source", "Safety"
    );
    println!(
        "  {:<name_w$}  {:<desc_w$}  {:<tags_w$}  {:<source_w$}  {:<safety_w$}",
        "-".repeat(name_w),
        "-".repeat(desc_w),
        "-".repeat(tags_w),
        "-".repeat(source_w),
        "-".repeat(safety_w)
    );

    // Rows
    for hit in hits {
        let desc = hit.entry.description.as_deref().unwrap_or("");
        let desc_truncated = if desc.chars().count() > 50 {
            let truncated: String = desc.chars().take(47).collect();
            format!("{truncated}...")
        } else {
            desc.to_string()
        };
        let tags_joined = hit.entry.tags.join(", ");
        let tags_truncated = if tags_joined.chars().count() > 30 {
            let truncated: String = tags_joined.chars().take(27).collect();
            format!("{truncated}...")
        } else {
            tags_joined
        };
        let source_label = match &hit.entry.source {
            Some(pi::extension_index::ExtensionIndexSource::Npm { .. }) => "npm",
            Some(pi::extension_index::ExtensionIndexSource::Git { .. }) => "git",
            Some(pi::extension_index::ExtensionIndexSource::Url { .. }) => "url",
            None => "-",
        };
        let safety =
            ExtensionSafetyProvenance::from_index_entry(&hit.entry, index, DEFAULT_INDEX_MAX_AGE)
                .compact_label();
        let safety_truncated = truncate_chars(&safety, 44);
        println!(
            "  {:<name_w$}  {:<desc_w$}  {:<tags_w$}  {:<source_w$}  {:<safety_w$}",
            hit.entry.name, desc_truncated, tags_truncated, source_label, safety_truncated
        );
    }

    let count = hits.len();
    let noun = if count.eq(&1) {
        "extension"
    } else {
        "extensions"
    };
    println!("\n  {count} {noun} found. Install with: pi install <name>");
}

fn handle_info_blocking(name: &str) -> Result<()> {
    let index = ExtensionIndexStore::default_store().load_or_seed()?;
    match find_index_entry_by_name_or_id(&index, name) {
        ExtensionInfoLookup::Found(entry) => print_extension_info(entry, &index),
        ExtensionInfoLookup::Ambiguous => {
            println!("Extension query \"{name}\" is ambiguous.");
            println!("Try: pi search {name}");
        }
        ExtensionInfoLookup::NotFound => {
            println!("Extension \"{name}\" not found.");
            println!("Try: pi search {name}");
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
enum ExtensionInfoLookup<'a> {
    Found(&'a pi::extension_index::ExtensionIndexEntry),
    NotFound,
    Ambiguous,
}

fn find_index_entry_by_name_or_id<'a>(
    index: &'a pi::extension_index::ExtensionIndex,
    name: &str,
) -> ExtensionInfoLookup<'a> {
    // Look up by exact id, name, or fuzzy match when there is a single best hit.
    if let Some(entry) = index
        .entries
        .iter()
        .find(|e| e.id.eq_ignore_ascii_case(name) || e.name.eq_ignore_ascii_case(name))
    {
        return ExtensionInfoLookup::Found(entry);
    }

    let hits = index.search(name, 2);
    let Some(best_hit) = hits.first() else {
        return ExtensionInfoLookup::NotFound;
    };

    if hits
        .get(1)
        .is_some_and(|next_hit| next_hit.score.eq(&best_hit.score))
    {
        return ExtensionInfoLookup::Ambiguous;
    }

    index
        .entries
        .iter()
        .find(|entry| entry.id.eq(&best_hit.entry.id))
        .map_or(ExtensionInfoLookup::NotFound, ExtensionInfoLookup::Found)
}

fn print_extension_info(entry: &ExtensionIndexEntry, index: &ExtensionIndex) {
    let width = 60;
    let bar = "─".repeat(width);

    // Header
    println!("  ┌{bar}┐");
    let title = &entry.name;
    let padding = width.saturating_sub(title.len() + 1);
    println!("  │ {title}{:padding$}│", "");

    // ID (if different from name)
    if entry.id.ne(&entry.name) {
        let id_line = format!("id: {}", entry.id);
        let padding = width.saturating_sub(id_line.len() + 1);
        println!("  │ {id_line}{:padding$}│", "");
    }

    // Description
    if let Some(desc) = &entry.description {
        println!("  │{:width$}│", "");
        for line in wrap_text(desc, width - 2) {
            let padding = width.saturating_sub(line.len() + 1);
            println!("  │ {line}{:padding$}│", "");
        }
    }

    // Separator
    println!("  ├{bar}┤");

    // Tags
    if !entry.tags.is_empty() {
        let tags_line = format!("Tags: {}", entry.tags.join(", "));
        let padding = width.saturating_sub(tags_line.len() + 1);
        println!("  │ {tags_line}{:padding$}│", "");
    }

    // License
    if let Some(license) = &entry.license {
        let lic_line = format!("License: {license}");
        let padding = width.saturating_sub(lic_line.len() + 1);
        println!("  │ {lic_line}{:padding$}│", "");
    }

    // Source
    if let Some(source) = &entry.source {
        let source_line = match source {
            pi::extension_index::ExtensionIndexSource::Npm {
                package, version, ..
            } => {
                let ver = version.as_deref().unwrap_or("latest");
                format!("Source: npm:{package}@{ver}")
            }
            pi::extension_index::ExtensionIndexSource::Git { repo, path, .. } => {
                let suffix = path.as_deref().map_or(String::new(), |p| format!(" ({p})"));
                format!("Source: git:{repo}{suffix}")
            }
            pi::extension_index::ExtensionIndexSource::Url { url } => {
                format!("Source: {url}")
            }
        };
        for line in wrap_text(&source_line, width - 2) {
            let padding = width.saturating_sub(line.len() + 1);
            println!("  │ {line}{:padding$}│", "");
        }
    }

    // Safety provenance
    let safety = ExtensionSafetyProvenance::from_index_entry(entry, index, DEFAULT_INDEX_MAX_AGE);
    println!("  ├{bar}┤");
    for line in extension_safety_lines(&safety) {
        let padding = width.saturating_sub(line.len() + 1);
        println!("  │ {line}{:padding$}│", "");
    }

    // Install command
    println!("  ├{bar}┤");
    if let Some(install_source) = &entry.install_source {
        let install_line = format!("Install: pi install {install_source}");
        for line in wrap_text(&install_line, width - 2) {
            let padding = width.saturating_sub(line.len() + 1);
            println!("  │ {line}{:padding$}│", "");
        }
    } else {
        let hint = "Install source not available";
        let padding = width.saturating_sub(hint.len() + 1);
        println!("  │ {hint}{:padding$}│", "");
    }

    println!("  └{bar}┘");
}

/// Wrap text to fit within `max_width` characters.
fn wrap_text(text: &str, max_width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in text.split('\n') {
        if paragraph.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut current = String::new();
        for word in paragraph.split_whitespace() {
            if current.is_empty() {
                current = word.to_string();
            } else if current.len() + 1 + word.len() <= max_width {
                current.push(' ');
                current.push_str(word);
            } else {
                lines.push(current);
                current = word.to_string();
            }
        }
        if !current.is_empty() {
            lines.push(current);
        }
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn load_extension_safety_index() -> Option<ExtensionIndex> {
    ExtensionIndexStore::default_store().load_or_seed().ok()
}

fn extension_safety_for_source(
    source: &str,
    index: Option<&ExtensionIndex>,
) -> ExtensionSafetyProvenance {
    if let Some(index) = index
        && let Some(entry) = index
            .entries
            .iter()
            .find(|entry| entry.install_source.as_deref() == Some(source))
    {
        return ExtensionSafetyProvenance::from_index_entry(entry, index, DEFAULT_INDEX_MAX_AGE);
    }
    ExtensionSafetyProvenance::from_install_source(source)
}

fn extension_safety_lines(safety: &ExtensionSafetyProvenance) -> Vec<String> {
    let capabilities = if safety.requested_capabilities.is_empty() {
        "none".to_string()
    } else {
        safety.requested_capabilities.join(",")
    };
    let mut lines = vec![
        format!(
            "Safety: source={} license={} risk={} confidence={}",
            safety.source_type,
            safety.license_status,
            safety.risk_profile,
            safety.source_confidence
        ),
        format!(
            "Signals: categories={} capabilities={} freshness={}",
            safety.registration_categories.join(","),
            capabilities,
            safety.freshness
        ),
    ];
    if !safety.degraded_reasons.is_empty() {
        lines.push(format!("Degraded: {}", safety.degraded_reasons.join(",")));
    }
    lines
}

fn print_install_safety_advisory(source: &str, index: Option<&ExtensionIndex>) {
    let safety = extension_safety_for_source(source, index);
    for line in extension_safety_lines(&safety) {
        println!("{line}");
    }
}

async fn print_package_entry(
    manager: &PackageManager,
    entry: &PackageEntry,
    index: Option<&ExtensionIndex>,
) -> Result<()> {
    let display = if entry.filter.is_some() {
        format!("{} (filtered)", entry.source)
    } else {
        entry.source.clone()
    };
    println!("  {display}");
    if let Some(path) = manager.installed_path(&entry.source, entry.scope).await? {
        println!("    {}", path.display());
    }
    let safety = extension_safety_for_source(&entry.source, index);
    println!("    Safety: {}", safety.compact_label());
    Ok(())
}

fn print_package_entry_blocking(
    manager: &PackageManager,
    entry: &PackageEntry,
    index: Option<&ExtensionIndex>,
) -> Result<()> {
    let display = if entry.filter.is_some() {
        format!("{} (filtered)", entry.source)
    } else {
        entry.source.clone()
    };
    println!("  {display}");
    if let Some(path) = manager.installed_path_blocking(&entry.source, entry.scope)? {
        println!("    {}", path.display());
    }
    let safety = extension_safety_for_source(&entry.source, index);
    println!("    Safety: {}", safety.compact_label());
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ConfigResourceKind {
    Extensions,
    Skills,
    Prompts,
    Themes,
}

impl ConfigResourceKind {
    const ALL: [Self; 4] = [Self::Extensions, Self::Skills, Self::Prompts, Self::Themes];

    const fn field_name(self) -> &'static str {
        match self {
            Self::Extensions => "extensions",
            Self::Skills => "skills",
            Self::Prompts => "prompts",
            Self::Themes => "themes",
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Extensions => "extension",
            Self::Skills => "skill",
            Self::Prompts => "prompt",
            Self::Themes => "theme",
        }
    }

    const fn order(self) -> usize {
        match self {
            Self::Extensions => 0,
            Self::Skills => 1,
            Self::Prompts => 2,
            Self::Themes => 3,
        }
    }
}

#[derive(Debug, Clone)]
struct ConfigResourceState {
    kind: ConfigResourceKind,
    path: String,
    enabled: bool,
}

#[derive(Debug, Clone)]
struct ConfigPackageState {
    scope: SettingsScope,
    source: String,
    resources: Vec<ConfigResourceState>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ConfigPathsReport {
    global: String,
    project: String,
    auth: String,
    sessions: String,
    packages: String,
    extension_index: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ConfigResourceReport {
    kind: String,
    path: String,
    enabled: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ConfigPackageReport {
    scope: String,
    source: String,
    resources: Vec<ConfigResourceReport>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ConfigReport {
    paths: ConfigPathsReport,
    precedence: Vec<String>,
    config_valid: bool,
    config_error: Option<String>,
    packages: Vec<ConfigPackageReport>,
}

#[derive(Debug, Clone, Default)]
struct PackageFilterState {
    extensions: Option<Vec<String>>,
    skills: Option<Vec<String>>,
    prompts: Option<Vec<String>>,
    themes: Option<Vec<String>>,
}

impl PackageFilterState {
    fn set_kind(&mut self, kind: ConfigResourceKind, values: Vec<String>) {
        match kind {
            ConfigResourceKind::Extensions => self.extensions = Some(values),
            ConfigResourceKind::Skills => self.skills = Some(values),
            ConfigResourceKind::Prompts => self.prompts = Some(values),
            ConfigResourceKind::Themes => self.themes = Some(values),
        }
    }

    const fn values_for_kind(&self, kind: ConfigResourceKind) -> Option<&Vec<String>> {
        match kind {
            ConfigResourceKind::Extensions => self.extensions.as_ref(),
            ConfigResourceKind::Skills => self.skills.as_ref(),
            ConfigResourceKind::Prompts => self.prompts.as_ref(),
            ConfigResourceKind::Themes => self.themes.as_ref(),
        }
    }

    const fn has_any_field(&self) -> bool {
        self.extensions.is_some()
            || self.skills.is_some()
            || self.prompts.is_some()
            || self.themes.is_some()
    }
}

#[derive(Debug, Clone)]
struct ConfigUiResult {
    save_requested: bool,
    packages: Vec<ConfigPackageState>,
}

#[derive(bubbletea::Model)]
struct ConfigUiApp {
    packages: Vec<ConfigPackageState>,
    selected: usize,
    settings_summary: String,
    status: String,
    result_slot: Arc<StdMutex<Option<ConfigUiResult>>>,
}

impl ConfigUiApp {
    fn new(
        packages: Vec<ConfigPackageState>,
        settings_summary: String,
        result_slot: Arc<StdMutex<Option<ConfigUiResult>>>,
    ) -> Self {
        let status = if packages.iter().any(|pkg| !pkg.resources.is_empty()) {
            String::new()
        } else {
            "No package resources discovered. Press Enter to exit.".to_string()
        };

        Self {
            packages,
            selected: 0,
            settings_summary,
            status,
            result_slot,
        }
    }

    fn selectable_count(&self) -> usize {
        self.packages.iter().map(|pkg| pkg.resources.len()).sum()
    }

    fn selected_coords(&self) -> Option<(usize, usize)> {
        let mut cursor = 0usize;
        for (pkg_idx, pkg) in self.packages.iter().enumerate() {
            for (res_idx, _) in pkg.resources.iter().enumerate() {
                if cursor.eq(&self.selected) {
                    return Some((pkg_idx, res_idx));
                }
                cursor = cursor.saturating_add(1);
            }
        }
        None
    }

    fn move_selection(&mut self, delta: isize) {
        let total = self.selectable_count();
        if total.eq(&0) {
            self.selected = 0;
            return;
        }

        let max_index = total.saturating_sub(1);
        let step = delta.unsigned_abs();
        if delta.is_negative() {
            self.selected = self.selected.saturating_sub(step);
        } else {
            self.selected = self.selected.saturating_add(step).min(max_index);
        }
    }

    fn toggle_selected(&mut self) {
        if let Some((pkg_idx, res_idx)) = self.selected_coords()
            && let Some(resource) = self
                .packages
                .get_mut(pkg_idx)
                .and_then(|pkg| pkg.resources.get_mut(res_idx))
        {
            resource.enabled = !resource.enabled;
        }
    }

    fn finish(&self, save_requested: bool) -> Cmd {
        if let Ok(mut slot) = self.result_slot.lock() {
            *slot = Some(ConfigUiResult {
                save_requested,
                packages: self.packages.clone(),
            });
        }
        quit()
    }

    #[allow(clippy::missing_const_for_fn, clippy::unused_self)]
    fn init(&self) -> Option<Cmd> {
        None
    }

    #[allow(clippy::needless_pass_by_value)]
    fn update(&mut self, msg: BubbleMessage) -> Option<Cmd> {
        if let Some(key) = msg.downcast_ref::<KeyMsg>() {
            match key.key_type {
                KeyType::Up => self.move_selection(-1),
                KeyType::Down => self.move_selection(1),
                KeyType::Runes if key.runes.eq(&['k']) => self.move_selection(-1),
                KeyType::Runes if key.runes.eq(&['j']) => self.move_selection(1),
                KeyType::Space => self.toggle_selected(),
                KeyType::Enter => return Some(self.finish(true)),
                KeyType::Esc | KeyType::CtrlC => return Some(self.finish(false)),
                KeyType::Runes if key.runes.eq(&['q']) => return Some(self.finish(false)),
                _ => {}
            }
        }
        None
    }

    fn view(&self) -> String {
        let mut out = String::new();
        out.push_str("Pi Config UI\n");
        let _ = writeln!(out, "{}", self.settings_summary);
        out.push_str("Keys: ↑/↓ (or j/k) move, Space toggle, Enter save, q cancel\n\n");

        let mut cursor = 0usize;
        for package in &self.packages {
            let _ = writeln!(
                out,
                "{} package: {}",
                scope_label(package.scope),
                package.source
            );

            if package.resources.is_empty() {
                out.push_str("    (no discovered resources)\n");
                continue;
            }

            for resource in &package.resources {
                let selected = cursor.eq(&self.selected);
                let marker = if resource.enabled { "x" } else { " " };
                let prefix = if selected { ">" } else { " " };
                let _ = writeln!(
                    out,
                    "{} [{}] {:<10} {}",
                    prefix,
                    marker,
                    resource.kind.label(),
                    resource.path
                );
                cursor = cursor.saturating_add(1);
            }

            out.push('\n');
        }

        if !self.status.is_empty() {
            let _ = writeln!(out, "{}", self.status);
        }

        out
    }
}

const fn scope_label(scope: SettingsScope) -> &'static str {
    match scope {
        SettingsScope::Global => "Global",
        SettingsScope::Project => "Project",
    }
}

const fn scope_key(scope: SettingsScope) -> &'static str {
    match scope {
        SettingsScope::Global => "global",
        SettingsScope::Project => "project",
    }
}

const fn settings_scope_from_package_scope(scope: PackageScope) -> Option<SettingsScope> {
    match scope {
        PackageScope::User => Some(SettingsScope::Global),
        PackageScope::Project => Some(SettingsScope::Project),
        PackageScope::Temporary => None,
    }
}

fn package_lookup_key(scope: SettingsScope, source: &str) -> String {
    format!("{}::{source}", scope_key(scope))
}

fn normalize_path_for_display(path: &Path, base_dir: Option<&Path>) -> String {
    let rel = base_dir
        .and_then(|base| path.strip_prefix(base).ok())
        .unwrap_or(path);
    rel.to_string_lossy().replace('\\', "/")
}

fn normalize_filter_entry(path: &str) -> String {
    path.replace('\\', "/")
}

fn merge_resolved_resources(
    kind: ConfigResourceKind,
    resources: &[ResolvedResource],
    packages: &mut Vec<ConfigPackageState>,
    lookup: &mut std::collections::HashMap<String, usize>,
) {
    for resource in resources {
        if !matches!(resource.metadata.origin, ResourceOrigin::Package) {
            continue;
        }

        let Some(scope) = settings_scope_from_package_scope(resource.metadata.scope) else {
            continue;
        };

        let key = package_lookup_key(scope, &resource.metadata.source);
        let idx = lookup.get(&key).copied().unwrap_or_else(|| {
            let idx = packages.len();
            packages.push(ConfigPackageState {
                scope,
                source: resource.metadata.source.clone(),
                resources: Vec::new(),
            });
            lookup.insert(key, idx);
            idx
        });

        let path =
            normalize_path_for_display(&resource.path, resource.metadata.base_dir.as_deref());
        packages[idx].resources.push(ConfigResourceState {
            kind,
            path,
            enabled: resource.enabled,
        });
    }
}

fn sort_and_dedupe_package_resources(packages: &mut [ConfigPackageState]) {
    for package in packages {
        package.resources.sort_by(|a, b| {
            (a.kind.order(), a.path.as_str()).cmp(&(b.kind.order(), b.path.as_str()))
        });

        let mut deduped: Vec<ConfigResourceState> = Vec::new();
        for resource in std::mem::take(&mut package.resources) {
            if let Some(existing) = deduped
                .iter_mut()
                .find(|r| r.kind.eq(&resource.kind) && r.path.eq(&resource.path))
            {
                existing.enabled = existing.enabled || resource.enabled;
            } else {
                deduped.push(resource);
            }
        }
        package.resources = deduped;
    }
}

fn collect_config_packages_from_entries(
    entries: Vec<PackageEntry>,
    resolved_paths: Option<ResolvedPaths>,
) -> Vec<ConfigPackageState> {
    let mut packages = Vec::new();
    let mut lookup = std::collections::HashMap::<String, usize>::new();

    for entry in entries {
        let Some(scope) = settings_scope_from_package_scope(entry.scope) else {
            continue;
        };
        let key = package_lookup_key(scope, &entry.source);
        if lookup.contains_key(&key) {
            continue;
        }
        lookup.insert(key, packages.len());
        packages.push(ConfigPackageState {
            scope,
            source: entry.source,
            resources: Vec::new(),
        });
    }

    if let Some(ResolvedPaths {
        extensions,
        skills,
        prompts,
        themes,
    }) = resolved_paths
    {
        merge_resolved_resources(
            ConfigResourceKind::Extensions,
            &extensions,
            &mut packages,
            &mut lookup,
        );
        merge_resolved_resources(
            ConfigResourceKind::Skills,
            &skills,
            &mut packages,
            &mut lookup,
        );
        merge_resolved_resources(
            ConfigResourceKind::Prompts,
            &prompts,
            &mut packages,
            &mut lookup,
        );
        merge_resolved_resources(
            ConfigResourceKind::Themes,
            &themes,
            &mut packages,
            &mut lookup,
        );
    }

    sort_and_dedupe_package_resources(&mut packages);
    packages
}

async fn collect_config_packages(manager: &PackageManager) -> Result<Vec<ConfigPackageState>> {
    let entries = manager.list_packages().await?;
    if entries.is_empty() {
        return Ok(Vec::new());
    }

    let resolved_paths = match manager.resolve().await {
        Ok(paths) => Some(paths),
        Err(err) => {
            eprintln!("Warning: failed to resolve package resources for config UI: {err}");
            None
        }
    };

    Ok(collect_config_packages_from_entries(
        entries,
        resolved_paths,
    ))
}

fn collect_config_packages_blocking(
    manager: &PackageManager,
    entries: Vec<PackageEntry>,
) -> Result<Option<Vec<ConfigPackageState>>> {
    let Some(resolved_paths) = manager.resolve_package_resources_blocking()? else {
        return Ok(None);
    };
    Ok(Some(collect_config_packages_from_entries(
        entries,
        Some(resolved_paths),
    )))
}

fn build_config_report(cwd: &Path, packages: &[ConfigPackageState]) -> ConfigReport {
    let global_dir = Config::global_dir();
    let config_override_path = Config::config_path_override_from_env(cwd);
    let config_path = config_override_path
        .clone()
        .unwrap_or_else(|| global_dir.join("settings.json"));
    let project_path = cwd.join(Config::project_dir()).join("settings.json");

    let (config_valid, config_error) =
        match Config::load_with_roots(config_override_path.as_deref(), &global_dir, cwd) {
            Ok(_) => (true, None),
            Err(err) => (false, Some(err.to_string())),
        };

    let packages = packages
        .iter()
        .map(|package| ConfigPackageReport {
            scope: scope_key(package.scope).to_string(),
            source: package.source.clone(),
            resources: package
                .resources
                .iter()
                .map(|resource| ConfigResourceReport {
                    kind: resource.kind.field_name().to_string(),
                    path: resource.path.clone(),
                    enabled: resource.enabled,
                })
                .collect(),
        })
        .collect::<Vec<_>>();

    ConfigReport {
        paths: ConfigPathsReport {
            global: config_path.display().to_string(),
            project: project_path.display().to_string(),
            auth: Config::auth_path().display().to_string(),
            sessions: Config::sessions_dir().display().to_string(),
            packages: Config::package_dir().display().to_string(),
            extension_index: Config::extension_index_path().display().to_string(),
        },
        precedence: vec![
            "CLI flags".to_string(),
            "Environment variables".to_string(),
            format!("Project settings ({})", project_path.display()),
            format!("Global settings ({})", config_path.display()),
            "Built-in defaults".to_string(),
        ],
        config_valid,
        config_error,
        packages,
    }
}

fn print_config_report(report: &ConfigReport, include_packages: bool) {
    println!("Settings paths:");
    println!("  Global:  {}", report.paths.global);
    println!("  Project: {}", report.paths.project);
    println!();
    println!("Other paths:");
    println!("  Auth:     {}", report.paths.auth);
    println!("  Sessions: {}", report.paths.sessions);
    println!("  Packages: {}", report.paths.packages);
    println!("  ExtIndex: {}", report.paths.extension_index);
    println!();
    println!("Settings precedence:");
    for (idx, entry) in report.precedence.iter().enumerate() {
        println!("  {}) {}", idx + 1, entry);
    }
    println!();

    if report.config_valid {
        println!("Current configuration is valid.");
    } else if let Some(error) = &report.config_error {
        println!("Configuration Error: {error}");
    }

    if !include_packages {
        return;
    }

    println!();
    println!("Package resources:");
    if report.packages.is_empty() {
        println!("  (no configured packages)");
        return;
    }

    for package in &report.packages {
        println!("  [{}] {}", package.scope, package.source);
        if package.resources.is_empty() {
            println!("    (no discovered resources)");
            continue;
        }
        for resource in &package.resources {
            let marker = if resource.enabled { "x" } else { " " };
            println!("    [{}] {:<10} {}", marker, resource.kind, resource.path);
        }
    }
}

fn handle_config_paths_fast(cwd: &Path) {
    let report = build_config_report(cwd, &[]);
    print_config_report(&report, false);
}

fn handle_config_show_fast(cwd: &Path) {
    let report = build_config_report(cwd, &[]);
    print_config_report(&report, true);
}

fn handle_config_json_fast(cwd: &Path) -> Result<()> {
    let report = build_config_report(cwd, &[]);
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn format_settings_summary(config: &Config) -> String {
    let provider = config.default_provider.as_deref().unwrap_or("(default)");
    let model = config.default_model.as_deref().unwrap_or("(default)");
    let thinking = config
        .default_thinking_level
        .as_deref()
        .unwrap_or("(default)");
    format!("provider={provider}  model={model}  thinking={thinking}")
}

fn interactive_config_settings_summary_with_roots(
    cwd: &Path,
    global_dir: &Path,
    config_override_path: Option<&Path>,
) -> Result<String> {
    let config = Config::load_with_roots(config_override_path, global_dir, cwd)?;
    Ok(format_settings_summary(&config))
}

fn interactive_config_settings_summary(cwd: &Path) -> Result<String> {
    let global_dir = Config::global_dir();
    let config_override_path = Config::config_path_override_from_env(cwd);
    interactive_config_settings_summary_with_roots(
        cwd,
        &global_dir,
        config_override_path.as_deref(),
    )
}

fn run_config_tui(
    packages: Vec<ConfigPackageState>,
    settings_summary: String,
) -> Result<Option<Vec<ConfigPackageState>>> {
    let result_slot = Arc::new(StdMutex::new(None));
    let app = ConfigUiApp::new(packages, settings_summary, Arc::clone(&result_slot));
    Program::new(app).with_alt_screen().run()?;

    let result = result_slot.lock().ok().and_then(|guard| guard.clone());
    match result {
        Some(result) if result.save_requested => Ok(Some(result.packages)),
        _ => Ok(None),
    }
}

fn load_settings_json_object(path: &Path) -> Result<Value> {
    if !path.exists() {
        return Ok(json!({}));
    }

    let content = std::fs::read_to_string(path)?;
    if content.trim().is_empty() {
        return Ok(json!({}));
    }

    let value: Value = serde_json::from_str(&content)?;
    if value.is_object() {
        Ok(value)
    } else {
        Ok(json!({}))
    }
}

fn extract_package_source(value: &Value) -> Option<String> {
    value.as_str().map(str::to_string).or_else(|| {
        value
            .get("source")
            .and_then(Value::as_str)
            .map(str::to_string)
    })
}

fn persist_package_toggles(cwd: &Path, packages: &[ConfigPackageState]) -> Result<()> {
    let global_dir = Config::global_dir();
    let config_override_path = Config::config_path_override_from_env(cwd);
    persist_package_toggles_with_roots(cwd, &global_dir, config_override_path.as_deref(), packages)
}

#[allow(clippy::too_many_lines)]
fn persist_package_toggles_with_roots(
    cwd: &Path,
    global_dir: &Path,
    config_override_path: Option<&Path>,
    packages: &[ConfigPackageState],
) -> Result<()> {
    let mut updates_by_scope: std::collections::HashMap<
        SettingsScope,
        std::collections::HashMap<String, PackageFilterState>,
    > = std::collections::HashMap::new();

    for package in packages {
        if package.resources.is_empty() {
            continue;
        }

        let mut state = PackageFilterState::default();
        for kind in ConfigResourceKind::ALL {
            let kind_resources = package
                .resources
                .iter()
                .filter(|resource| resource.kind.eq(&kind))
                .collect::<Vec<_>>();
            if kind_resources.is_empty() {
                continue;
            }

            let mut enabled = kind_resources
                .iter()
                .filter(|resource| resource.enabled)
                .map(|resource| normalize_filter_entry(&resource.path))
                .collect::<Vec<_>>();
            enabled.sort();
            enabled.dedup();
            state.set_kind(kind, enabled);
        }

        if !state.has_any_field() {
            continue;
        }

        // A full config override replaces the normal global/project split, so all
        // package filter writes must land in the override file.
        let scope = if config_override_path.is_some() {
            SettingsScope::Global
        } else {
            package.scope
        };

        updates_by_scope
            .entry(scope)
            .or_default()
            .insert(package.source.clone(), state);
    }

    let scopes: &[SettingsScope] = if config_override_path.is_some() {
        &[SettingsScope::Global]
    } else {
        &[SettingsScope::Global, SettingsScope::Project]
    };

    for &scope in scopes {
        let Some(scope_updates) = updates_by_scope.get(&scope) else {
            continue;
        };

        let settings_path = config_override_path.map_or_else(
            || Config::settings_path_with_roots(scope, global_dir, cwd),
            Path::to_path_buf,
        );
        let mut settings = load_settings_json_object(&settings_path)?;
        if !settings.is_object() {
            settings = json!({});
        }

        let packages_array = settings
            .as_object_mut()
            .expect("checked is object")
            .entry("packages".to_string())
            .or_insert_with(|| Value::Array(Vec::new()));
        if !packages_array.is_array() {
            *packages_array = Value::Array(Vec::new());
        }

        let package_entries = packages_array
            .as_array_mut()
            .expect("forced packages to be an array");

        let mut updated_sources = std::collections::HashSet::new();
        for entry in package_entries.iter_mut() {
            let Some(source) = extract_package_source(entry) else {
                continue;
            };
            let Some(filter_state) = scope_updates.get(&source) else {
                continue;
            };

            let mut obj = entry
                .as_object()
                .cloned()
                .unwrap_or_else(serde_json::Map::new);
            obj.insert("source".to_string(), Value::String(source.clone()));
            for kind in ConfigResourceKind::ALL {
                if let Some(values) = filter_state.values_for_kind(kind) {
                    let arr = values
                        .iter()
                        .cloned()
                        .map(Value::String)
                        .collect::<Vec<_>>();
                    obj.insert(kind.field_name().to_string(), Value::Array(arr));
                }
            }
            *entry = Value::Object(obj);
            updated_sources.insert(source);
        }

        let mut new_sources: Vec<_> = scope_updates
            .iter()
            .filter(|(source, _)| !updated_sources.contains(*source))
            .collect();
        new_sources.sort_by_key(|(source, _)| *source);

        for (source, filter_state) in new_sources {
            let mut obj = serde_json::Map::new();
            obj.insert("source".to_string(), Value::String(source.clone()));
            for kind in ConfigResourceKind::ALL {
                if let Some(values) = filter_state.values_for_kind(kind) {
                    let arr = values
                        .iter()
                        .cloned()
                        .map(Value::String)
                        .collect::<Vec<_>>();
                    obj.insert(kind.field_name().to_string(), Value::Array(arr));
                }
            }
            package_entries.push(Value::Object(obj));
        }

        let patch = json!({ "packages": package_entries.clone() });
        Config::patch_settings_to_path(&settings_path, patch)?;
    }

    Ok(())
}

async fn handle_config(
    manager: &PackageManager,
    cwd: &Path,
    show: bool,
    paths: bool,
    json_output: bool,
) -> Result<()> {
    if json_output && (show || paths) {
        bail!("`pi config --json` cannot be combined with --show/--paths");
    }

    let interactive_requested = !show && !paths;
    let need_packages = show || json_output || interactive_requested;
    let packages = if need_packages {
        collect_config_packages(manager).await?
    } else {
        Vec::new()
    };
    let report = build_config_report(cwd, &packages);

    if json_output {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    let has_tty = io::stdin().is_terminal() && io::stdout().is_terminal();

    if interactive_requested && has_tty {
        let settings_summary = interactive_config_settings_summary(cwd)?;
        if let Some(updated) = run_config_tui(packages, settings_summary)? {
            persist_package_toggles(cwd, &updated)?;
            println!("Saved package resource toggles.");
        } else {
            println!("No changes saved.");
        }
        return Ok(());
    }

    print_config_report(&report, show);
    Ok(())
}

fn handle_session_migrate(path: &str, dry_run: bool) -> Result<()> {
    let path = std::path::Path::new(path);
    if !path.exists() {
        bail!("Path does not exist: {}", path.display());
    }

    // Collect JSONL files to migrate.
    let jsonl_files: Vec<std::path::PathBuf> = if path.is_dir() {
        let mut files = Vec::new();
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            let p = entry.path();
            if p.extension().is_some_and(|e| e.eq("jsonl")) {
                files.push(p);
            }
        }
        if files.is_empty() {
            bail!("No .jsonl session files found in {}", path.display());
        }
        files
    } else {
        vec![path.to_path_buf()]
    };

    let mut migrated = 0u64;
    let mut errors = 0u64;

    for jsonl_path in &jsonl_files {
        if dry_run {
            match pi::session::migrate_dry_run(jsonl_path) {
                Ok(verification) => {
                    let status = if verification.entry_count_match
                        && verification.hash_chain_match
                        && verification.index_consistent
                    {
                        "OK"
                    } else {
                        "MISMATCH"
                    };
                    println!(
                        "[dry-run] {}: {} (entries_match={}, hash_match={}, index_ok={})",
                        jsonl_path.display(),
                        status,
                        verification.entry_count_match,
                        verification.hash_chain_match,
                        verification.index_consistent,
                    );
                    migrated += 1;
                }
                Err(e) => {
                    eprintln!("[dry-run] {}: ERROR: {e}", jsonl_path.display());
                    errors += 1;
                }
            }
        } else {
            let correlation_id = uuid::Uuid::new_v4().to_string();
            match pi::session::migrate_jsonl_to_v2(jsonl_path, &correlation_id) {
                Ok(event) => {
                    println!(
                        "[migrated] {}: migration_id={}, entries_match={}, hash_match={}, index_ok={}",
                        jsonl_path.display(),
                        event.migration_id,
                        event.verification.entry_count_match,
                        event.verification.hash_chain_match,
                        event.verification.index_consistent,
                    );
                    migrated += 1;
                }
                Err(e) => {
                    eprintln!("[error] {}: {e}", jsonl_path.display());
                    errors += 1;
                }
            }
        }
    }

    println!(
        "\nSession migration complete: {migrated} succeeded, {errors} failed (dry_run={dry_run})"
    );
    if errors > 0 {
        bail!("{errors} session(s) failed migration");
    }
    Ok(())
}

fn handle_doctor(
    cwd: &Path,
    extension_path: Option<&str>,
    format: &str,
    policy_override: Option<&str>,
    fix: bool,
    only: Option<&str>,
) -> Result<()> {
    use pi::doctor::{CheckCategory, DoctorOptions};

    let only_set = if let Some(raw) = only {
        let mut parsed = std::collections::HashSet::new();
        let mut invalid = Vec::new();
        for part in raw.split(',') {
            let name = part.trim();
            if name.is_empty() {
                continue;
            }
            match name.parse::<CheckCategory>() {
                Ok(cat) => {
                    parsed.insert(cat);
                }
                Err(_) => invalid.push(name.to_string()),
            }
        }
        if !invalid.is_empty() {
            bail!(
                "Unknown --only categories: {} (valid: config, dirs, auth, shell, sessions, swarm, extensions)",
                invalid.join(", ")
            );
        }
        if parsed.is_empty() {
            bail!(
                "--only must include at least one category (valid: config, dirs, auth, shell, sessions, swarm, extensions)"
            );
        }
        Some(parsed)
    } else {
        None
    };

    let opts = DoctorOptions {
        cwd,
        extension_path,
        policy_override,
        fix,
        only: only_set,
    };

    let report = pi::doctor::run_doctor(&opts)?;

    match format {
        "json" => {
            println!("{}", report.to_json()?);
        }
        "markdown" | "md" => {
            print!("{}", report.render_markdown());
        }
        _ => {
            print!("{}", report.render_text());
        }
    }

    // Exit with code 1 if any failures (useful for CI)
    if matches!(report.overall, pi::doctor::Severity::Fail) {
        std::process::exit(1);
    }

    Ok(())
}

/// How much of the commit sha `--version` shows.
///
/// `VERGEN_GIT_SHA` is the full 40 characters because the perf evidence records
/// that carry provenance are rejected by their own gate without it (build.rs).
/// Nobody wants to read forty characters in a version banner, so the display
/// abbreviates to git's own default width; every consumer that cares about
/// provenance reads the environment variable, not this line.
const VERSION_SHA_WIDTH: usize = 9;

fn print_version() -> io::Result<()> {
    let sha = option_env!("VERGEN_GIT_SHA").unwrap_or("unknown");
    writeln!(
        io::stdout(),
        "pi {} ({} {})",
        env!("CARGO_PKG_VERSION"),
        &sha[..sha.len().min(VERSION_SHA_WIDTH)],
        option_env!("VERGEN_BUILD_TIMESTAMP").unwrap_or(""),
    )
    .inspect_err(exit_if_stdout_closed)
}

fn list_models(registry: &ModelRegistry, pattern: Option<&str>) {
    let mut models = registry.available_models();
    if models.is_empty() {
        println!("No models available. Set API keys in environment variables.");
        return;
    }

    if let Some(pattern) = pattern {
        models = filter_models_by_pattern(models, pattern);
        if models.is_empty() {
            println!("No models matching \"{pattern}\"");
            return;
        }
    }

    models.sort_by(|a, b| {
        let provider_cmp = a.model.provider.cmp(&b.model.provider);
        if matches!(provider_cmp, std::cmp::Ordering::Equal) {
            a.model.id.cmp(&b.model.id)
        } else {
            provider_cmp
        }
    });

    let rows = build_model_rows(&models);
    print_model_table(&rows);
    maybe_print_list_models_note(&rows, pattern);
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedModelRow {
    provider: String,
    model: String,
    context: String,
    max_out: String,
    thinking: String,
    images: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ListModelsCachePayload {
    error: Option<String>,
    rows: Vec<CachedModelRow>,
}

fn list_models_from_cached_rows(rows: &[CachedModelRow], pattern: Option<&str>) {
    if rows.is_empty() {
        println!("No models available. Set API keys in environment variables.");
        return;
    }

    if let Some(pattern) = pattern {
        let filtered = rows
            .iter()
            .filter(|row| fuzzy_match_model_id(pattern, &row.provider, &row.model))
            .collect::<Vec<_>>();
        if filtered.is_empty() {
            println!("No models matching \"{pattern}\"");
            return;
        }
        print_model_table(&filtered);
        maybe_print_list_models_note(&filtered, Some(pattern));
    } else {
        print_model_table(rows);
        maybe_print_list_models_note(rows, None);
    }
}

fn maybe_print_list_models_note<R: ModelTableRow>(rows: &[R], pattern: Option<&str>) {
    if pattern.is_some() {
        return;
    }

    let mut providers = BTreeSet::new();
    for row in rows {
        providers.insert(row.provider());
    }
    let shown = providers.len();
    let total = PROVIDER_METADATA.len();

    if shown < total {
        println!("Showing {shown} of {total} providers. Run `pi --list-providers` to see all.");
    }
}

fn should_fingerprint_model_env_var(key: &str) -> bool {
    if key.ends_with("_API_KEY") || key.ends_with("_TOKEN") || key.ends_with("_KEY") {
        return true;
    }
    PROVIDER_METADATA
        .iter()
        .any(|meta| meta.auth_env_keys.contains(&key))
}

const LIST_MODELS_CACHE_FINGERPRINT_MAX_BYTES: u64 = 4 * 1024 * 1024;

#[cfg(unix)]
fn open_fingerprint_file(path: &Path) -> io::Result<fs::File> {
    let descriptor = rustix::fs::open(
        path,
        rustix::fs::OFlags::RDONLY
            | rustix::fs::OFlags::CLOEXEC
            | rustix::fs::OFlags::NOFOLLOW
            | rustix::fs::OFlags::NONBLOCK,
        rustix::fs::Mode::empty(),
    )
    .map_err(io::Error::from)?;
    Ok(fs::File::from(descriptor))
}

/// Windows counterpart to the Unix `O_NOFOLLOW` open above: a final reparse
/// point must not be traversed, or the fingerprint would describe a file other
/// than the one at `path`.
#[cfg(windows)]
fn open_fingerprint_file(path: &Path) -> io::Result<fs::File> {
    use std::os::windows::fs::OpenOptionsExt as _;

    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
}

#[cfg(all(not(unix), not(windows)))]
fn open_fingerprint_file(path: &Path) -> io::Result<fs::File> {
    fs::File::open(path)
}

fn append_file_fingerprint(hasher: &mut Sha256, path: &Path) -> bool {
    let path_bytes = path.as_os_str().as_encoded_bytes();
    hasher.update((path_bytes.len() as u64).to_le_bytes());
    hasher.update(path_bytes);
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            hasher.update([1]);
            if !meta.file_type().is_file() || meta.len() > LIST_MODELS_CACHE_FINGERPRINT_MAX_BYTES {
                hasher.update([5]);
                return false;
            }
            hasher.update(meta.len().to_le_bytes());
            let modified = meta.modified().ok();
            if let Some(modified) = modified
                && let Ok(duration) = modified.duration_since(UNIX_EPOCH)
            {
                hasher.update(duration.as_secs().to_le_bytes());
                hasher.update(duration.subsec_nanos().to_le_bytes());
            }
            let Ok(before_identity) = FileIdentity::of_path_nofollow(path) else {
                hasher.update([3]);
                return false;
            };
            let Ok(file) = open_fingerprint_file(path) else {
                hasher.update([3]);
                return false;
            };
            let Ok(capacity) = usize::try_from(meta.len()) else {
                hasher.update([4]);
                return false;
            };
            let mut contents = Vec::with_capacity(capacity);
            let mut limited = file.take(LIST_MODELS_CACHE_FINGERPRINT_MAX_BYTES + 1);
            if limited.read_to_end(&mut contents).is_err()
                || contents.len() as u64 != meta.len()
                || contents.len() as u64 > LIST_MODELS_CACHE_FINGERPRINT_MAX_BYTES
            {
                hasher.update([4]);
                return false;
            }
            let Ok(opened_after) = limited.get_ref().metadata() else {
                hasher.update([6]);
                return false;
            };
            let Ok(opened_identity) = FileIdentity::of_open_file(limited.get_ref()) else {
                hasher.update([6]);
                return false;
            };
            let Ok(after) = fs::symlink_metadata(path) else {
                hasher.update([6]);
                return false;
            };
            let Ok(after_identity) = FileIdentity::of_path_nofollow(path) else {
                hasher.update([6]);
                return false;
            };
            if !opened_after.file_type().is_file()
                || before_identity != opened_identity
                || opened_after.len() != meta.len()
                || opened_after.modified().ok() != modified
                || !after.file_type().is_file()
                || opened_identity != after_identity
                || after.len() != meta.len()
                || after.modified().ok() != modified
            {
                hasher.update([7]);
                return false;
            }
            hasher.update([2]);
            hasher.update(contents);
            true
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            hasher.update([0]);
            true
        }
        Err(_) => {
            hasher.update([8]);
            false
        }
    }
}

fn list_models_cache_path(models_path: &Path) -> Option<PathBuf> {
    let mut hasher = Sha256::new();
    hasher.update(env!("CARGO_PKG_VERSION").as_bytes());
    hasher.update(pi::models::model_catalog_cache_fingerprint().to_le_bytes());
    if !append_file_fingerprint(&mut hasher, &Config::auth_path())
        || !append_file_fingerprint(&mut hasher, models_path)
        || !append_file_fingerprint(&mut hasher, &fetched_models_path(models_path))
    {
        return None;
    }

    let mut env_vars = std::env::vars_os()
        .filter_map(|(key, value)| {
            let key = key.into_string().ok()?;
            should_fingerprint_model_env_var(&key).then_some((key, value))
        })
        .collect::<Vec<_>>();
    env_vars.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    for (key, value) in env_vars {
        hasher.update(key.as_bytes());
        hasher.update([0xff]);
        let value = value.as_os_str().as_encoded_bytes();
        hasher.update((value.len() as u64).to_le_bytes());
        hasher.update(value);
        hasher.update([0x00]);
    }

    let key = pi::package_manager::hex_encode(&hasher.finalize());
    dirs::cache_dir().map(|dir| {
        dir.join("pi")
            .join("list-models-cache")
            .join(format!("{key}.json"))
    })
}

fn load_list_models_cache(models_path: &Path) -> Option<ListModelsCachePayload> {
    let cache_path = list_models_cache_path(models_path)?;
    let body = fs::read_to_string(cache_path).ok()?;
    serde_json::from_str::<ListModelsCachePayload>(&body).ok()
}

fn save_list_models_cache(models_path: &Path, payload: &ListModelsCachePayload) {
    let Some(cache_path) = list_models_cache_path(models_path) else {
        return;
    };
    let Some(parent) = cache_path.parent() else {
        return;
    };
    if fs::create_dir_all(parent).is_err() {
        return;
    }

    let temp_path = cache_path.with_extension(format!("tmp-{}", std::process::id()));
    let Ok(file) = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&temp_path)
    else {
        return;
    };
    let mut writer = io::BufWriter::new(file);
    if serde_json::to_writer(&mut writer, payload).is_ok() && writer.flush().is_ok() {
        let _ = fs::rename(&temp_path, cache_path);
    } else {
        let _ = fs::remove_file(&temp_path);
    }
}

async fn handle_fetch_models(
    provider: &str,
    api_key_override: Option<&str>,
    refresh: bool,
    persist: bool,
) -> Result<()> {
    // SAP service-key resolution performs a token exchange. Establish that a
    // usable live-catalog route exists first so an unsupported native adapter
    // cannot trigger an unnecessary credential network request. Explicit
    // models.json SAP routes continue through the normal exchange path.
    if pi::provider_metadata::canonical_provider_id(provider)
        .is_some_and(|canonical| canonical == "sap-ai-core")
        && !pi::providers::model_fetch::provider_model_catalog_route_is_configured(provider)?
    {
        bail!(
            "provider {provider:?} has no built-in or models.json routing configuration for live model discovery"
        );
    }

    // Resolve the route before auth storage so keyless routes and routes with a
    // complete custom Authorization header cannot be delayed or rejected by an
    // unrelated auth.json lock. The plan keeps configured fallback credentials
    // lazy and reuses the already-resolved route headers for the actual request.
    let fetch_plan = pi::providers::prepare_provider_model_catalog_fetch(provider)?;
    let api_key = if fetch_plan.requires_runtime_api_key() {
        // Use the normal credential resolver: an explicit CLI override wins,
        // then stored OAuth/Bearer credentials, provider environment variables,
        // stored API keys, and supported external-CLI credentials.
        resolve_provider_api_key(provider, api_key_override).await?
    } else {
        String::new()
    };

    let catalog = fetch_plan.fetch(&api_key, refresh).await;

    let catalog = catalog.map_err(anyhow::Error::new)?;

    let used_static_fallback = matches!(
        catalog.source(),
        pi::providers::ModelCatalogSource::StaticFallback
    );

    if persist {
        if used_static_fallback {
            bail!(
                "Refusing to persist the static fallback for {provider:?}; \
                 configure provider credentials and retry a successful live fetch"
            );
        }
        let models_path = default_models_path(&Config::global_dir());
        let fetched_path = pi::providers::persist_provider_model_catalog(&models_path, &catalog)?;
        eprintln!(
            "Persisted {} models for {provider:?} to {}",
            catalog.models().len(),
            fetched_path.display()
        );
    }

    if catalog.models().is_empty() {
        bail!(
            "No models available for {provider:?}: live discovery failed and the static registry \
             has no matching entries. Check the provider name and credentials."
        );
    }

    if used_static_fallback {
        eprintln!(
            "Warning: live model discovery for {provider:?} was unavailable; \
             showing the static registry instead. Use --refresh-models to require a live result."
        );
    }

    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for id in catalog.models() {
        writeln!(out, "{id}")?;
    }
    out.flush()?;
    Ok(())
}

async fn resolve_provider_api_key(provider: &str, override_key: Option<&str>) -> Result<String> {
    resolve_provider_api_key_with_auth_path_and_env(
        provider,
        override_key,
        Config::auth_path(),
        |name| std::env::var(name).ok(),
    )
    .await
}

fn resolve_ambient_provider_api_key_with_env<F>(provider: &str, mut env: F) -> Option<String>
where
    F: FnMut(&str) -> Option<String>,
{
    let canonical_provider =
        pi::provider_metadata::canonical_provider_id(provider).unwrap_or(provider);
    let env_keys: &[&str] = match canonical_provider {
        // The remaining AWS variables are structured credential-chain inputs,
        // not standalone bearer tokens. Preserve AuthStorage's normal rule.
        "amazon-bedrock" => &["AWS_BEARER_TOKEN_BEDROCK"],
        // SAP's structured environment is exchanged by its provider-owned path.
        "sap-ai-core" => &[],
        _ => provider_metadata::provider_auth_env_keys(canonical_provider),
    };
    env_keys.iter().find_map(|name| {
        env(name).and_then(|value| {
            let value = value.trim();
            (!value.is_empty()).then(|| value.to_string())
        })
    })
}

async fn resolve_provider_api_key_with_auth_path_and_env<F>(
    provider: &str,
    override_key: Option<&str>,
    auth_path: PathBuf,
    ambient_env: F,
) -> Result<String>
where
    F: FnMut(&str) -> Option<String>,
{
    if let Some(key) = override_key.map(str::trim).filter(|key| !key.is_empty()) {
        if pi::provider_metadata::canonical_provider_id(provider)
            .is_some_and(|canonical| canonical == "sap-ai-core")
        {
            return Ok(pi::auth::resolve_sap_auth_candidate(key)
                .await?
                .unwrap_or_default());
        }
        return Ok(key.to_string());
    }
    match AuthStorage::load_with_lock_timeout_classified(
        auth_path,
        pi::auth::AUTH_RESOLUTION_LOCK_TIMEOUT,
    ) {
        Ok(mut auth) => {
            let requested_oauth_expired = matches!(
                auth.credential_status(provider),
                pi::auth::CredentialStatus::OAuthExpired { .. }
            );
            let refresh_error = if requested_oauth_expired {
                auth.refresh_expired_oauth_tokens().await.err()
            } else {
                None
            };
            let resolved = resolve_provider_api_key_from_auth(provider, &auth).await?;
            if resolved.trim().is_empty() {
                if let Some(error) = refresh_error {
                    return Err(anyhow::Error::new(error));
                }
            } else if refresh_error.is_some() {
                // Refresh processes all expiring stored OAuth entries. The requested provider may
                // still have refreshed successfully (or resolved through its next normal source)
                // even when an unrelated provider failed. Do not expose the aggregate refresh
                // diagnostic here because provider error bodies can contain credential material.
                tracing::warn!(
                    provider,
                    "one or more stored OAuth refreshes failed, but the requested model-catalog provider resolved successfully"
                );
            }
            Ok(resolved)
        }
        Err(failure @ pi::auth::AuthStorageLoadFailure::LockTimeout(_)) => {
            Err(anyhow::Error::new(failure.into_error()))
        }
        Err(pi::auth::AuthStorageLoadFailure::Other(error)) => {
            tracing::warn!(
                provider,
                error = %error,
                "stored provider credentials are unavailable; continuing model discovery without them"
            );
            if pi::provider_metadata::canonical_provider_id(provider)
                .is_some_and(|canonical| canonical == "sap-ai-core")
            {
                Ok(pi::auth::resolve_ambient_sap_auth_token()
                    .await?
                    .unwrap_or_default())
            } else {
                Ok(
                    resolve_ambient_provider_api_key_with_env(provider, ambient_env)
                        .unwrap_or_default(),
                )
            }
        }
    }
}

async fn resolve_provider_api_key_from_auth(provider: &str, auth: &AuthStorage) -> Result<String> {
    if pi::provider_metadata::canonical_provider_id(provider)
        .is_some_and(|canonical| canonical == "sap-ai-core")
    {
        return Ok(pi::auth::resolve_sap_auth_token(auth, None)
            .await?
            .unwrap_or_default());
    }

    if let Some(key) = auth
        .resolve_api_key(provider, None)
        .map(|key| key.trim().to_string())
        .filter(|key| !key.is_empty())
    {
        return Ok(key);
    }

    Ok(String::new())
}

struct ProviderListRow<'a> {
    id: &'a str,
    name: &'a str,
    aliases: &'a [&'a str],
    aliases_joined: String,
    env_keys: &'a [&'a str],
    env_joined: String,
    api: &'a str,
    caps: pi::provider::ProviderCapabilities,
    caps_summary: String,
}

fn format_providers_list(json_mode: bool) -> String {
    let mut rows: Vec<ProviderListRow<'_>> = PROVIDER_METADATA
        .iter()
        .map(|meta| {
            let display = meta.display_name.unwrap_or(meta.canonical_id);
            let aliases_joined = if meta.aliases.is_empty() {
                String::new()
            } else {
                meta.aliases.join(", ")
            };
            let env_joined = meta.auth_env_keys.join(", ");
            let api = meta.routing_defaults.map_or("-", |defaults| defaults.api);
            let caps = pi::providers::provider_capabilities_for_id(meta.canonical_id);
            let caps_summary = caps.summary();
            ProviderListRow {
                id: meta.canonical_id,
                name: display,
                aliases: meta.aliases,
                aliases_joined,
                env_keys: meta.auth_env_keys,
                env_joined,
                api,
                caps,
                caps_summary,
            }
        })
        .collect();
    rows.sort_by_key(|row| row.id);

    if json_mode {
        let entries: Vec<Value> = rows
            .iter()
            .map(|row| {
                json!({
                    "id": row.id,
                    "name": row.name,
                    "aliases": row.aliases,
                    "env_keys": row.env_keys,
                    "api": row.api,
                    "capabilities": row.caps.to_json(),
                })
            })
            .collect();
        return serde_json::to_string_pretty(&json!({ "providers": entries }))
            .unwrap_or_else(|_| "{\"providers\":[]}".to_string());
    }

    let id_w = rows.iter().map(|r| r.id.len()).max().unwrap_or(0).max(8);
    let name_w = rows.iter().map(|r| r.name.len()).max().unwrap_or(0).max(4);
    let alias_w = rows
        .iter()
        .map(|r| r.aliases_joined.len())
        .max()
        .unwrap_or(0)
        .max(7);
    let env_w = rows
        .iter()
        .map(|r| r.env_joined.len())
        .max()
        .unwrap_or(0)
        .max(8);
    let api_w = rows.iter().map(|r| r.api.len()).max().unwrap_or(0).max(3);
    let cap_w = rows
        .iter()
        .map(|r| r.caps_summary.len())
        .max()
        .unwrap_or(0)
        .max(12);

    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:<id_w$}  {:<name_w$}  {:<alias_w$}  {:<env_w$}  {:<api_w$}  {:<cap_w$}",
        "provider", "name", "aliases", "auth env", "api", "capabilities",
    );
    let _ = writeln!(
        out,
        "{:<id_w$}  {:<name_w$}  {:<alias_w$}  {:<env_w$}  {:<api_w$}  {:<cap_w$}",
        "-".repeat(id_w),
        "-".repeat(name_w),
        "-".repeat(alias_w),
        "-".repeat(env_w),
        "-".repeat(api_w),
        "-".repeat(cap_w),
    );
    for row in &rows {
        let _ = writeln!(
            out,
            "{:<id_w$}  {:<name_w$}  {:<alias_w$}  {:<env_w$}  {:<api_w$}  {:<cap_w$}",
            row.id, row.name, row.aliases_joined, row.env_joined, row.api, row.caps_summary
        );
    }
    let _ = writeln!(out, "\n{} providers available.", rows.len());
    out
}

fn list_providers(json_mode: bool) {
    let rendered = format_providers_list(json_mode);
    // Buffer all output to reduce write syscalls from O(rows) to O(1).
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    if json_mode {
        let _ = writeln!(out, "{rendered}");
    } else {
        let _ = out.write_all(rendered.as_bytes());
    }
    let _ = out.flush();
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SetupCredentialKind {
    ApiKey,
    OAuthPkce,
    OAuthDeviceFlow,
}

#[derive(Clone, Copy)]
struct ProviderChoice {
    provider: &'static str,
    label: &'static str,
    kind: SetupCredentialKind,
    env: &'static str,
}

const PROVIDER_CHOICES: &[ProviderChoice] = &[
    ProviderChoice {
        provider: "openai-codex",
        label: "OpenAI Codex (ChatGPT)",
        kind: SetupCredentialKind::OAuthPkce,
        env: "",
    },
    ProviderChoice {
        provider: "openai",
        label: "OpenAI",
        kind: SetupCredentialKind::ApiKey,
        env: "OPENAI_API_KEY",
    },
    ProviderChoice {
        provider: "anthropic",
        label: "Anthropic (Claude Code)",
        kind: SetupCredentialKind::OAuthPkce,
        env: "",
    },
    ProviderChoice {
        provider: "anthropic",
        label: "Anthropic (Claude API key)",
        kind: SetupCredentialKind::ApiKey,
        env: "ANTHROPIC_API_KEY",
    },
    ProviderChoice {
        provider: "kimi-for-coding",
        label: "Kimi for Coding",
        kind: SetupCredentialKind::OAuthDeviceFlow,
        env: "KIMI_API_KEY",
    },
    ProviderChoice {
        provider: "google-gemini-cli",
        label: "Google Cloud Code Assist",
        kind: SetupCredentialKind::OAuthPkce,
        env: "",
    },
    ProviderChoice {
        provider: "google",
        label: "Google Gemini",
        kind: SetupCredentialKind::ApiKey,
        env: "GOOGLE_API_KEY",
    },
    ProviderChoice {
        provider: "google-antigravity",
        label: "Google Antigravity",
        kind: SetupCredentialKind::OAuthPkce,
        env: "",
    },
    ProviderChoice {
        provider: "azure-openai",
        label: "Azure OpenAI",
        kind: SetupCredentialKind::ApiKey,
        env: "AZURE_OPENAI_API_KEY",
    },
    ProviderChoice {
        provider: "openrouter",
        label: "OpenRouter",
        kind: SetupCredentialKind::ApiKey,
        env: "OPENROUTER_API_KEY",
    },
    ProviderChoice {
        provider: "cohere",
        label: "Cohere",
        kind: SetupCredentialKind::ApiKey,
        env: "COHERE_API_KEY",
    },
    ProviderChoice {
        provider: "groq",
        label: "Groq",
        kind: SetupCredentialKind::ApiKey,
        env: "GROQ_API_KEY",
    },
    ProviderChoice {
        provider: "deepseek",
        label: "DeepSeek",
        kind: SetupCredentialKind::ApiKey,
        env: "DEEPSEEK_API_KEY",
    },
    ProviderChoice {
        provider: "mistral",
        label: "Mistral AI",
        kind: SetupCredentialKind::ApiKey,
        env: "MISTRAL_API_KEY",
    },
];

fn provider_choice_default_for_provider(provider: &str) -> Option<ProviderChoice> {
    let canonical = provider_metadata::canonical_provider_id(provider).unwrap_or(provider);
    PROVIDER_CHOICES
        .iter()
        .copied()
        .find(|choice| choice.provider.eq_ignore_ascii_case(canonical))
}

fn provider_choice_from_token(token: &str) -> Option<ProviderChoice> {
    let raw = token.trim();
    let normalized = raw.to_ascii_lowercase();
    let (first, rest) = normalized
        .split_once(char::is_whitespace)
        .map_or((normalized.as_str(), ""), |(a, b)| (a, b.trim()));
    let wants_oauth = rest.contains("oauth");
    let wants_key = rest.contains("key") || rest.contains("api");

    let select_choice_for_provider = |provider: &str| -> Option<ProviderChoice> {
        let canonical = provider_metadata::canonical_provider_id(provider).unwrap_or(provider);

        if (wants_oauth || wants_key)
            && let Some(found) = PROVIDER_CHOICES.iter().copied().find(|choice| {
                choice.provider.eq_ignore_ascii_case(canonical)
                    && ((wants_oauth
                        && matches!(
                            choice.kind,
                            SetupCredentialKind::OAuthPkce | SetupCredentialKind::OAuthDeviceFlow
                        ))
                        || (wants_key && matches!(choice.kind, SetupCredentialKind::ApiKey)))
            })
        {
            return Some(found);
        }

        provider_choice_default_for_provider(canonical)
    };

    // Try numbered choice first (1-N).
    if let Ok(num) = first.parse::<usize>() {
        if num >= 1 && num <= PROVIDER_CHOICES.len() {
            return Some(PROVIDER_CHOICES[num - 1]);
        }
        return None;
    }

    // Try exact match against listed labels.
    for choice in PROVIDER_CHOICES {
        if normalized.eq(&choice.label.to_ascii_lowercase()) {
            return Some(*choice);
        }
    }
    if let Some(found) = select_choice_for_provider(first) {
        return Some(found);
    }

    // Common nicknames.
    match first {
        "codex" | "chatgpt" | "gpt" => return select_choice_for_provider("openai-codex"),
        "claude" => return select_choice_for_provider("anthropic"),
        "gemini" => return select_choice_for_provider("google"),
        "kimi" => return select_choice_for_provider("kimi-for-coding"),
        _ => {}
    }

    // Fall back to provider_metadata registry for any canonical ID or alias.
    let meta = provider_metadata::provider_metadata(first)?;
    let canonical = meta.canonical_id;
    if let Some(found) = select_choice_for_provider(canonical) {
        return Some(found);
    }

    // Otherwise, fall back to API-key style with whatever env var hint we have.
    Some(ProviderChoice {
        provider: canonical,
        label: canonical,
        kind: SetupCredentialKind::ApiKey,
        env: meta.auth_env_keys.first().copied().unwrap_or(""),
    })
}

#[allow(clippy::too_many_lines)]
async fn run_first_time_setup(
    startup_error: &StartupError,
    auth: &mut AuthStorage,
    cli: &mut cli::Cli,
    models_path: &Path,
    selected_model: Option<&ModelEntry>,
) -> Result<bool> {
    let console = PiConsole::new();

    console.render_rule(Some("Welcome to Pi"));
    match startup_error {
        StartupError::NoModelsAvailable { .. } => {
            console.print_markup("[bold]No authenticated models are available yet.[/]\n");
        }
        StartupError::MissingApiKey { provider } => {
            console.print_markup(&format!(
                "[bold]Missing credentials for provider:[/] {provider}\n"
            ));
        }
    }
    console.print_markup("Let’s authenticate.\n\n");

    let provider_hint = match startup_error {
        StartupError::MissingApiKey { provider } => provider_choice_from_token(provider),
        StartupError::NoModelsAvailable { .. } => {
            provider_choice_default_for_provider("openai-codex")
        }
    }
    .or_else(|| Some(PROVIDER_CHOICES[0]));

    console.print_markup("[bold]Choose a provider:[/]\n");
    for (idx, provider) in PROVIDER_CHOICES.iter().enumerate() {
        let is_default = provider_hint.is_some_and(|hint| {
            hint.provider.eq(provider.provider) && hint.kind.eq(&provider.kind)
        });
        let default_marker = if is_default { " [dim](default)[/]" } else { "" };
        let method = match provider.kind {
            SetupCredentialKind::ApiKey => "API key",
            SetupCredentialKind::OAuthPkce => "OAuth",
            SetupCredentialKind::OAuthDeviceFlow => "OAuth (device flow)",
        };
        let hint = if provider.env.trim().is_empty() {
            method.to_string()
        } else {
            format!("{method}  {}", provider.env)
        };
        console.print_markup(&format!(
            "  [cyan]{})[/] {}  [dim]{}[/]{}\n",
            idx + 1,
            provider.label,
            hint,
            default_marker
        ));
    }
    let num_choices = PROVIDER_CHOICES.len();
    console.print_markup(&format!(
        "  [cyan]{})[/] Custom provider via models.json\n",
        num_choices + 1
    ));
    console.print_markup(&format!("  [cyan]{})[/] Exit setup\n\n", num_choices + 2));
    console
        .print_markup("[dim]Or type any provider name (e.g., deepseek, cerebras, ollama).[/]\n\n");

    let custom_num = (num_choices + 1).to_string();
    let exit_num = (num_choices + 2).to_string();
    let provider = loop {
        let prompt = provider_hint.map_or_else(
            || format!("Select 1-{} or provider name: ", num_choices + 2),
            |default_provider| {
                format!(
                    "Select 1-{} or name (Enter for {}): ",
                    num_choices + 2,
                    default_provider.label
                )
            },
        );
        let Some(input) = prompt_line(&prompt)? else {
            console.render_warning("Setup cancelled (no input).");
            return Ok(false);
        };
        let normalized = input.trim().to_lowercase();
        if normalized.is_empty() {
            if let Some(default_provider) = provider_hint {
                break default_provider;
            }
            continue;
        }
        if normalized.eq(&custom_num) || normalized.eq("custom") || normalized.eq("models") {
            console.render_info(&format!(
                "Create models.json at {} and restart Pi.",
                models_path.display()
            ));
            return Ok(false);
        }
        if normalized.eq(&exit_num)
            || normalized.eq("q")
            || normalized.eq("quit")
            || normalized.eq("exit")
        {
            console.render_warning("Setup cancelled.");
            return Ok(false);
        }
        if let Some(provider) = provider_choice_from_token(&normalized) {
            break provider;
        }
        console.render_warning("Unrecognized choice. Please try again.");
    };

    let credential = match provider.kind {
        SetupCredentialKind::ApiKey => {
            console.print_markup("Paste your API key (input will be visible):\n");
            let Some(raw_key) = prompt_line("API key: ")? else {
                console.render_warning("Setup cancelled (no input).");
                return Ok(false);
            };
            let key = raw_key.trim();
            if key.is_empty() {
                console.render_warning("No API key entered. Setup cancelled.");
                return Ok(false);
            }

            AuthCredential::ApiKey {
                key: key.to_string(),
            }
        }
        SetupCredentialKind::OAuthPkce => {
            let start = match provider.provider {
                "openai-codex" => pi::auth::start_openai_codex_oauth()?,
                "anthropic" => pi::auth::start_anthropic_oauth()?,
                "google-gemini-cli" => pi::auth::start_google_gemini_cli_oauth()?,
                "google-antigravity" => pi::auth::start_google_antigravity_oauth()?,
                _ => {
                    console.render_warning(&format!(
                        "OAuth login is not supported for {} in this setup flow. Start Pi and run /login {} instead.",
                        provider.provider, provider.provider
                    ));
                    return Ok(false);
                }
            };

            if start.provider.eq("anthropic") {
                console.render_warning(
                    "Anthropic OAuth (Claude Code consumer account) is no longer recommended.\n\
Using consumer OAuth tokens outside the official client may violate Anthropic's consumer Terms of Service and can\n\
result in account suspension/ban. Prefer using an Anthropic API key (ANTHROPIC_API_KEY) instead.",
                );
            }

            // Use the pre-bound callback server when the provider already
            // created one (e.g. Copilot/GitLab with random port).  Otherwise
            // start a new one for localhost redirect URIs (issue #22).
            let callback_server = start.callback_server.or_else(|| {
                start
                    .redirect_uri
                    .as_deref()
                    .filter(|uri| pi::auth::redirect_uri_needs_callback_server(uri))
                    .and_then(|uri| match pi::auth::start_oauth_callback_server(uri) {
                        Ok(server) => {
                            tracing::info!(port = server.port, "OAuth callback server listening");
                            Some(server)
                        }
                        Err(e) => {
                            tracing::warn!("Failed to start OAuth callback server: {e}");
                            None
                        }
                    })
            });

            let has_callback = callback_server.is_some();
            if has_callback {
                console.print_markup(&format!(
                    "[bold]OAuth login:[/] {}\n\n\
                     Open this URL:\n{}\n\n\
                     Listening for callback on port {}...\n\
                     Complete authorization in your browser — Pi will continue automatically.\n\
                     (Or paste the callback URL / authorization code manually.)\n",
                    start.provider,
                    start.url,
                    callback_server.as_ref().unwrap().port,
                ));
            } else {
                console.print_markup(&format!(
                    "[bold]OAuth login:[/] {}\n\nOpen this URL:\n{}\n\n{}\n",
                    start.provider,
                    start.url,
                    start.instructions.as_deref().unwrap_or_default()
                ));
            }

            // Race between the callback server (browser redirect) and manual paste.
            let code_input = if let Some(server) = callback_server {
                // Use a background thread to wait for the callback so we can
                // also accept manual paste from stdin.
                let (manual_tx, manual_rx) = std::sync::mpsc::channel::<String>();
                let prompt_thread = std::thread::spawn(move || {
                    if let Ok(Some(line)) =
                        prompt_line("Paste callback URL or code (or wait for browser): ")
                    {
                        let _ = manual_tx.send(line);
                    }
                });

                // Wait for whichever source delivers first.
                let code = loop {
                    // Check callback server (non-blocking).
                    if let Ok(path) = server.rx.try_recv() {
                        // Convert "/auth/callback?code=abc&state=xyz" to a full
                        // URL that parse_oauth_code_input can handle.
                        let full_url = format!("http://localhost{path}");
                        break full_url;
                    }
                    // Check manual input (non-blocking).
                    if let Ok(line) = manual_rx.try_recv() {
                        break line;
                    }
                    sleep_with_current_timer(std::time::Duration::from_millis(50)).await;
                };

                // Don't wait for the prompt thread — it will exit on its own
                // or when stdin closes.
                drop(prompt_thread);
                code
            } else {
                let Some(line) = prompt_line("Paste callback URL or code: ")? else {
                    console.render_warning("Setup cancelled (no input).");
                    return Ok(false);
                };
                line
            };

            let code_input = code_input.trim();
            if code_input.is_empty() {
                console.render_warning("No authorization code provided. Setup cancelled.");
                return Ok(false);
            }

            match start.provider.as_str() {
                "openai-codex" => {
                    pi::auth::complete_openai_codex_oauth(code_input, &start.verifier).await?
                }
                "anthropic" => {
                    pi::auth::complete_anthropic_oauth(code_input, &start.verifier).await?
                }
                "google-gemini-cli" => {
                    pi::auth::complete_google_gemini_cli_oauth(code_input, &start.verifier).await?
                }
                "google-antigravity" => {
                    pi::auth::complete_google_antigravity_oauth(code_input, &start.verifier).await?
                }
                other => {
                    console.render_warning(&format!(
                        "OAuth completion not supported for {other}. Setup cancelled."
                    ));
                    return Ok(false);
                }
            }
        }
        SetupCredentialKind::OAuthDeviceFlow => {
            if provider.provider.ne("kimi-for-coding") {
                console.render_warning(&format!(
                    "Device-flow login not supported for {} in this setup flow. Start Pi and run /login {} instead.",
                    provider.provider, provider.provider
                ));
                return Ok(false);
            }

            let device = pi::auth::start_kimi_code_device_flow().await?;
            let verification_url = device
                .verification_uri_complete
                .clone()
                .unwrap_or_else(|| device.verification_uri.clone());
            console.print_markup(&format!(
                "[bold]OAuth login:[/] kimi-for-coding\n\n\
Open this URL:\n{verification_url}\n\n\
If prompted, enter this code: {}\n\
Code expires in {} seconds.\n",
                device.user_code, device.expires_in
            ));

            let start = std::time::Instant::now();
            loop {
                let elapsed = start.elapsed().as_secs();
                if elapsed >= device.expires_in {
                    console.render_warning("Device code expired. Run setup again.");
                    return Ok(false);
                }

                let Some(input) = prompt_line("Press Enter to poll (or type q to cancel): ")?
                else {
                    console.render_warning("Setup cancelled (no input).");
                    return Ok(false);
                };
                if input.trim().eq_ignore_ascii_case("q") {
                    console.render_warning("Setup cancelled.");
                    return Ok(false);
                }

                match pi::auth::poll_kimi_code_device_flow(&device.device_code).await {
                    pi::auth::DeviceFlowPollResult::Success(cred) => break cred,
                    pi::auth::DeviceFlowPollResult::Pending => {
                        console.render_info("Authorization still pending. Complete the browser step and poll again.");
                    }
                    pi::auth::DeviceFlowPollResult::SlowDown => {
                        console.render_info("Authorization server asked to slow down. Wait a few seconds and poll again.");
                    }
                    pi::auth::DeviceFlowPollResult::Expired => {
                        console.render_warning("Device code expired. Run setup again.");
                        return Ok(false);
                    }
                    pi::auth::DeviceFlowPollResult::AccessDenied => {
                        console.render_warning("Access denied. Run setup again.");
                        return Ok(false);
                    }
                    pi::auth::DeviceFlowPollResult::Error(err) => {
                        console.render_warning(&format!("OAuth polling failed: {err}"));
                        return Ok(false);
                    }
                }
            }
        }
    };

    finish_first_time_setup(auth, cli, provider, credential, selected_model).await?;

    let saved_label = match provider.kind {
        SetupCredentialKind::ApiKey => "API key",
        SetupCredentialKind::OAuthPkce | SetupCredentialKind::OAuthDeviceFlow => {
            "OAuth credentials"
        }
    };
    console.render_success(&format!(
        "Saved {label} for {provider} to {path}",
        label = saved_label,
        provider = provider.provider,
        path = Config::auth_path().display()
    ));
    console.render_info("Continuing startup...");
    Ok(true)
}

/// Save the selected credential before changing the next startup destination.
/// Reuse the model identity already resolved by startup: a CLI model can be a
/// provider-qualified spec, a native alias, or a literal ID containing slashes.
/// Implicit choices and provider switches return to the ordinary default-model
/// resolver instead of pinning a second, eventually stale setup-only default.
async fn finish_first_time_setup(
    auth: &mut AuthStorage,
    cli: &mut cli::Cli,
    provider: ProviderChoice,
    credential: AuthCredential,
    selected_model: Option<&ModelEntry>,
) -> Result<()> {
    let explicit_model = selected_model
        .filter(|entry| {
            cli.model.is_some() && entry.model.provider.eq_ignore_ascii_case(provider.provider)
        })
        .map(|entry| entry.model.id.clone());
    let _ = auth.remove_provider_aliases(provider.provider);
    auth.set(provider.provider.to_string(), credential);
    auth.save_async().await?;

    cli.provider = Some(provider.provider.to_string());
    cli.model = explicit_model;
    Ok(())
}

fn filter_models_by_pattern<'a>(models: Vec<&'a ModelEntry>, pattern: &str) -> Vec<&'a ModelEntry> {
    models
        .into_iter()
        .filter(|entry| fuzzy_match_model_id(pattern, &entry.model.provider, &entry.model.id))
        .collect()
}

fn build_model_rows(
    models: &[&ModelEntry],
) -> Vec<(String, String, String, String, String, String)> {
    models
        .iter()
        .map(|entry| {
            let provider = entry.model.provider.clone();
            let model = entry.model.id.clone();
            let context = format_token_count(entry.model.context_window);
            let max_out = format_token_count(entry.model.max_tokens);
            let thinking = if entry.model.reasoning { "yes" } else { "no" }.to_string();
            let images = if entry.model.input.contains(&InputType::Image) {
                "yes"
            } else {
                "no"
            }
            .to_string();
            (provider, model, context, max_out, thinking, images)
        })
        .collect()
}

trait ModelTableRow {
    fn provider(&self) -> &str;
    fn model(&self) -> &str;
    fn context(&self) -> &str;
    fn max_out(&self) -> &str;
    fn thinking(&self) -> &str;
    fn images(&self) -> &str;
}

impl ModelTableRow for CachedModelRow {
    fn provider(&self) -> &str {
        &self.provider
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn context(&self) -> &str {
        &self.context
    }

    fn max_out(&self) -> &str {
        &self.max_out
    }

    fn thinking(&self) -> &str {
        &self.thinking
    }

    fn images(&self) -> &str {
        &self.images
    }
}

impl ModelTableRow for (String, String, String, String, String, String) {
    fn provider(&self) -> &str {
        &self.0
    }

    fn model(&self) -> &str {
        &self.1
    }

    fn context(&self) -> &str {
        &self.2
    }

    fn max_out(&self) -> &str {
        &self.3
    }

    fn thinking(&self) -> &str {
        &self.4
    }

    fn images(&self) -> &str {
        &self.5
    }
}

impl<T: ModelTableRow + ?Sized> ModelTableRow for &T {
    fn provider(&self) -> &str {
        (*self).provider()
    }

    fn model(&self) -> &str {
        (*self).model()
    }

    fn context(&self) -> &str {
        (*self).context()
    }

    fn max_out(&self) -> &str {
        (*self).max_out()
    }

    fn thinking(&self) -> &str {
        (*self).thinking()
    }

    fn images(&self) -> &str {
        (*self).images()
    }
}

fn write_model_table<R: ModelTableRow, W: Write>(out: &mut W, rows: &[R]) -> io::Result<()> {
    let headers = (
        "provider", "model", "context", "max-out", "thinking", "images",
    );

    let mut provider_w = headers.0.len();
    let mut model_w = headers.1.len();
    let mut context_w = headers.2.len();
    let mut max_out_w = headers.3.len();
    let mut thinking_w = headers.4.len();
    let mut images_w = headers.5.len();
    for row in rows {
        provider_w = provider_w.max(row.provider().len());
        model_w = model_w.max(row.model().len());
        context_w = context_w.max(row.context().len());
        max_out_w = max_out_w.max(row.max_out().len());
        thinking_w = thinking_w.max(row.thinking().len());
        images_w = images_w.max(row.images().len());
    }

    let (provider, model, context, max_out, thinking, images) = headers;
    writeln!(
        out,
        "{provider:<provider_w$}  {model:<model_w$}  {context:<context_w$}  {max_out:<max_out_w$}  {thinking:<thinking_w$}  {images:<images_w$}"
    )?;

    for row in rows {
        writeln!(
            out,
            "{provider:<provider_w$}  {model:<model_w$}  {context:<context_w$}  {max_out:<max_out_w$}  {thinking:<thinking_w$}  {images:<images_w$}",
            provider = row.provider(),
            model = row.model(),
            context = row.context(),
            max_out = row.max_out(),
            thinking = row.thinking(),
            images = row.images(),
        )?;
    }

    Ok(())
}

fn print_model_table<R: ModelTableRow>(rows: &[R]) {
    // Buffer all output to reduce write syscalls from O(rows) to O(1).
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let _ = write_model_table(&mut out, rows);
}

/// Interactive first-use workspace-trust prompt (GH #151). Returns
/// `Ok(true)` to trust; EOF and empty answers deny.
fn prompt_workspace_trust(
    surface: &pi::workspace_trust::WorkspaceTrustSurface,
) -> pi::PiResult<bool> {
    const MAX_LISTED_ENTRIES: usize = 10;

    eprintln!();
    eprintln!("This workspace declares project-local Pi configuration that can execute code:");
    eprintln!("  Workspace: {}", surface.workspace_display);
    if surface.has_project_settings {
        let noun = if surface.package_count == 1 {
            "package entry"
        } else {
            "package entries"
        };
        eprintln!(
            "  - .pi/settings.json (optional tool activation and {} {noun}; npm/git installs run lifecycle scripts)",
            surface.package_count
        );
    }
    if !surface.extension_entries.is_empty() {
        let noun = if surface.extension_entries.len() == 1 {
            "entry"
        } else {
            "entries"
        };
        eprintln!(
            "  - .pi/extensions ({} {noun}; JavaScript runs at session startup):",
            surface.extension_entries.len()
        );
        for entry in surface.extension_entries.iter().take(MAX_LISTED_ENTRIES) {
            eprintln!("      {entry}");
        }
        if surface.extension_entries.len() > MAX_LISTED_ENTRIES {
            eprintln!(
                "      ... and {} more",
                surface.extension_entries.len() - MAX_LISTED_ENTRIES
            );
        }
    }
    if !surface.agent_definition_entries.is_empty() {
        eprintln!(
            "  - project agent definitions ({}; profiles choose child tools, models, and instructions):",
            surface.agent_definition_entries.len()
        );
        for entry in surface
            .agent_definition_entries
            .iter()
            .take(MAX_LISTED_ENTRIES)
        {
            eprintln!("      {entry}");
        }
        if surface.agent_definition_entries.len() > MAX_LISTED_ENTRIES {
            eprintln!(
                "      ... and {} more",
                surface.agent_definition_entries.len() - MAX_LISTED_ENTRIES
            );
        }
    }
    if !surface.mcp_config_entries.is_empty() {
        let noun = if surface.mcp_config_entries.len() == 1 {
            "file"
        } else {
            "files"
        };
        eprintln!(
            "  - project MCP configuration ({} {noun}; trusted servers may execute or receive requests):",
            surface.mcp_config_entries.len()
        );
        for entry in surface.mcp_config_entries.iter().take(MAX_LISTED_ENTRIES) {
            eprintln!("      {entry}");
        }
        if surface.mcp_config_entries.len() > MAX_LISTED_ENTRIES {
            eprintln!(
                "      ... and {} more",
                surface.mcp_config_entries.len() - MAX_LISTED_ENTRIES
            );
        }
    }
    eprintln!(
        "Trusting is remembered for this content; changes to it re-prompt. Untrusted workspaces run with project-local configuration disabled."
    );
    loop {
        eprint!("Trust this workspace? [y/N] ");
        io::stderr().flush().map_err(pi::Error::from)?;
        let mut input = String::new();
        let bytes = io::stdin().read_line(&mut input).map_err(pi::Error::from)?;
        if bytes == 0 {
            return Ok(false);
        }
        match input.trim().to_ascii_lowercase().as_str() {
            "y" | "yes" => return Ok(true),
            "" | "n" | "no" => return Ok(false),
            _ => eprintln!("Please answer y or n."),
        }
    }
}

fn prompt_line(prompt: &str) -> Result<Option<String>> {
    print!("{prompt}");
    io::stdout().flush()?;
    let mut input = String::new();
    let bytes = io::stdin().read_line(&mut input)?;
    if bytes.eq(&0) {
        return Ok(None);
    }
    Ok(Some(input.trim().to_string()))
}

async fn export_session(input_path: &str, output_path: Option<&str>) -> Result<PathBuf> {
    let input = Path::new(input_path);
    if !input.exists() {
        bail!("File not found: {input_path}");
    }

    let session = Session::open(input_path).await?;
    let html = pi::app::render_session_html(&session)?;
    let output_path = output_path.map_or_else(|| default_export_path(input), PathBuf::from);

    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        asupersync::fs::create_dir_all(parent).await?;
    }
    asupersync::fs::write(&output_path, html).await?;
    Ok(output_path)
}

fn has_cli_api_key_override(api_key: Option<&str>) -> bool {
    api_key.is_some_and(|value| !value.trim().is_empty())
}

fn validate_startup_api_key_scope(cli: &cli::Cli, patterns: &[String]) -> Result<()> {
    // Nonempty scopes are validated against the final registry, after any
    // extension registration. A key alone must not select an arbitrary provider.
    if has_cli_api_key_override(cli.api_key.as_deref())
        && cli.provider.is_none()
        && cli.model.is_none()
        && patterns.is_empty()
    {
        bail!("--api-key requires a model to be specified via --provider/--model or --models");
    }
    Ok(())
}

/// Reject stale native OAuth credentials only after the final destination is
/// known. A pending extension pass may change both the model and its auth flow.
fn validate_startup_oauth_refresh(
    cli: &cli::Cli,
    refresh: &pi::auth::OAuthRefreshReport,
    selected_provider: &str,
    extension_bindings: &[ExtensionProviderBinding],
    extensions_pending: bool,
) -> Result<()> {
    if extensions_pending
        || has_cli_api_key_override(cli.api_key.as_deref())
        || extension_bindings.iter().any(|binding| {
            pi::provider_metadata::provider_ids_match(&binding.provider, selected_provider)
                && binding.oauth_config.is_some()
        })
    {
        return Ok(());
    }
    if let Some(failure) = refresh.failure_for(selected_provider) {
        return Err(anyhow::Error::new(pi::error::Error::auth(format!(
            "OAuth token refresh failed for: {} ({}) — run `pi auth login {}` to renew it",
            failure.provider, failure.error, failure.provider
        ))));
    }
    Ok(())
}

/// Whether startup should touch the stored OAuth credentials at all (gh #218).
///
/// An explicit `--api-key` for an explicit `--provider`/`--model` satisfies
/// the run's only credential need, so the store is left alone: no refresh
/// requests for providers the invocation never selected, and no dependence
/// on whatever a person logged into on this machine. Every other shape
/// (interactive default model, config-selected model, `--models` scopes)
/// may resolve a stored OAuth credential later, so it is refreshed up front.
fn startup_oauth_refresh_required(cli: &cli::Cli) -> bool {
    !(has_cli_api_key_override(cli.api_key.as_deref())
        && (cli.provider.is_some() || cli.model.is_some()))
}

fn rpc_available_models(registry: &ModelRegistry, cli_api_key: Option<&str>) -> Vec<ModelEntry> {
    if has_cli_api_key_override(cli_api_key) {
        registry.models().to_vec()
    } else {
        registry.get_available()
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_rpc_mode(
    session: AgentSession,
    cwd: PathBuf,
    resources: ResourceLoader,
    config: Config,
    available_models: Vec<ModelEntry>,
    scoped_models: Vec<pi::rpc::RpcScopedModel>,
    cli_api_key: Option<String>,
    auth: AuthStorage,
    runtime_handle: RuntimeHandle,
    ask_tool: Option<pi::ask::AskTool>,
) -> Result<()> {
    use futures::FutureExt;

    let (abort_handle, abort_signal) = AbortHandle::new();
    let abort_listener = abort_handle.clone();
    if let Err(err) = ctrlc::set_handler(move || {
        abort_listener.abort();
    }) {
        eprintln!("Warning: Failed to install Ctrl+C handler for RPC mode: {err}");
    }
    // From here on the RPC loop owns stdout; a later fatal error is a
    // run-phase record, not a startup one (gh #217).
    note_machine_stream_opened();
    let rpc_task = pi::rpc::run_stdio(
        session,
        pi::rpc::RpcOptions {
            working_directory: Some(cwd),
            config,
            resources,
            available_models,
            scoped_models,
            cli_api_key,
            auth,
            runtime_handle,
            ask_tool,
        },
    )
    .fuse();

    let signal_task = abort_signal.wait().fuse();

    futures::pin_mut!(rpc_task, signal_task);

    match futures::future::select(rpc_task, signal_task).await {
        futures::future::Either::Left((result, _)) => match result {
            Ok(()) => Ok(()),
            Err(err) => Err(anyhow::Error::new(err)),
        },
        futures::future::Either::Right(((), _)) => {
            // Signal received, return Ok to trigger main_impl's shutdown flush
            Ok(())
        }
    }
}

async fn run_acp_mode(options: pi::acp::AcpOptions) -> Result<()> {
    let (abort_handle, abort_signal) = AbortHandle::new();
    let abort_listener = abort_handle.clone();
    if let Err(err) = ctrlc::set_handler(move || {
        abort_listener.abort();
    }) {
        eprintln!("Warning: Failed to install Ctrl+C handler for ACP mode: {err}");
    }
    // ACP owns prompt persistence and final output delivery. A signal stops
    // its dispatcher, then waits for those owners instead of dropping them.
    pi::acp::run_stdio_with_shutdown(options, abort_signal)
        .await
        .map_err(anyhow::Error::new)
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
/// Resolution context for cross-model failover in print mode (bd-cv653.3.2):
/// the model pool, auth storage, and any CLI key override used to resolve
/// fallback-chain entries into concrete providers.
#[derive(Clone, Copy)]
struct FailoverResolution<'a> {
    available_models: &'a [ModelEntry],
    auth: &'a AuthStorage,
    cli_api_key: Option<&'a str>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrintCommand {
    Compact,
    Shake,
    Retry,
    Handoff,
}

impl PrintCommand {
    const fn name(self) -> &'static str {
        match self {
            Self::Compact | Self::Shake => "compact",
            Self::Retry => "retry",
            Self::Handoff => "handoff",
        }
    }
}

/// Inspect original argv bytes only. Resource expansion and piped/file input
/// never acquire command authority from their contents.
fn parse_print_command(input: &str, from_argument: bool) -> Result<Option<PrintCommand>> {
    if !from_argument {
        return Ok(None);
    }
    let input = input.trim();
    let (name, args) = input
        .split_once(char::is_whitespace)
        .map_or((input, ""), |(name, args)| (name, args.trim()));
    match (name, args) {
        ("/compact", "") => Ok(Some(PrintCommand::Compact)),
        ("/compact", "shake") => Ok(Some(PrintCommand::Shake)),
        ("/retry", "") => Ok(Some(PrintCommand::Retry)),
        ("/compact", _) => bail!("Print mode supports /compact or /compact shake"),
        ("/retry", _) => bail!("Print-mode /retry takes no arguments"),
        ("/handoff", args) => match print_handoff_focus(args) {
            None => bail!(
                "Print-mode /handoff takes only focus text; --report, --model and --import are terminal options. Use /handoff -- <focus> when the focus starts with '-'."
            ),
            Some(focus) if focus.len() > 4096 || focus.contains('\0') => {
                bail!("Handoff focus must fit 4096 bytes and contain no NUL")
            }
            Some(_) => Ok(Some(PrintCommand::Handoff)),
        },
        _ => Ok(None),
    }
}

/// The in-place focus of print-mode `/handoff`, read as the terminal reads
/// it: `--` escapes a focus that starts with '-', and any other option is
/// refused rather than sent to the model as focus text.
fn print_handoff_focus(args: &str) -> Option<&str> {
    let args = args.trim();
    let (first, rest) = args.split_once(char::is_whitespace).unwrap_or((args, ""));
    if first == "--" {
        Some(rest.trim())
    } else if first.starts_with('-') {
        None
    } else {
        Some(args)
    }
}

#[derive(Debug)]
struct PrintRequest {
    text: String,
    command: Option<PrintCommand>,
}

fn prepare_print_requests(
    messages: Vec<String>,
    first_is_piped: bool,
) -> Result<Vec<PrintRequest>> {
    messages
        .into_iter()
        .enumerate()
        .filter(|(_, message)| !message.trim().is_empty())
        .map(|(index, text)| {
            let command = parse_print_command(&text, !first_is_piped || index != 0)?;
            Ok(PrintRequest { text, command })
        })
        .collect()
}

fn validate_print_attachment_command(initial: &InitialMessage, first_is_piped: bool) -> Result<()> {
    if parse_print_command(&initial.keyword_scan_source, !first_is_piped)?.is_some() {
        bail!(
            "Print-mode session commands cannot consume @file attachments. Run the command separately so no attached content is discarded"
        );
    }
    Ok(())
}

fn print_input_required() -> anyhow::Error {
    pi::error::Error::validation(
        "No input provided. Use: pi -p \"your message\" or pipe input via stdin",
    )
    .into()
}

/// A completed event stream can still describe a failed or cancelled turn.
/// Every print surface must reject that outcome before admitting another prompt.
fn ensure_print_command_response(message: &AssistantMessage) -> Result<()> {
    match message.stop_reason {
        StopReason::Aborted => Err(pi::error::Error::Aborted.into()),
        StopReason::Error => bail!(
            "{}",
            message.error_message.as_deref().unwrap_or("Request error")
        ),
        _ => Ok(()),
    }
}

#[derive(Debug)]
enum PrintCommandOutcome {
    Compacted(Option<serde_json::Value>),
    Retry(pi::model::UserContent),
}

fn print_retry_input(content: pi::model::UserContent) -> PromptInput {
    // Stored input may contain expanded templates or generated attachment
    // wrappers. Replaying it cannot confer new authored-keyword authority.
    match content {
        pi::model::UserContent::Text(text) => PromptInput::Text {
            text,
            keyword_scan_source: Some(String::new()),
        },
        pi::model::UserContent::Blocks(content) => PromptInput::Content {
            content,
            keyword_scan_source: Some(String::new()),
        },
    }
}

#[derive(Default)]
struct PrintCompactionObservation {
    started: bool,
    result: Option<serde_json::Value>,
    failure: Option<String>,
}

/// Execute maintenance against the same live session as ordinary prompts.
/// Dropping a cancelled transaction retains the native persistence fence.
async fn execute_print_command(
    session: &mut AgentSession,
    command: PrintCommand,
    focus: &str,
    abort: &pi::agent::AbortSignal,
    on_event: impl Fn(AgentEvent) + Send + Sync + 'static,
) -> Result<PrintCommandOutcome> {
    if abort.is_aborted() {
        return Err(pi::error::Error::Aborted.into());
    }
    let observed = Arc::new(StdMutex::new(PrintCompactionObservation::default()));
    let capture = Arc::clone(&observed);
    let on_event = Arc::new(on_event);
    let forward = Arc::clone(&on_event);
    let event_handler = move |event: AgentEvent| {
        {
            let mut state = capture
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match &event {
                AgentEvent::AutoCompactionStart { .. }
                | AgentEvent::ManualCompactionStart { .. } => state.started = true,
                AgentEvent::AutoCompactionEnd {
                    result,
                    aborted,
                    error_message,
                    ..
                } => {
                    state.started = false;
                    state.result.clone_from(result);
                    state.failure = error_message
                        .clone()
                        .or_else(|| aborted.then(|| "Compaction cancelled".to_string()));
                }
                AgentEvent::ManualCompactionEnd {
                    result,
                    aborted,
                    skipped,
                    error_message,
                } => {
                    state.started = false;
                    state.result.clone_from(result);
                    state.failure = if *skipped == Some(true) {
                        None
                    } else {
                        error_message
                            .clone()
                            .or_else(|| aborted.then(|| "Compaction cancelled".to_string()))
                    };
                }
                _ => {}
            }
        }
        forward(event);
    };
    let operation = async {
        match command {
            PrintCommand::Retry => session
                .prepare_retry_content()
                .await
                .map(PrintCommandOutcome::Retry),
            PrintCommand::Compact | PrintCommand::Shake | PrintCommand::Handoff => {
                // A settings refusal, like "nothing to retry": exit 1, not usage.
                if command != PrintCommand::Handoff && !session.compaction_settings().enabled {
                    return Err(pi::error::Error::session(
                        "Compaction is disabled in the current session settings",
                    ));
                }
                if command == PrintCommand::Handoff {
                    session.handoff_now(focus, abort, event_handler).await?;
                } else if command == PrintCommand::Shake {
                    session.shake_now(event_handler).await?;
                } else {
                    session.compact_now(None, event_handler).await?;
                }
                let state = observed
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(error) = &state.failure {
                    return Err(pi::error::Error::session(error.clone()));
                }
                Ok(PrintCommandOutcome::Compacted(state.result.clone()))
            }
        }
    };
    let cancelled = abort.wait();
    futures::pin_mut!(operation, cancelled);
    match futures::future::select(cancelled, operation).await {
        futures::future::Either::Right((result, _)) => result.map_err(Into::into),
        futures::future::Either::Left(_) => {
            let started = observed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .started;
            // Manual compaction owns its terminal guard; dropping the operation
            // emits its one aborted end. Handoff still uses automatic events.
            if started && command == PrintCommand::Handoff {
                on_event(AgentEvent::AutoCompactionEnd {
                    result: None,
                    aborted: true,
                    will_retry: false,
                    error_message: Some("Compaction cancelled".to_string()),
                });
            }
            Err(pi::error::Error::Aborted.into())
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn run_print_mode(
    session: &mut AgentSession,
    mode: &str,
    initial: Option<InitialMessage>,
    messages: Vec<String>,
    first_message_is_piped: bool,
    resources: &ResourceLoader,
    runtime_handle: RuntimeHandle,
    config: &Config,
    approval_state: &pi::approval::ApprovalState,
    failover_ctx: Option<FailoverResolution<'_>>,
    wait_async: bool,
    max_time: Option<Duration>,
) -> Result<()> {
    let run_started = std::time::Instant::now();
    let owner_session_id = if wait_async {
        let cx = pi::agent_cx::AgentCx::for_request();
        Some(
            session
                .session
                .lock(cx.cx())
                .await
                .map_err(|err| anyhow::anyhow!(err.to_string()))?
                .header
                .id
                .clone(),
        )
    } else {
        None
    };
    let (abort_handle, abort_signal) = AbortHandle::new();
    let abort_listener = abort_handle.clone();
    if let Err(err) = ctrlc::set_handler(move || {
        abort_listener.abort();
    }) {
        eprintln!("Warning: Failed to install Ctrl+C handler: {err}");
    }

    let result = {
        let run = run_print_mode_inner(
            session,
            mode,
            initial,
            messages,
            first_message_is_piped,
            resources,
            runtime_handle,
            config,
            approval_state,
            failover_ctx,
            owner_session_id.as_deref(),
            max_time,
            run_started,
            &abort_signal,
        );
        let deadline = wait_for_print_background_deadline(
            run_started,
            if wait_async { max_time } else { None },
        );
        futures::pin_mut!(run, deadline);
        match futures::future::select(run, deadline).await {
            futures::future::Either::Left((result, _)) => result,
            futures::future::Either::Right(((), remaining_run)) => {
                // The deadline also covers the original prompt and retry
                // backoff. Let cancellation close and save any active turn
                // before tearing down this session's supervised jobs.
                abort_handle.abort();
                let _ = remaining_run.await;
                Err(print_background_deadline_error())
            }
        }
    };
    match (owner_session_id.as_deref(), result) {
        (Some(owner_session_id), Err(error)) => {
            Err(match pi::jobs::kill_session(owner_session_id).await {
                Ok(()) => error,
                Err(cleanup_error) => error.context(format!(
                    "background job cleanup was incomplete: {cleanup_error}"
                )),
            })
        }
        (_, result) => result,
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn run_print_mode_inner(
    session: &mut AgentSession,
    mode: &str,
    initial: Option<InitialMessage>,
    messages: Vec<String>,
    first_message_is_piped: bool,
    resources: &ResourceLoader,
    runtime_handle: RuntimeHandle,
    config: &Config,
    approval_state: &pi::approval::ApprovalState,
    failover_ctx: Option<FailoverResolution<'_>>,
    owner_session_id: Option<&str>,
    max_time: Option<Duration>,
    run_started: std::time::Instant,
    abort_signal: &pi::agent::AbortSignal,
) -> Result<()> {
    if mode.ne("text") && mode.ne("json") {
        bail!("Unknown mode: {mode}");
    }
    if let Some(initial) = &initial {
        validate_print_attachment_command(initial, first_message_is_piped)?;
    }
    let messages = prepare_print_requests(messages, first_message_is_piped && initial.is_none())?;

    if mode.eq("json") {
        let cx = pi::agent_cx::AgentCx::for_request();
        let session = session
            .session
            .lock(cx.cx())
            .await
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        write_print_line(&serde_json::to_string(&session.header)?);
        note_machine_stream_opened();
    }
    if initial.is_none() && messages.is_empty() {
        return Err(print_input_required());
    }

    let text_stream_state = Arc::new(StdMutex::new(PrintTextStreamState::default()));
    let extensions = session.extensions.as_ref().map(|r| r.manager().clone());
    let emit_json_events = mode.eq("json");
    let stream_text_events = mode.eq("text");
    let runtime_for_events = runtime_handle.clone();
    let text_stream_state_for_events = Arc::clone(&text_stream_state);
    let make_event_handler = move || {
        let extensions = extensions.clone();
        let runtime_for_events = runtime_for_events.clone();
        let text_stream_state = Arc::clone(&text_stream_state_for_events);
        let coalescer = extensions
            .as_ref()
            .map(|m| pi::extensions::EventCoalescer::new(m.clone()));
        move |event: AgentEvent| {
            if !emit_json_events && let AgentEvent::CostWarning { message, .. } = &event {
                eprintln!("{message}");
            }
            if emit_json_events {
                emit_json_event(&event);
            } else if stream_text_events {
                let mut guard = text_stream_state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(text) = accepted_interim_text(&event) {
                    if emit_text_delta(&format!("\n{text}\n\n")).is_ok() {
                        // This is visible output for retry admission, but it
                        // must not suppress a final answer from a provider
                        // that returns a complete message without deltas.
                        guard.emitted_interim = true;
                        guard.ends_with_newline = true;
                    }
                } else if let Some(delta) = streamed_text_delta(&event)
                    && emit_text_delta(delta).is_ok()
                {
                    guard.observe_delta(delta);
                }
            }
            // Route non-lifecycle events through the coalescer for
            // batched/coalesced dispatch with lazy serialization.
            if let Some(coal) = &coalescer {
                coal.dispatch_agent_event_lazy(&event, &runtime_for_events);
            }
        }
    };
    let mut initial = initial;
    if let Some(ref mut initial) = initial {
        let generated_prefix = initial
            .text
            .strip_suffix(&initial.keyword_scan_source)
            .unwrap_or(&initial.text)
            .to_string();
        let expanded_source = resources.expand_input(&initial.keyword_scan_source);
        initial.text = generated_prefix + &expanded_source;
    }

    if initial.is_none() && messages.is_empty() {
        return Err(print_input_required());
    }

    let retry_enabled = config.retry_enabled();
    let max_retries = config.retry_max_retries();
    let is_json = mode.eq("json");
    let mut sent_prompts = 0usize;
    let mut completed_agent_turn = false;
    // Lives across every prompt in this process (bd-gm481.1): what the chain
    // started from, what is installed now, when the cooldown began, and where
    // the walk left off. Previously all of this was per-prompt, so a sequence
    // that failed over never came back and restarted the chain each time.
    let mut failover_state = {
        let cx = pi::agent_cx::AgentCx::for_request();
        let inner = session.session.lock(cx.cx()).await.ok();
        inner.as_deref().map_or_else(
            || PrintFailoverState::new(config),
            |s| {
                PrintFailoverState::reconstruct_from_session(
                    s,
                    config.failover_cooldown_secs(),
                    chrono::Utc::now(),
                )
            },
        )
    };

    let _ =
        maybe_restore_print_primary(session, &mut failover_state, failover_ctx, is_json).await?;

    if let Some(initial) = initial {
        let content = pi::app::build_initial_content(&initial);
        reset_print_text_stream_state(&text_stream_state);
        let message = match run_print_prompt_with_retry(
            session,
            config,
            abort_signal,
            &make_event_handler,
            retry_enabled,
            max_retries,
            is_json,
            &text_stream_state,
            PromptInput::Content {
                content,
                keyword_scan_source: Some(initial.keyword_scan_source),
            },
            failover_ctx,
            &mut failover_state,
        )
        .await
        {
            Ok(message) => message,
            Err(err) => {
                if approval_state.surface_was_unavailable() {
                    flush_stdout()?;
                    return Err(anyhow::Error::new(ApprovalSurfaceUnavailable));
                }
                flush_stdout()?;
                return Err(err);
            }
        };
        sent_prompts = sent_prompts.saturating_add(1);
        completed_agent_turn = true;
        let text_finish = if mode.eq("text") {
            finish_print_text_response(
                &message,
                snapshot_print_text_stream_state(&text_stream_state),
                config,
            )
        } else {
            Ok(())
        };
        if approval_state.surface_was_unavailable() {
            flush_stdout()?;
            return Err(anyhow::Error::new(ApprovalSurfaceUnavailable));
        }
        text_finish?;
        if let Err(err) = ensure_print_command_response(&message) {
            flush_stdout()?;
            return Err(err);
        }
    }

    for request in messages {
        let retry_command = request.command == Some(PrintCommand::Retry);
        // Cooldown restoration (bd-gm481.1) is a between-prompt lifecycle: the
        // previous prompt's turn is finished and its `FailoverEnd
        // { restoredPrimary: false }` already closed, so this can open and
        // close its own `restoredPrimary: true` without interleaving.
        //
        // An unavailable or stale primary leaves the fallback installed. A
        // failed durable transition stops the invocation before another user
        // message, tool or provider request can be admitted.
        // `FailoverEnd` reports a restoration only after it commits.
        // `print_failover_walk_skips_current_keyless_and_duplicate_entries`
        // covers the refusals, which is where the return value earns its keep.
        let _restored =
            maybe_restore_print_primary(session, &mut failover_state, failover_ctx, is_json)
                .await?;
        let input = if let Some(command) = request.command {
            let args = request
                .text
                .trim()
                .split_once(char::is_whitespace)
                .map_or("", |(_, args)| args.trim());
            let focus = if command == PrintCommand::Handoff {
                print_handoff_focus(args).unwrap_or_default()
            } else {
                args
            };
            let outcome =
                execute_print_command(session, command, focus, abort_signal, make_event_handler())
                    .await?;
            match outcome {
                PrintCommandOutcome::Compacted(result) => {
                    sent_prompts = sent_prompts.saturating_add(1);
                    if is_json {
                        write_print_line(&serde_json::to_string(&serde_json::json!({
                            "type": "command_result",
                            "command": command.name(),
                            "success": true,
                            "data": { "changed": result.is_some(), "result": result }
                        }))?);
                    } else {
                        write_print_line(if command == PrintCommand::Handoff {
                            "Context handed off and compacted in place."
                        } else if result.is_some() {
                            "Compacted conversation."
                        } else {
                            "Nothing to compact in the selected session."
                        });
                    }
                    continue;
                }
                PrintCommandOutcome::Retry(content) => {
                    if is_json {
                        write_print_line(&serde_json::to_string(&serde_json::json!({
                            "type": "command_start",
                            "command": command.name(),
                            "data": { "rerunning": true }
                        }))?);
                    }
                    print_retry_input(content)
                }
            }
        } else {
            let text = resources.expand_input(&request.text);
            if text.trim().is_empty() {
                continue;
            }
            PromptInput::Text {
                text,
                keyword_scan_source: Some(request.text),
            }
        };
        reset_print_text_stream_state(&text_stream_state);
        let response = match run_print_prompt_with_retry(
            session,
            config,
            abort_signal,
            &make_event_handler,
            retry_enabled,
            max_retries,
            is_json,
            &text_stream_state,
            input,
            failover_ctx,
            &mut failover_state,
        )
        .await
        {
            Ok(response) => response,
            Err(err) => {
                if approval_state.surface_was_unavailable() {
                    flush_stdout()?;
                    return Err(anyhow::Error::new(ApprovalSurfaceUnavailable));
                }
                flush_stdout()?;
                return Err(err);
            }
        };
        sent_prompts = sent_prompts.saturating_add(1);
        completed_agent_turn = true;
        let text_finish = if mode.eq("text") {
            finish_print_text_response(
                &response,
                snapshot_print_text_stream_state(&text_stream_state),
                config,
            )
        } else {
            Ok(())
        };
        if approval_state.surface_was_unavailable() {
            flush_stdout()?;
            return Err(anyhow::Error::new(ApprovalSurfaceUnavailable));
        }
        text_finish?;
        if let Err(err) = ensure_print_command_response(&response) {
            flush_stdout()?;
            return Err(err);
        }
        if retry_command && is_json {
            write_print_line(&serde_json::to_string(&serde_json::json!({
                "type": "command_result", "command": "retry", "success": true
            }))?);
        }
    }

    if sent_prompts.eq(&0) {
        return Err(pi::error::Error::validation("No messages were sent").into());
    }

    if let Some(owner_session_id) = owner_session_id
        && completed_agent_turn
        && !approval_state.surface_was_unavailable()
    {
        // Keep the same session and completion delivery path as an ordinary
        // tool-loop follow-up. A wake turn may start more jobs, so an empty
        // queue only ends the run once the owner's registry is also idle.
        let drain_result = async {
            loop {
                if abort_signal.is_aborted() {
                    return Err(pi::error::Error::Aborted.into());
                }
                ensure_print_background_owner(session, owner_session_id).await?;
                let staged = session.stage_pending_job_follow_up().await;
                if !staged && !pi::jobs::has_pending_work(owner_session_id)? {
                    return Ok(());
                }
                let remaining_time =
                    max_time.map(|budget| budget.saturating_sub(run_started.elapsed()));
                if remaining_time.is_some_and(|remaining| remaining.is_zero()) {
                    return Err(print_background_deadline_error());
                }
                if !staged {
                    sleep_with_current_timer(Duration::from_millis(50)).await;
                    continue;
                }
                let _ = maybe_restore_print_primary(
                    session,
                    &mut failover_state,
                    failover_ctx,
                    is_json,
                )
                .await?;
                ensure_print_background_owner(session, owner_session_id).await?;
                reset_print_text_stream_state(&text_stream_state);
                let response = match run_print_prompt_with_retry(
                    session,
                    config,
                    abort_signal,
                    &make_event_handler,
                    retry_enabled,
                    max_retries,
                    is_json,
                    &text_stream_state,
                    PromptInput::JobFollowUp {
                        remaining_time: max_time
                            .map(|budget| budget.saturating_sub(run_started.elapsed())),
                    },
                    failover_ctx,
                    &mut failover_state,
                )
                .await
                {
                    Ok(response) => response,
                    Err(err) => {
                        if approval_state.surface_was_unavailable() {
                            flush_stdout()?;
                            return Err(anyhow::Error::new(ApprovalSurfaceUnavailable));
                        }
                        flush_stdout()?;
                        return Err(err);
                    }
                };
                let text_finish = if mode.eq("text") {
                    finish_print_text_response(
                        &response,
                        snapshot_print_text_stream_state(&text_stream_state),
                        config,
                    )
                } else {
                    Ok(())
                };
                if approval_state.surface_was_unavailable() {
                    flush_stdout()?;
                    return Err(anyhow::Error::new(ApprovalSurfaceUnavailable));
                }
                text_finish?;
                ensure_print_command_response(&response)?;
            }
        }
        .await;
        if let Err(error) = drain_result {
            if mode.eq("text") {
                emit_trailing_print_newline(snapshot_print_text_stream_state(&text_stream_state))?;
            }
            return Err(error);
        }
    }

    flush_stdout()?;
    // gh #224: the turn may have "completed" having had every tool call denied
    // for want of a surface that could approve it. Flush the stream first so a
    // JSON host still receives the whole transcript, then fail: the caller gets
    // a distinct exit code, a stderr explanation, and the machine-readable
    // error record, instead of an exit-0 run that quietly did nothing.
    if approval_state.surface_was_unavailable() {
        return Err(anyhow::Error::new(ApprovalSurfaceUnavailable));
    }
    Ok(())
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct PrintTextStreamState {
    streamed_text: bool,
    emitted_interim: bool,
    ends_with_newline: bool,
}

impl PrintTextStreamState {
    fn observe_delta(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        self.streamed_text = true;
        self.ends_with_newline = delta.ends_with('\n');
    }

    const fn should_render_final_message(self) -> bool {
        !self.streamed_text
    }

    const fn can_retry(self, is_json: bool) -> bool {
        is_json || (!self.streamed_text && !self.emitted_interim)
    }

    const fn needs_trailing_newline(self) -> bool {
        self.streamed_text && !self.ends_with_newline
    }
}

fn accepted_interim_text(event: &AgentEvent) -> Option<&str> {
    match event {
        AgentEvent::ToolExecutionEnd {
            tool_name,
            result,
            is_error: false,
            ..
        } if tool_name == "write" => pi::tools::interim_response_text(result),
        _ => None,
    }
}

const fn streamed_text_delta(event: &AgentEvent) -> Option<&str> {
    match event {
        AgentEvent::MessageUpdate {
            assistant_message_event: pi::model::AssistantMessageEvent::TextDelta { delta, .. },
            ..
        } => Some(delta.as_str()),
        _ => None,
    }
}

/// End the run quietly when the failure is only that nobody is reading.
///
/// The text half of what [`write_print_line`] does for `--mode json`: a reader
/// that closed the pipe (`pi -p "..." | head -1`) is not an error, and pi must
/// not turn it into one. Every other I/O failure is left to the caller.
fn exit_if_stdout_closed(err: &io::Error) {
    if err.kind() == io::ErrorKind::BrokenPipe {
        std::process::exit(EXIT_CODE_STDOUT_CLOSED);
    }
}

fn flush_stdout() -> io::Result<()> {
    io::stdout().flush().inspect_err(exit_if_stdout_closed)
}

fn emit_text_delta(delta: &str) -> io::Result<()> {
    let stdout = io::stdout();
    let mut out = stdout.lock();
    out.write_all(delta.as_bytes())
        .and_then(|()| out.flush())
        .inspect_err(exit_if_stdout_closed)
}

fn emit_trailing_print_newline(state: PrintTextStreamState) -> io::Result<()> {
    if !state.needs_trailing_newline() {
        return Ok(());
    }
    let stdout = io::stdout();
    let mut out = stdout.lock();
    out.write_all(b"\n")
        .and_then(|()| out.flush())
        .inspect_err(exit_if_stdout_closed)
}

fn snapshot_print_text_stream_state(
    state: &Arc<StdMutex<PrintTextStreamState>>,
) -> PrintTextStreamState {
    *state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn reset_print_text_stream_state(state: &Arc<StdMutex<PrintTextStreamState>>) {
    let mut guard = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = PrintTextStreamState::default();
}

fn print_tty_image_max_cols() -> usize {
    #[cfg(feature = "tui")]
    if let Ok((cols, _)) = crossterm::terminal::size()
        && cols > 0
    {
        return usize::from(cols);
    }
    std::env::var("COLUMNS")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|&cols| cols > 0)
        .unwrap_or(80)
}

fn render_print_tty_image(
    image_b64: &str,
    mime_type: &str,
    show_images: bool,
    max_cols: usize,
    protocol: pi::terminal_images::ImageProtocol,
) -> String {
    if !show_images {
        return pi::terminal_images::placeholder_for_base64(image_b64, mime_type);
    }
    pi::terminal_images::render_inline_with_protocol(
        image_b64,
        mime_type,
        max_cols.max(1),
        protocol,
    )
}

fn collect_print_tty_inline_images(
    message: &AssistantMessage,
    show_images: bool,
    max_cols: usize,
    protocol: pi::terminal_images::ImageProtocol,
) -> Vec<String> {
    message
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Image(image) => Some(render_print_tty_image(
                &image.data,
                &image.mime_type,
                show_images,
                max_cols,
                protocol,
            )),
            _ => None,
        })
        .collect()
}

fn finish_print_text_response(
    message: &AssistantMessage,
    stream_state: PrintTextStreamState,
    config: &Config,
) -> Result<()> {
    if matches!(message.stop_reason, StopReason::Error | StopReason::Aborted) {
        emit_trailing_print_newline(stream_state)?;
        return ensure_print_command_response(message);
    }

    let stdout_is_tty = std::io::IsTerminal::is_terminal(&io::stdout());
    if stream_state.should_render_final_message() {
        // When stdout is a terminal, render markdown with formatting.
        // When piped, emit plain text via output_final_text to avoid escape codes.
        if stdout_is_tty {
            let show_images = config.terminal_show_images();
            let max_cols = print_tty_image_max_cols();
            let protocol = pi::terminal_images::detect_protocol();
            let mut markdown = String::new();
            for block in &message.content {
                if let ContentBlock::Text(text) = block {
                    markdown.push_str(&text.text);
                    if !markdown.ends_with('\n') {
                        markdown.push('\n');
                    }
                }
            }
            let inline_images =
                collect_print_tty_inline_images(message, show_images, max_cols, protocol);

            if !markdown.is_empty() {
                let console = PiConsole::new();
                let code_block_indent = Some(config.markdown_code_block_indent() as usize);
                console.render_markdown_with_indent(&markdown, code_block_indent);
            }
            for rendered in inline_images {
                emit_text_delta(&format!("{rendered}\n"))?;
            }
        } else {
            pi::app::output_final_text(message);
        }
        return Ok(());
    }

    emit_trailing_print_newline(stream_state)?;
    // Even when text deltas already streamed live, any image blocks attached to
    // the completed assistant message still need to be rendered on a TTY so
    // multimodal replies do not silently drop inline images.
    if stdout_is_tty {
        let inline_images = collect_print_tty_inline_images(
            message,
            config.terminal_show_images(),
            print_tty_image_max_cols(),
            pi::terminal_images::detect_protocol(),
        );
        for rendered in inline_images {
            emit_text_delta(&format!("{rendered}\n"))?;
        }
    }
    Ok(())
}

/// Discriminated prompt input for retry helper.
enum PromptInput {
    Text {
        text: String,
        keyword_scan_source: Option<String>,
    },
    Content {
        content: Vec<ContentBlock>,
        keyword_scan_source: Option<String>,
    },
    JobFollowUp {
        remaining_time: Option<Duration>,
    },
}

fn print_background_deadline_error() -> anyhow::Error {
    anyhow::anyhow!("--max-time reached before background work settled")
}

async fn ensure_print_background_owner(session: &AgentSession, owner: &str) -> Result<()> {
    let cx = pi::agent_cx::AgentCx::for_request();
    let same_owner = session
        .session
        .lock(cx.cx())
        .await
        .map_err(|err| anyhow::anyhow!(err.to_string()))?
        .header
        .id
        == owner;
    if !same_owner {
        bail!("agent session changed while waiting for its background work");
    }
    Ok(())
}

/// Use bounded timer slices so a duration larger than the timer's nanosecond
/// range cannot wrap into an immediate timeout. The monotonic original clock
/// also means each completion and provider retry shares one wait budget.
async fn wait_for_print_background_deadline(
    started: std::time::Instant,
    max_time: Option<Duration>,
) {
    let Some(max_time) = max_time else {
        return futures::future::pending().await;
    };
    loop {
        let remaining = max_time.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            return;
        }
        sleep_with_current_timer(remaining.min(Duration::from_secs(1))).await;
    }
}

/// Print mode's retry limits, read out of config in exactly one place so the
/// turn loop and its tests cannot disagree about which keys feed the shared
/// policy in `pi::failover` (bd-u2qv4).
fn print_mode_retry_policy(config: &Config, max_retries: u32) -> pi::failover::RetryPolicy {
    pi::failover::RetryPolicy {
        max_retries,
        max_failovers_per_turn: config.max_failovers_per_turn(),
        model_fallback: config.model_fallback_enabled(),
        fallback_on: config.retry_fallback_on(),
        base_delay_ms: config.retry_base_delay_ms(),
        max_delay_ms: config.retry_max_delay_ms(),
    }
}

async fn sleep_with_current_timer(duration: Duration) {
    let now = asupersync::Cx::current()
        .and_then(|cx| cx.timer_driver())
        .map_or_else(asupersync::time::wall_now, |timer| timer.now());
    asupersync::time::sleep(now, duration).await;
}

async fn sleep_print_retry(duration: Duration, abort_signal: &pi::agent::AbortSignal) -> bool {
    let cancelled = abort_signal.wait();
    let timer = sleep_with_current_timer(duration);
    futures::pin_mut!(cancelled, timer);
    matches!(
        futures::future::select(cancelled, timer).await,
        futures::future::Either::Right(((), _))
    )
}

/// Emit a JSON-serialized [`AgentEvent`] to stdout (for JSON print mode).
fn emit_json_event(event: &AgentEvent) {
    if let Ok(serialized) = print_mode_json_record(event) {
        write_print_line(&serialized);
    }
}

/// Write one print-mode record to stdout, ending the run quietly if the reader
/// has gone away.
///
/// `println!` PANICS when the write fails, so `pi --print --mode json | head`
/// used to end in
///
///     panic: failed printing to stdout: Broken pipe (os error 32)
///
/// plus a crash bundle, which then announced itself as "previous run crashed"
/// on the next invocation. Piping structured output into `head`, `jq`,
/// `grep -m1` or a pager is the normal way to read a stream and every one of
/// those closes the pipe on purpose; Rust disables SIGPIPE at startup, so the
/// closed reader arrives here as EPIPE on every later write instead of ending
/// the process the way it would for any other CLI.
///
/// A broken pipe is therefore not an error: the consumer got what it asked for
/// and there is nobody left to tell. Any OTHER write failure — a full disk on
/// `pi -p > out.json`, say — is a real failure and must not be reported as
/// success, so it is named on stderr and exits non-zero.
fn write_print_line(line: &str) {
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let written = out
        .write_all(line.as_bytes())
        .and_then(|()| out.write_all(b"\n"))
        .and_then(|()| out.flush());
    if let Err(err) = written {
        if err.kind() == io::ErrorKind::BrokenPipe {
            std::process::exit(EXIT_CODE_STDOUT_CLOSED);
        }
        eprintln!("pi: failed writing to stdout: {err}");
        std::process::exit(EXIT_CODE_FAILURE);
    }
}

/// Serialize one `--mode json` stdout record (gh #222): delta-only
/// `message_update` records, everything else verbatim. See
/// [`AgentEvent::to_json_stream_line`].
fn print_mode_json_record(event: &AgentEvent) -> serde_json::Result<String> {
    event.to_json_stream_line()
}

/// Cross-prompt failover state for print mode (bd-gm481.1).
///
/// Print had nowhere to put this, and three things were wrong at once as a
/// result. A `--message` sequence that failed over stayed pinned to the
/// fallback for every later prompt with no path back. The chain cursor was a
/// per-prompt local, so prompt two restarted its walk at entry zero and could
/// reinstall the fallback it was already on. And nothing recorded what the
/// primary had been, so even an attempt to restore had no identity to return
/// to.
///
/// The state itself is `pi::failover::FailoverState`, shared so the interactive
/// stacks can adopt failover without a third copy of the same four fields and
/// the same "record the primary only on the FIRST swap" rule (bd-u2qv4). RPC
/// keeps its equivalent inline on `RpcSharedState` and has not been re-pointed.
type PrintFailoverState = pi::failover::FailoverState;
type PrintFailoverPrimary = pi::failover::FailoverPrimary;

/// Failover lifecycle (bd-2vmu6.1): a turn that swapped to a fallback chain
/// entry closes its `FailoverStart` before the turn's terminal output,
/// whether the fallback succeeded, failed, or was aborted. Restoring the
/// primary after cooldown is a separate lifecycle (`restoredPrimary: true`).
fn emit_print_failover_end(
    recovery_events: &RecoveryEventStream,
    failed_over: bool,
    session: &AgentSession,
    success: bool,
) {
    if !failed_over {
        return;
    }
    let provider = session.agent.provider();
    recovery_events.emit(AgentEvent::FailoverEnd {
        success,
        provider: provider.name().to_string(),
        model: provider.model_id().to_string(),
        restored_primary: false,
    });
}

/// Print mode's entry to the shared retry-tail restoration on `AgentSession`
/// (bd-u2qv4). Every surface retains provider-admission authority across the
/// persist-then-install boundary, including direct embedding callers.
async fn restore_print_retry_tail(
    session: &mut AgentSession,
    require_incomplete_tail: bool,
) -> Result<()> {
    let cx = pi::agent_cx::AgentCx::for_request();
    session
        .restore_retry_tail(&cx, require_incomplete_tail)
        .await
        .map_err(anyhow::Error::new)
}

fn emit_print_restore_failure(
    recovery_events: &RecoveryEventStream,
    retry_count: u32,
    error: &anyhow::Error,
) {
    if retry_count > 0 {
        recovery_events.emit(AgentEvent::AutoRetryEnd {
            success: false,
            attempt: retry_count,
            final_error: Some(error.to_string()),
        });
    }
}

/// Print-mode primary restoration after cooldown (bd-gm481.1).
///
/// Called before each prompt. If a fallback is installed and its cooldown has
/// elapsed, swap back to the recorded primary and close that lifecycle with
/// `FailoverEnd { restoredPrimary: true }`. Before this existed, print mode had
/// no way back: a `--message` sequence that failed over ran every later prompt
/// on the temporary fallback.
///
/// The invariants are RPC's, for RPC's reason — the recorded fallback must
/// still be what is actually installed, in both the live agent and the Session
/// path. If either has moved, something other than this failover changed the
/// model and undoing it is not ours to do. A stale or unavailable destination
/// declines restoration. A persistence failure stops the invocation and keeps
/// the shared provider-admission gate quarantined.
///
/// Returns `true` when the primary was restored.
///
/// Long on purpose, like `try_print_failover` beside it: this is one linear
/// transition — gate, resolve, validate, build a candidate, persist, install —
/// and every early return is a refusal that leaves the fallback in place.
/// Splitting it would hide which refusals are reachable from which state.
#[allow(clippy::too_many_lines)]
async fn maybe_restore_print_primary(
    session: &mut AgentSession,
    state: &mut PrintFailoverState,
    failover_ctx: Option<FailoverResolution<'_>>,
    is_json: bool,
) -> Result<bool> {
    let Some(ctx) = failover_ctx else {
        return Ok(false);
    };
    let Some(active) = state.active().cloned() else {
        return Ok(false);
    };
    let Some(primary) = state.primary().cloned() else {
        return Ok(false);
    };

    // The persisted transition is `AgentSession::restore_primary`, shared with
    // RPC and the SDK (bd-u2qv4, bd-gm481). What stays here is what is actually
    // print's: stale/unavailable destinations decline, while committed primary
    // restoration is emitted as a JSON event. Durable uncertainty is an error
    // on every surface, even under that lenient selection policy.
    let request = pi::agent::PrimaryRestoreRequest {
        primary: &primary,
        active: &active,
        cooldown_elapsed: state.should_restore_primary(std::time::Instant::now()),
        available_models: ctx.available_models,
        auth: ctx.auth,
        cli_api_key: ctx.cli_api_key,
        strict_invariants: false,
        // Print discards an in-flight background compaction across primary restoration,
        // matching RPC and the SDK (bd-uyqkk).
        invalidate_background_compaction: true,
    };
    let cx = pi::agent_cx::AgentCx::for_request();
    let Some(restored) = session.restore_primary(&cx, &request).await? else {
        return Ok(false);
    };
    state.clear();

    if is_json {
        emit_json_event(&AgentEvent::FailoverEnd {
            success: true,
            provider: restored.provider,
            model: restored.model,
            restored_primary: true,
        });
    }
    Ok(true)
}

/// Print-mode failover swap (bd-cv653.3.2): classify the terminal error; if
/// eligible, resolve the next chain entry, swap the agent's provider, emit
/// `FailoverStart` (json mode), and record the session audit + `ModelChange`.
/// Returns the swapped-to `(provider, model)` so the caller can continue the
/// turn on it; `None` means no failover happened.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn try_print_failover(
    session: &mut AgentSession,
    config: &Config,
    failover_ctx: Option<FailoverResolution<'_>>,
    failover_state: &mut PrintFailoverState,
    error_text: Option<&str>,
    call_error: Option<&pi::error::Error>,
    recovery_events: &RecoveryEventStream,
    require_incomplete_tail: bool,
    retry_attempt_to_end: Option<u32>,
    swaps_so_far: u32,
) -> Result<Option<(String, String)>> {
    let Some(ctx) = failover_ctx else {
        return Ok(None);
    };
    let Some(error_text) = error_text else {
        return Ok(None);
    };
    if !config.model_fallback_enabled() || !config.retry_fallback_on().allows(error_text) {
        return Ok(None);
    }
    let class = call_error.map_or_else(
        || pi::failover::classify_failover(error_text),
        pi::failover::classify_call_failover,
    );
    let Some(class) = class else {
        return Ok(None);
    };
    let Some(chains) = config
        .retry
        .as_ref()
        .and_then(|retry| retry.fallback_chains.as_ref())
    else {
        return Ok(None);
    };

    let current_provider = session.agent.provider();
    let (from_provider, from_model) = (
        current_provider.name().to_string(),
        current_provider.model_id().to_string(),
    );
    // The identity the CHAIN started from, which equals the live model only on
    // the first hop. From the second hop onwards the live model is itself a
    // fallback, and resolving from it was two bugs at once:
    //
    //   * the thinking level clamped against whatever the previous hop allowed,
    //     so it ratcheted down through the worst model the chain touched and
    //     never recovered — for the turn and, because the level is written into
    //     the session header, for the session (bd-jk057); and
    //   * an exact `provider/model`-keyed chain stopped resolving at all, since
    //     the key names the primary and the live model is no longer it, so hop
    //     two never ran.
    //
    // RPC has always resolved both from the recorded primary; this is print
    // adopting that, not a new rule. `primary_for_swap` returns the recorded
    // primary when a chain is in flight and the live identity otherwise, so the
    // first hop is unchanged (bd-gm481.1, bd-oqo03.1).
    let primary = failover_state.primary_for_swap(PrintFailoverPrimary {
        provider: from_provider.clone(),
        model_id: from_model.clone(),
        requested_thinking_level: session
            .agent
            .stream_options()
            .thinking_level
            .unwrap_or_default(),
    });
    let catalog = session
        .model_registry()
        .map_or(ctx.available_models, ModelRegistry::models);
    let Some(chain) =
        session.resolve_fallback_chain(chains, &primary.provider, &primary.model_id, catalog)
    else {
        return Ok(None);
    };
    // The walk, the credential check, the provider construction and the
    // persisted transition are all `AgentSession::try_failover_swap`, shared
    // with RPC (bd-u2qv4). What stays here is print mode's own: classification
    // above, its JSON events below, and its cross-prompt bookkeeping.
    let cx = pi::agent_cx::AgentCx::for_request();
    // Stage one identity for both durable provenance and live bookkeeping.
    // An exhausted or failed walk must not publish an uncommitted lifecycle.
    let lifecycle_id = failover_state
        .lifecycle_id()
        .map_or_else(|| uuid::Uuid::new_v4().to_string(), str::to_string);
    let attempt = pi::agent::FailoverSwapAttempt {
        chain: &chain,
        start_position: failover_state.chain_position(),
        available_models: ctx.available_models,
        auth: ctx.auth,
        cli_api_key: ctx.cli_api_key,
        class,
        // The level originally requested, not the live one (bd-jk057). A clamp
        // exists to respect a MODEL's limit, never to make one model's limit
        // sticky across models.
        thinking_level_to_clamp: primary.requested_thinking_level,
        require_incomplete_tail,
        primary: Some(&primary),
        cooldown_secs: Some(config.failover_cooldown_secs()),
        lifecycle_id: Some(&lifecycle_id),
    };
    let outcome = session.try_failover(&cx, &attempt).await?;
    let Some(committed) = outcome.committed else {
        // An exhausted walk records NOTHING (bd-gr6fk). Entries are rejected
        // for five reasons and they are not alike: a malformed spec, a
        // duplicate, and the live model itself are permanent, but a missing
        // credential and a failed provider construction are TRANSIENT — a key
        // can be added or an OAuth token refreshed mid-session. Recording the
        // exhausted position made those two permanent for the life of the
        // process, silently shrinking the chain the user configured. The skip
        // checks are pure and cheap (a string compare, a registry lookup, a key
        // lookup), so re-walking next prompt costs nothing measurable.
        //
        // RPC and the SDK have always behaved this way; print was the outlier.
        return Ok(None);
    };
    failover_state.set_lifecycle_id(Some(lifecycle_id));
    // Only a committed swap advances the cursor, so a later prompt resumes past
    // the entry it actually installed.
    failover_state.set_chain_position(outcome.next_position);

    // Cross-prompt record (bd-gm481.1): what to return to, and when the
    // cooldown on doing so started. The primary is only captured on the first
    // swap of a chain — a second hop moves away from a fallback, and the
    // identity to restore is still the model the chain started from.
    failover_state.record_swap(
        primary,
        (committed.to_provider.clone(), committed.to_model.clone()),
        std::time::Instant::now(),
    );

    if let Some(attempt) = retry_attempt_to_end {
        recovery_events.emit(AgentEvent::AutoRetryEnd {
            success: false,
            attempt,
            final_error: Some(error_text.to_string()),
        });
    }
    recovery_events.emit(AgentEvent::FailoverStart {
        from_provider: committed.from_provider.clone(),
        from_model: committed.from_model.clone(),
        to_provider: committed.to_provider.clone(),
        to_model: committed.to_model.clone(),
        class: format!("{class:?}").to_ascii_lowercase(),
        // Budget position, not chain position: this swap is the
        // (swaps_so_far + 1)-th of `retry.maxFailoversPerTurn` (bd-oqo03).
        attempt: swaps_so_far.saturating_add(1),
        chain_index: u32::try_from(committed.entry_index).unwrap_or(u32::MAX),
    });

    Ok(Some((committed.to_provider, committed.to_model)))
}

/// Execute a single prompt with automatic retry and `AutoRetryStart`/`AutoRetryEnd`
/// event emission. Mirrors the retry behaviour in RPC mode (`src/rpc.rs`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn run_print_prompt_with_retry<H, EH>(
    session: &mut AgentSession,
    config: &Config,
    abort_signal: &pi::agent::AbortSignal,
    make_event_handler: &H,
    retry_enabled: bool,
    max_retries: u32,
    is_json: bool,
    text_stream_state: &Arc<StdMutex<PrintTextStreamState>>,
    input: PromptInput,
    failover_ctx: Option<FailoverResolution<'_>>,
    failover_state: &mut PrintFailoverState,
) -> Result<AssistantMessage>
where
    H: Fn() -> EH + Sync,
    EH: Fn(AgentEvent) + Send + Sync + 'static,
{
    let prewalk_turn = session.begin_prewalk_turn();
    // Provider attempts may end before retry, failover or persistence does.
    // Keep their messages, but expose one completed request to JSON clients.
    // Native extension lifecycle events are dispatched by Agent itself.
    let turn_events = Arc::new(StdMutex::new(LogicalTurnEventState::default()));
    let make_turn_event_handler = || {
        let state = Arc::clone(&turn_events);
        let output = make_event_handler();
        move |event: AgentEvent| {
            let event = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .observe(event);
            if let Some(event) = event {
                output(event);
            }
        }
    };
    let recovery_events = RecoveryEventStream::new(make_turn_event_handler());
    let mut result = run_print_prompt_attempts(
        session,
        config,
        abort_signal,
        &make_turn_event_handler,
        retry_enabled,
        max_retries,
        is_json,
        text_stream_state,
        input,
        failover_ctx,
        failover_state,
        &prewalk_turn,
        &recovery_events,
        &turn_events,
    )
    .await;
    let exhaustion = match &result {
        Ok(message) => session
            .record_terminal_credential_failure(pi::failover::TurnOutcome::Completed(message)),
        Err(error) => error.downcast_ref::<pi::error::Error>().and_then(|source| {
            // A contextual wrapper describes failed local restoration or
            // persistence, not another quota response from the provider.
            (error.to_string() == source.to_string())
                .then(|| {
                    session.record_terminal_credential_failure(pi::failover::TurnOutcome::Failed(
                        source,
                    ))
                })
                .flatten()
        }),
    };
    if let Some(error) = exhaustion {
        result = Err(error.into());
    }
    let interrupted = result.as_ref().map_or(true, |message| {
        matches!(message.stop_reason, StopReason::Error | StopReason::Aborted)
    });
    session.finish_prewalk_turn(interrupted);
    let final_error = result.as_ref().map_or_else(
        |error| Some(error.to_string()),
        |message| {
            interrupted.then(|| {
                message.error_message.clone().unwrap_or_else(|| {
                    if message.stop_reason == StopReason::Aborted {
                        "Aborted".to_string()
                    } else {
                        "Request error".to_string()
                    }
                })
            })
        },
    );
    recovery_events.finish(!interrupted, final_error.clone());
    let terminal = turn_events
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .finish(final_error);
    if let Some(terminal) = terminal {
        make_event_handler()(terminal);
    }
    result
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn run_print_prompt_attempts<H, EH>(
    session: &mut AgentSession,
    config: &Config,
    abort_signal: &pi::agent::AbortSignal,
    make_event_handler: &H,
    retry_enabled: bool,
    max_retries: u32,
    is_json: bool,
    text_stream_state: &Arc<StdMutex<PrintTextStreamState>>,
    input: PromptInput,
    failover_ctx: Option<FailoverResolution<'_>>,
    failover_state: &mut PrintFailoverState,
    prewalk_turn: &pi::prewalk::PrewalkTurn,
    recovery_events: &RecoveryEventStream,
    turn_events: &StdMutex<LogicalTurnEventState>,
) -> Result<AssistantMessage>
where
    H: Fn() -> EH + Sync,
    EH: Fn(AgentEvent) + Send + Sync + 'static,
{
    // Hooks belong to the logical prompt, not its provider attempts. Capture
    // their effective base once so a retry or provider swap retains the same
    // instructions after each attempt restores the session's ordinary prompt.
    session.set_recovery_cli_api_key(
        failover_ctx
            .and_then(|ctx| ctx.cli_api_key)
            .map(str::to_string),
    );
    let mut turn_system_prompt = session.agent.system_prompt().map(str::to_string);
    // First attempt.
    let first_result = match &input {
        PromptInput::Text {
            text,
            keyword_scan_source,
        } => {
            session
                .agent
                .set_magic_keyword_scan_override(keyword_scan_source.clone());
            session
                .run_text_with_abort_capturing_prompt(
                    text.clone(),
                    Some(abort_signal.clone()),
                    &mut turn_system_prompt,
                    make_event_handler(),
                )
                .await
        }
        PromptInput::Content {
            content,
            keyword_scan_source,
        } => {
            session
                .agent
                .set_magic_keyword_scan_override(keyword_scan_source.clone());
            session
                .run_with_content_with_abort_capturing_prompt(
                    content.clone(),
                    Some(abort_signal.clone()),
                    &mut turn_system_prompt,
                    make_event_handler(),
                )
                .await
        }
        PromptInput::JobFollowUp { remaining_time } => {
            session
                .run_pending_job_follow_up_with_abort(
                    *remaining_time,
                    Some(abort_signal.clone()),
                    make_event_handler(),
                )
                .await
        }
    };

    let mut retry_count: u32 = 0;
    // Set once a fallback chain entry has been installed for this turn; every
    // exit below then closes the failover lifecycle before returning.
    let mut failed_over = false;
    // Successful fallback swaps this turn; only these count against
    // `max_failovers_per_turn` (the chain walk itself is bounded by the chain).
    let mut failovers_this_turn: u32 = 0;
    let mut current_result = first_result;

    loop {
        if current_result.is_ok() && session.prewalk_handoff_pending() {
            if retry_count > 0 && is_json {
                recovery_events.emit(AgentEvent::AutoRetryEnd {
                    success: true,
                    attempt: retry_count,
                    final_error: None,
                });
            }
            emit_print_failover_end(recovery_events, failed_over, session, true);
            retry_count = 0;
            failed_over = false;
            if let Some(target) = session
                .complete_prewalk_handoff(prewalk_turn, Some(abort_signal))
                .await?
            {
                failover_state.clear();
                make_event_handler()(AgentEvent::PrewalkSwitched {
                    provider: target.provider,
                    model: target.model,
                    thinking: target.thinking.unwrap_or_default(),
                });
            }
            // The completed tool batch and drained steering are already saved.
            // Continuing retains the original budgets and effective hook prompt,
            // even when retries are disabled or text has already been printed.
            current_result = session
                .run_continue_with_abort_and_system_prompt(
                    Some(abort_signal.clone()),
                    turn_system_prompt.as_deref(),
                    make_event_handler(),
                )
                .await;
            continue;
        }
        if !retry_enabled {
            return current_result.map_err(anyhow::Error::new);
        }
        // One policy, shared with RPC and available to the interactive stacks
        // (bd-u2qv4). It decides; everything below is this surface's I/O for
        // the decision — JSON events, the backoff sleep, tail restoration and
        // the chain swap.
        //
        // Resolve the live model again after every swap. A transient-looking
        // error with an already oversized input cannot recover by resending
        // the same prompt, and an embedder's compaction threshold is not the
        // provider's context capacity. Zero means no known capacity.
        let context_window = session
            .current_model_entry()
            .map(|entry| entry.model.context_window)
            .filter(|window| *window > 0);
        let decision = {
            let progress = pi::failover::TurnProgress {
                retry_count,
                failovers_this_turn,
                stream_can_retry: snapshot_print_text_stream_state(text_stream_state)
                    .can_retry(is_json),
            };
            let policy = print_mode_retry_policy(config, max_retries);
            match &current_result {
                Ok(msg) => pi::failover::decide(
                    pi::failover::TurnOutcome::Completed(msg),
                    &progress,
                    &policy,
                    context_window,
                ),
                Err(err) => pi::failover::decide(
                    pi::failover::TurnOutcome::Failed(err),
                    &progress,
                    &policy,
                    context_window,
                ),
            }
        };

        let quota_credential = match &current_result {
            Ok(message) if message.stop_reason == StopReason::Error => {
                message.error_message.clone()
            }
            Err(error)
                if matches!(
                    decision,
                    pi::failover::TurnDecision::Retry { .. } | pi::failover::TurnDecision::FailOver
                ) =>
            {
                Some(error.to_string())
            }
            _ => None,
        }
        .filter(|error| {
            !pi::failover::marks_credential_pool_exhausted(error)
                && pi::failover::classify_failover(error)
                    == Some(pi::failover::FailoverClass::Quota)
        })
        .and_then(|_| {
            session
                .agent
                .stream_options()
                .api_key
                .clone()
                .map(|key| (session.agent.provider().name().to_string(), key))
        });

        match current_result {
            Ok(msg)
                if decision
                    == pi::failover::TurnDecision::Terminal(
                        pi::failover::TerminalReason::Aborted,
                    ) =>
            {
                if retry_count > 0 && is_json {
                    recovery_events.emit(AgentEvent::AutoRetryEnd {
                        success: false,
                        attempt: retry_count,
                        final_error: Some("Aborted".to_string()),
                    });
                }
                emit_print_failover_end(recovery_events, failed_over, session, false);
                return Ok(msg);
            }
            Ok(msg) if matches!(decision, pi::failover::TurnDecision::Retry { .. }) => {
                let err_msg = msg
                    .error_message
                    .clone()
                    .unwrap_or_else(|| "Request error".to_string());

                let pi::failover::TurnDecision::Retry { attempt, delay_ms } = decision else {
                    unreachable!("guarded by the arm pattern")
                };
                retry_count = attempt;
                if is_json {
                    recovery_events.emit(AgentEvent::AutoRetryStart {
                        attempt: retry_count,
                        max_attempts: max_retries,
                        delay_ms: u64::from(delay_ms),
                        error_message: err_msg,
                    });
                }

                if !sleep_print_retry(Duration::from_millis(u64::from(delay_ms)), abort_signal)
                    .await
                {
                    if is_json {
                        recovery_events.emit(AgentEvent::AutoRetryEnd {
                            success: false,
                            attempt: retry_count,
                            final_error: Some("Aborted".to_string()),
                        });
                    }
                    emit_print_failover_end(recovery_events, failed_over, session, false);
                    return Err(pi::error::Error::Aborted.into());
                }

                // Resume the turn instead of replaying it: strip only the failed
                // request's incomplete output (a transient drop leaves a partial
                // or error assistant), preserving the user prompt and every
                // completed tool cycle, then continue the loop. This re-issues
                // only the failed provider request — already-executed tool calls
                // are not re-run and prior work is not re-billed
                // (pi_agent_rust#125). Matches RPC retry behaviour.
                if let Err(restore_err) = restore_print_retry_tail(session, true).await {
                    emit_print_restore_failure(recovery_events, retry_count, &restore_err);
                    emit_print_failover_end(recovery_events, failed_over, session, false);
                    return Err(restore_err);
                }
                turn_events
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .restored_tail();
                if let Some((provider, key)) = quota_credential.as_ref()
                    && let Err(error) = session
                        .rotate_rate_limited_credential_after_retry(
                            provider,
                            key,
                            failover_ctx.and_then(|ctx| ctx.cli_api_key),
                            abort_signal,
                        )
                        .await
                {
                    current_result = Err(error);
                    continue;
                }
                current_result = session
                    .run_continue_with_abort_and_system_prompt(
                        Some(abort_signal.clone()),
                        turn_system_prompt.as_deref(),
                        make_event_handler(),
                    )
                    .await;
            }
            Ok(msg) => {
                // Success or non-retryable error or max retries reached.
                let success = !matches!(msg.stop_reason, StopReason::Error);
                if !success {
                    // Terminal guard (bd-8188r): never walk the failover
                    // chain for a session-persistence failure.
                    if decision
                        == pi::failover::TurnDecision::Terminal(
                            pi::failover::TerminalReason::SessionPersistence,
                        )
                    {
                        if retry_count > 0 && is_json {
                            recovery_events.emit(AgentEvent::AutoRetryEnd {
                                success: false,
                                attempt: retry_count,
                                final_error: msg.error_message.clone(),
                            });
                        }
                        emit_print_failover_end(recovery_events, failed_over, session, false);
                        return Ok(msg);
                    }
                    // Failover (bd-cv653.3.2): a classified transient failure
                    // on the final retry walks the fallback chain.
                    let failover_result = if decision == pi::failover::TurnDecision::FailOver {
                        try_print_failover(
                            session,
                            config,
                            failover_ctx,
                            failover_state,
                            msg.error_message.as_deref(),
                            None,
                            recovery_events,
                            true,
                            (retry_count > 0).then_some(retry_count),
                            failovers_this_turn,
                        )
                        .await
                    } else {
                        Ok(None)
                    };
                    let swapped = match failover_result {
                        Ok(swapped) => swapped,
                        Err(restore_err) => {
                            emit_print_restore_failure(recovery_events, retry_count, &restore_err);
                            emit_print_failover_end(recovery_events, failed_over, session, false);
                            return Err(restore_err);
                        }
                    };
                    if swapped.is_some() {
                        turn_events
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .restored_tail();
                        failed_over = true;
                        failovers_this_turn += 1;
                        retry_count = 0;
                        current_result = session
                            .run_continue_with_abort_and_system_prompt(
                                Some(abort_signal.clone()),
                                turn_system_prompt.as_deref(),
                                make_event_handler(),
                            )
                            .await;
                        continue;
                    }
                }
                if retry_count > 0 && is_json {
                    recovery_events.emit(AgentEvent::AutoRetryEnd {
                        success,
                        attempt: retry_count,
                        final_error: if success {
                            None
                        } else {
                            msg.error_message.clone()
                        },
                    });
                }
                emit_print_failover_end(recovery_events, failed_over, session, success);
                return Ok(msg);
            }
            Err(err) => {
                // Terminal guard (bd-8188r): a session-persistence failure
                // must never reach quota bookkeeping, retry classification,
                // or failover — the wrapped prose can look transient while
                // repeating effects would be unsafe.
                if decision
                    == pi::failover::TurnDecision::Terminal(
                        pi::failover::TerminalReason::SessionPersistence,
                    )
                {
                    if retry_count > 0 && is_json {
                        recovery_events.emit(AgentEvent::AutoRetryEnd {
                            success: false,
                            attempt: retry_count,
                            final_error: Some(err.to_string()),
                        });
                    }
                    emit_print_failover_end(recovery_events, failed_over, session, false);
                    return Err(anyhow::Error::new(err));
                }
                let err_str = err.to_string();
                if let pi::failover::TurnDecision::Retry { attempt, delay_ms } = decision {
                    retry_count = attempt;
                    if is_json {
                        recovery_events.emit(AgentEvent::AutoRetryStart {
                            attempt: retry_count,
                            max_attempts: max_retries,
                            delay_ms: u64::from(delay_ms),
                            error_message: err_str,
                        });
                    }

                    if !sleep_print_retry(Duration::from_millis(u64::from(delay_ms)), abort_signal)
                        .await
                    {
                        if is_json {
                            recovery_events.emit(AgentEvent::AutoRetryEnd {
                                success: false,
                                attempt: retry_count,
                                final_error: Some("Aborted".to_string()),
                            });
                        }
                        emit_print_failover_end(recovery_events, failed_over, session, false);
                        return Err(pi::error::Error::Aborted.into());
                    }

                    // Resume the turn instead of replaying it (pi_agent_rust#125):
                    // strip only the failed request's incomplete output and
                    // continue from the last completed state. When the provider
                    // fails before emitting any assistant message there is nothing
                    // to strip and the resume simply re-issues the request — but
                    // any already-completed tool cycles from earlier in the turn
                    // are preserved rather than re-executed.
                    if let Err(restore_err) = restore_print_retry_tail(session, false).await {
                        let terminal_err = anyhow::Error::new(err).context(format!(
                            "retry restoration failed before provider re-entry: {restore_err}"
                        ));
                        emit_print_restore_failure(recovery_events, retry_count, &terminal_err);
                        emit_print_failover_end(recovery_events, failed_over, session, false);
                        return Err(terminal_err);
                    }
                    turn_events
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .restored_tail();
                    if let Some((provider, key)) = quota_credential.as_ref()
                        && let Err(error) = session
                            .rotate_rate_limited_credential_after_retry(
                                provider,
                                key,
                                failover_ctx.and_then(|ctx| ctx.cli_api_key),
                                abort_signal,
                            )
                            .await
                    {
                        current_result = Err(error);
                        continue;
                    }
                    current_result = session
                        .run_continue_with_abort_and_system_prompt(
                            Some(abort_signal.clone()),
                            turn_system_prompt.as_deref(),
                            make_event_handler(),
                        )
                        .await;
                } else {
                    // Failover (bd-cv653.3.2): HTTP/transport errors surface on
                    // the Err path, so the chain walk must live here too —
                    // not only on the Ok-with-error-result path.
                    let failover_result = if decision == pi::failover::TurnDecision::FailOver {
                        try_print_failover(
                            session,
                            config,
                            failover_ctx,
                            failover_state,
                            Some(err_str.as_str()),
                            Some(&err),
                            recovery_events,
                            false,
                            (retry_count > 0).then_some(retry_count),
                            failovers_this_turn,
                        )
                        .await
                    } else {
                        Ok(None)
                    };
                    let swapped = match failover_result {
                        Ok(swapped) => swapped,
                        Err(restore_err) => {
                            let terminal_err = anyhow::Error::new(err).context(format!(
                                "failover transition failed before provider re-entry: {restore_err}"
                            ));
                            emit_print_restore_failure(recovery_events, retry_count, &terminal_err);
                            emit_print_failover_end(recovery_events, failed_over, session, false);
                            return Err(terminal_err);
                        }
                    };
                    if swapped.is_some() {
                        turn_events
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .restored_tail();
                        failed_over = true;
                        failovers_this_turn += 1;
                        retry_count = 0;
                        current_result = session
                            .run_continue_with_abort_and_system_prompt(
                                Some(abort_signal.clone()),
                                turn_system_prompt.as_deref(),
                                make_event_handler(),
                            )
                            .await;
                        continue;
                    }
                    if retry_count > 0 && is_json {
                        recovery_events.emit(AgentEvent::AutoRetryEnd {
                            success: false,
                            attempt: retry_count,
                            final_error: Some(err_str),
                        });
                    }
                    emit_print_failover_end(recovery_events, failed_over, session, false);
                    return Err(anyhow::Error::new(err));
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::future_not_send)]
async fn run_interactive_mode(
    session: AgentSession,
    initial: Option<InitialMessage>,
    messages: Vec<String>,
    config: Config,
    model_entry: ModelEntry,
    model_scope: Vec<ModelEntry>,
    available_models: Vec<ModelEntry>,
    title_client: Option<Arc<pi::session_title::TitleClient>>,
    save_enabled: bool,
    resources: ResourceLoader,
    resource_cli: ResourceCliOptions,
    package_manager: PackageManager,
    workspace_trust_guard: Option<pi::workspace_trust::WorkspaceTrustGuard>,
    cwd: PathBuf,
    runtime_handle: RuntimeHandle,
    workspace: pi::workspace::WorkspaceHandle,
    ask_tool: Option<pi::ask::AskTool>,
    btw_client: Option<Arc<pi::btw::BtwClient>>,
    btw_factory: Option<pi::btw::BtwClientFactory>,
    mcp_manager: Option<std::sync::Arc<pi::mcp::McpManager>>,
    failover: Option<pi::sdk::FailoverOptions>,
) -> Result<()> {
    let mut pending = Vec::new();
    if let Some(mut initial) = initial {
        let generated_prefix = initial
            .text
            .strip_suffix(&initial.keyword_scan_source)
            .unwrap_or(&initial.text)
            .to_string();
        let expanded_source = resources.expand_input(&initial.keyword_scan_source);
        initial.text = generated_prefix + &expanded_source;
        pending.push(pi::interactive::PendingInput::ContentWithKeywordSource {
            content: pi::app::build_initial_content(&initial),
            keyword_scan_source: initial.keyword_scan_source,
        });
    }
    for message in messages {
        pending.push(pi::interactive::PendingInput::Text(message));
    }

    // Keep the configured AgentSession intact: classic turns need the same
    // durable recovery, provider admission and extension ownership as the SDK.
    pi::interactive::run_interactive(
        session,
        config,
        model_entry,
        model_scope,
        available_models,
        title_client,
        pending,
        save_enabled,
        resources,
        resource_cli,
        package_manager,
        workspace_trust_guard,
        cwd,
        runtime_handle,
        workspace,
        ask_tool,
        btw_client,
        btw_factory,
        mcp_manager,
        failover,
    )
    .await?;
    Ok(())
}

type InitialMessage = pi::app::InitialMessage;

fn read_piped_stdin() -> Result<Option<String>> {
    if io::stdin().is_terminal() {
        return Ok(None);
    }

    let mut data = Vec::new();
    let mut handle = io::stdin().take(100 * 1024 * 1024); // 100MB limit
    handle.read_to_end(&mut data)?;
    if data.is_empty() {
        Ok(None)
    } else {
        Ok(Some(String::from_utf8_lossy(&data).into_owned()))
    }
}

fn format_token_count(count: u32) -> String {
    if count >= 1_000_000 {
        if (count % 1_000_000).eq(&0) {
            format!("{}M", count / 1_000_000)
        } else {
            let millions = f64::from(count) / 1_000_000.0;
            format!("{millions:.1}M")
        }
    } else if count >= 1_000 {
        if (count % 1_000).eq(&0) {
            format!("{}K", count / 1_000)
        } else {
            let thousands = f64::from(count) / 1_000.0;
            format!("{thousands:.1}K")
        }
    } else {
        count.to_string()
    }
}

#[cfg(test)]
fn fuzzy_match(pattern: &str, value: &str) -> bool {
    let mut needle = pattern
        .chars()
        .flat_map(char::to_lowercase)
        .filter(|c| !c.is_whitespace());
    let mut haystack = value.chars().flat_map(char::to_lowercase);
    for ch in needle.by_ref() {
        if !haystack.by_ref().any(|h| h.eq(&ch)) {
            return false;
        }
    }
    true
}

fn fuzzy_match_model_id(pattern: &str, provider: &str, model_id: &str) -> bool {
    let mut needle = pattern
        .chars()
        .flat_map(char::to_lowercase)
        .filter(|c| !c.is_whitespace());
    let mut provider_chars = provider.chars().flat_map(char::to_lowercase);
    let mut model_chars = model_id.chars().flat_map(char::to_lowercase);

    for ch in needle.by_ref() {
        if provider_chars.by_ref().any(|h| h.eq(&ch)) {
            continue;
        }
        if model_chars.by_ref().any(|h| h.eq(&ch)) {
            continue;
        }
        return false;
    }

    true
}

fn default_export_path(input: &Path) -> PathBuf {
    let basename = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("session");
    PathBuf::from(format!("pi-session-{basename}.html"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::anyhow;
    use clap::Parser as _;
    use pi::compaction::ResolvedCompactionSettings;
    use serde_json::json;
    use tempfile::TempDir;

    #[test]
    #[cfg(feature = "ftui")]
    fn web_launch_keeps_normal_session_trust_approval_and_budget_options() {
        let mut cli = cli::Cli::parse_from([
            "pi",
            "--provider",
            "anthropic",
            "--model",
            "claude-test",
            "--session",
            "saved-session.jsonl",
            "--session-workdir",
            "/tmp/pi-web-workspace",
            "--trust",
            "--approval-mode",
            "write",
            "--max-cost",
            "1.5",
            "--tools",
            "read,grep",
            "web",
            "--port",
            "0",
            "--max-viewers",
            "2",
            "--view-only",
        ]);
        assert!(!cli_uses_runtime_session(&cli));
        prepare_web_companion_launch(&mut cli, true).unwrap();
        assert!(cli_uses_runtime_session(&cli));
        assert!(cli.command.is_none());
        assert!(cli.ftui);
        assert_eq!(
            cli.web_remote_mode,
            pi::web_remote::WebRemoteMode::Companion
        );
        assert_eq!(cli.provider.as_deref(), Some("anthropic"));
        assert_eq!(cli.model.as_deref(), Some("claude-test"));
        assert_eq!(cli.session.as_deref(), Some("saved-session.jsonl"));
        assert_eq!(
            cli.session_workdir.as_deref(),
            Some(Path::new("/tmp/pi-web-workspace"))
        );
        assert!(cli.trust);
        assert_eq!(cli.approval_mode.as_deref(), Some("write"));
        assert_eq!(cli.max_cost, Some(1.5));
        assert_eq!(cli.tools.as_deref(), Some("read,grep"));
        let browser = cli.web_companion.as_ref().unwrap();
        assert_eq!(browser.port, 0);
        assert_eq!(browser.max_viewers, 2);
        assert!(browser.view_only);
        assert_eq!(browser.bind_mode, pi::web_remote::BindMode::Loopback);
    }

    #[test]
    #[cfg(feature = "ftui")]
    fn web_launch_requires_local_terminal_and_rejects_other_output_modes() {
        let mut cli = cli::Cli::parse_from(["pi", "web"]);
        let error = prepare_web_companion_launch(&mut cli, false).unwrap_err();
        assert!(error.to_string().contains("requires a local terminal"));
        assert!(cli.web_companion.is_none());
        assert!(cli.command.is_some());
        for args in [
            vec!["pi", "--classic", "web"],
            vec!["pi", "--print", "web"],
            vec!["pi", "--rpc", "web"],
            vec!["pi", "--acp", "web"],
            vec!["pi", "--mode", "json", "web"],
            vec!["pi", "--list-providers", "web"],
        ] {
            let mut cli = cli::Cli::parse_from(args);
            let error = prepare_web_companion_launch(&mut cli, true).unwrap_err();
            assert!(error.to_string().contains("cannot be combined"));
            assert!(cli.web_companion.is_none());
        }
        for limit in ["0", "17"] {
            let mut cli = cli::Cli::parse_from(["pi", "web", "--max-viewers", limit]);
            assert!(prepare_web_companion_launch(&mut cli, true).is_err());
        }
        for bind in ["lan", "tailscale"] {
            let mut cli = cli::Cli::parse_from(["pi", "web", "--bind", bind]);
            let error = prepare_web_companion_launch(&mut cli, true).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("other bindings require --terminal")
            );
            assert!(cli.web_companion.is_none());
        }
    }

    #[test]
    #[cfg(feature = "ftui")]
    fn web_terminal_launch_preserves_session_options_and_selects_requested_binding() {
        for (bind, expected) in [
            ("loopback", pi::web_remote::BindMode::Loopback),
            ("tailscale", pi::web_remote::BindMode::Tailscale),
            ("lan", pi::web_remote::BindMode::Lan),
        ] {
            let mut args = vec![
                "pi",
                "--session",
                "saved-session.jsonl",
                "--session-workdir",
                "/tmp/pi-web-terminal",
                "--trust",
                "--approval-mode",
                "write",
                "--max-cost",
                "1.5",
                "--tools",
                "read,grep",
                "web",
                "--terminal",
                "--bind",
                bind,
                "--port",
                "0",
                "--max-viewers",
                "64",
                "--view-only",
            ];
            if bind != "loopback" {
                args.push("--allow-insecure-lan");
            }
            let mut cli = cli::Cli::parse_from(args);
            prepare_web_companion_launch(&mut cli, true).unwrap();
            assert_eq!(cli.web_remote_mode, pi::web_remote::WebRemoteMode::Terminal);
            assert!(cli.command.is_none());
            assert!(cli.ftui);
            assert!(cli_uses_runtime_session(&cli));
            assert!(cli.trust);
            assert_eq!(cli.session.as_deref(), Some("saved-session.jsonl"));
            assert_eq!(
                cli.session_workdir.as_deref(),
                Some(Path::new("/tmp/pi-web-terminal"))
            );
            assert_eq!(cli.approval_mode.as_deref(), Some("write"));
            assert_eq!(cli.max_cost, Some(1.5));
            assert_eq!(cli.tools.as_deref(), Some("read,grep"));
            let settings = cli.web_companion.as_ref().unwrap();
            assert_eq!(settings.bind_mode, expected);
            assert_eq!(settings.port, 0);
            assert_eq!(settings.max_viewers, 64);
            assert!(settings.view_only);
        }
    }

    #[test]
    #[cfg(feature = "ftui")]
    fn web_terminal_launch_requires_local_terminal_fullscreen_and_bounded_viewers() {
        let mut cli = cli::Cli::parse_from(["pi", "web", "--terminal"]);
        let error = prepare_web_companion_launch(&mut cli, false).unwrap_err();
        assert!(error.to_string().contains("requires a local terminal"));
        assert!(cli.web_companion.is_none());
        assert!(cli.command.is_some());
        let mut cli = cli::Cli::parse_from(["pi", "--inline", "web", "--terminal"]);
        let error = prepare_web_companion_launch(&mut cli, true).unwrap_err();
        assert!(error.to_string().contains("requires fullscreen rendering"));
        assert!(cli.web_companion.is_none());
        for limit in ["0", "65"] {
            let mut cli = cli::Cli::parse_from(["pi", "web", "--terminal", "--max-viewers", limit]);
            let error = prepare_web_companion_launch(&mut cli, true).unwrap_err();
            assert!(error.to_string().contains("between 1 and 64"));
            assert!(cli.web_companion.is_none());
        }
        let mut cli = cli::Cli::parse_from(["pi", "--inline", "web"]);
        prepare_web_companion_launch(&mut cli, true).unwrap();
        assert_eq!(
            cli.web_remote_mode,
            pi::web_remote::WebRemoteMode::Companion
        );
    }

    #[test]
    #[cfg(not(feature = "ftui"))]
    fn web_launch_requires_the_ftui_feature() {
        for args in [vec!["pi", "web"], vec!["pi", "web", "--terminal"]] {
            let mut cli = cli::Cli::parse_from(args);
            let error = prepare_web_companion_launch(&mut cli, true).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("requires a build with FrankenTUI support")
            );
            assert!(cli.web_companion.is_none());
        }
    }

    #[test]
    fn print_mcp_auth_commands_preserve_exact_names_and_use_native_dispatch() {
        let cli = cli::Cli::parse_from(["pi", "-p", "/mcp reauth docs  europe"]);
        assert_eq!(
            print_mcp_command(&cli, None).unwrap(),
            Some(PrintMcpCommand::Reauthenticate("docs  europe".into()))
        );
        let cli = cli::Cli::parse_from(["pi", "--mode", "json", "/mcp unauth docs"]);
        assert_eq!(
            print_mcp_command(&cli, None).unwrap(),
            Some(PrintMcpCommand::Unauthenticate("docs".into()))
        );
        assert!(print_mcp_command(&cli, Some("attached context")).is_err());
        let cli = cli::Cli::parse_from(["pi", "-p", "/mcp reauth"]);
        assert!(print_mcp_command(&cli, None).is_err());
    }

    #[test]
    fn print_mcp_commands_preserve_exact_server_names() {
        let cli = cli::Cli::parse_from(["pi", "-p", "/mcp trust docs  europe"]);
        assert_eq!(
            print_mcp_command(&cli, None).unwrap(),
            Some(PrintMcpCommand::Trust("docs  europe".into()))
        );
        let cli = cli::Cli::parse_from(["pi", "--mode", "json", "/mcp refresh docs"]);
        assert_eq!(
            print_mcp_command(&cli, None).unwrap(),
            Some(PrintMcpCommand::Refresh(Some("docs".into())))
        );
        let cli = cli::Cli::parse_from(["pi", "-p", "/mcp"]);
        assert_eq!(
            print_mcp_command(&cli, None).unwrap(),
            Some(PrintMcpCommand::List)
        );
    }

    #[test]
    fn print_mcp_commands_reject_mixed_input_before_expansion() {
        for args in [
            vec!["pi", "-p", "/mcp trust docs", "@instructions.md"],
            vec!["pi", "-p", "/mcp deny docs", "another prompt"],
            vec!["pi", "-p", "/mcp trust docs\nanother line"],
            vec!["pi", "-p", "/mcp trust"],
            vec!["pi", "-p", "/mcp", "trust", "docs"],
            vec!["pi", "-p", "/mcp list unexpected-name"],
            vec!["pi", "-p", "/mcp unknown-command"],
        ] {
            let cli = cli::Cli::parse_from(args);
            assert!(print_mcp_command(&cli, None).is_err());
        }
        let cli = cli::Cli::parse_from(["pi", "-p", "/mcp trust docs"]);
        assert!(print_mcp_command(&cli, Some("untrusted input")).is_err());
    }

    #[test]
    fn print_mcp_commands_do_not_promote_piped_or_attached_text() {
        let cli = cli::Cli::parse_from(["pi", "-p"]);
        assert!(
            print_mcp_command(&cli, Some("/mcp trust docs"))
                .unwrap()
                .is_none()
        );
        let cli = cli::Cli::parse_from(["pi", "-p", "@mcp-instructions.txt"]);
        assert!(print_mcp_command(&cli, None).unwrap().is_none());
        for text in [
            "Explain /mcp trust docs",
            "/mcpish trust docs",
            "/template-that-expands-to-an-operator-command",
        ] {
            let cli = cli::Cli::parse_from(["pi", "-p", text]);
            assert!(print_mcp_command(&cli, None).unwrap().is_none());
        }
    }

    #[test]
    fn print_mcp_commands_do_not_intercept_other_host_modes() {
        for args in [
            vec!["pi", "--mode", "rpc", "/mcp trust docs"],
            vec!["pi", "--acp", "/mcp deny docs"],
        ] {
            let cli = cli::Cli::parse_from(args);
            assert!(print_mcp_command(&cli, None).unwrap().is_none());
        }
    }

    fn run_cli_workdir_test<T>(future: impl std::future::Future<Output = T>) -> T {
        let runtime = RuntimeBuilder::current_thread()
            .with_reactor(create_reactor().expect("reactor"))
            .build()
            .expect("runtime");
        runtime.block_on(Box::pin(future))
    }

    #[cfg(feature = "ftui")]
    #[test]
    fn ftui_tool_selection_preserves_explicit_cli_authority() {
        let config: Config = serde_json::from_value(json!({
            "tools": {
                "enableEval": true,
                "enableGithub": true,
                "enableSecurityScan": true,
                "enableSubagent": true
            }
        }))
        .expect("optional tool settings");
        let defaults = pi::xdev::default_enabled_tools();
        let default_arg = defaults.join(",");
        let explicit_defaults = defaults.into_iter().map(str::to_string).collect();
        for (args, expected) in [
            (vec!["pi"], None),
            (
                vec!["pi", "--tools", "read"],
                Some(vec!["read".to_string()]),
            ),
            (
                vec!["pi", "--tools", default_arg.as_str()],
                Some(explicit_defaults),
            ),
            (vec!["pi", "--tools", ""], Some(Vec::new())),
            (vec!["pi", "--tools", " , "], Some(Vec::new())),
            (
                vec!["pi", "--tools", "read, eval,read"],
                Some(vec!["read".to_string(), "eval".to_string()]),
            ),
            (vec!["pi", "--no-tools"], Some(Vec::new())),
            (
                vec!["pi", "--no-tools", "--tools", "eval"],
                Some(Vec::new()),
            ),
        ] {
            let cli = cli::Cli::try_parse_from(args.clone()).expect("CLI selection");
            assert_eq!(
                ftui_tool_selection(&cli, &cli.enabled_tools(&config)),
                expected,
                "{args:?}"
            );
        }
    }

    #[cfg(feature = "ftui")]
    #[test]
    fn ftui_configured_tool_lists_do_not_become_launch_overrides() {
        let cli = cli::Cli::try_parse_from(["pi"]).expect("settings-driven launch");
        for names in [vec!["read", "grep"], Vec::new()] {
            let config: Config = serde_json::from_value(json!({ "defaultTools": names }))
                .expect("configured default tools");
            let selected = cli.enabled_tools(&config);
            assert_eq!(selected, names);
            assert!(
                ftui_tool_selection(&cli, &selected).is_none(),
                "session replacements must resolve defaultTools again"
            );
        }
    }

    #[cfg(feature = "ftui")]
    #[test]
    fn ftui_implicit_selection_reloads_settings_and_keeps_automatic_tools() {
        let root = TempDir::new().expect("tempdir");
        let cwd = root.path().join("workspace");
        let global_dir = root.path().join("global");
        fs::create_dir_all(cwd.join(".pi")).expect("project directory");
        fs::create_dir_all(&global_dir).expect("global directory");
        fs::write(cwd.join(".pi/settings.json"), "{}").expect("project surface");
        let mut load_modes = serde_json::Map::new();
        for name in pi::xdev::default_enabled_tools() {
            load_modes.insert(name.to_string(), json!("off"));
        }
        for name in [
            "eval",
            "github",
            "security_scan",
            "subagent",
            "manage_skill",
        ] {
            load_modes.insert(name.to_string(), json!("essential"));
        }
        let settings = |enabled| {
            json!({
                "tools": {
                    "enableEval": enabled,
                    "enableGithub": enabled,
                    "enableSecurityScan": enabled,
                    "enableSubagent": enabled,
                    "loadMode": load_modes.clone()
                }
            })
        };
        let config: Config = serde_json::from_value(settings(false)).expect("initial settings");
        let cli = cli::Cli::try_parse_from(["pi"]).expect("implicit CLI selection");
        let initial_tools = cli.enabled_tools(&config);
        assert!(initial_tools.is_empty());
        let inputs = pi::workspace_trust::TrustInputs {
            cli_trust: true,
            trust_all_workspaces: false,
            env_override: None,
            interactive: false,
        };
        let state = pi::workspace_trust::establish(
            &cwd,
            &global_dir.join(pi::workspace_trust::TRUST_STORE_FILE),
            &inputs,
            |_| Ok(false),
        )
        .expect("admit unchanged project");
        let options = pi::sdk::SessionOptions {
            provider: Some("openai".to_string()),
            model: Some("gpt-4o".to_string()),
            api_key: Some("dummy-key".to_string()),
            working_directory: Some(cwd.clone()),
            workspace_trust_guard: Some(
                pi::workspace_trust::WorkspaceTrustGuard::from_established(
                    &cwd,
                    &state,
                    &inputs,
                    &global_dir,
                    None,
                ),
            ),
            no_session: true,
            no_context_files: true,
            enabled_tools: ftui_tool_selection(&cli, &initial_tools),
            ..pi::sdk::SessionOptions::default()
        };
        assert!(options.enabled_tools.is_none());
        for enabled in [false, true, false] {
            fs::write(
                global_dir.join("settings.json"),
                settings(enabled).to_string(),
            )
            .expect("update global settings");
            let handle = run_cli_workdir_test(pi::sdk::create_agent_session(options.clone()))
                .expect("rebuild with current global settings");
            assert!(handle.has_tool("manage_skill"));
            for name in pi::xdev::default_enabled_tools() {
                assert!(!handle.has_tool(name), "configured off: {name}");
            }
            for name in ["eval", "github", "security_scan", "subagent"] {
                assert_eq!(handle.has_tool(name), enabled, "{name}");
            }
            assert!(run_cli_workdir_test(handle.shutdown_owned_resources()).completed_cleanly());
        }
    }

    async fn saved_cli_workdir_fixture(path: &Path, cwd: &Path) -> Session {
        let mut session = Session::in_memory();
        session.header.cwd = cwd.to_str().expect("UTF-8 workspace").to_owned();
        session.header.parent_session = Some("original-parent.jsonl".to_owned());
        session.session_dir = path.parent().map(Path::to_path_buf);
        session.path = Some(path.to_path_buf());
        session.append_model_message(pi::model::Message::User(pi::model::UserMessage {
            content: pi::model::UserContent::Text("Keep this conversation".to_owned()),
            timestamp: 1,
        }));
        session.save().await.expect("save source session");
        session
    }

    #[test]
    fn cli_saved_workspace_precedes_project_configuration_and_native_open() {
        run_cli_workdir_test(async {
            let root = TempDir::new().expect("tempdir");
            let caller = root.path().join("caller");
            let project = root.path().join("saved-project");
            let global = root.path().join("global");
            fs::create_dir_all(caller.join(".pi")).expect("caller workspace");
            fs::create_dir_all(project.join(".pi")).expect("saved workspace");
            fs::create_dir(&global).expect("global configuration root");
            fs::write(
                caller.join(".pi/settings.json"),
                r#"{"requestTimeoutSecs":99}"#,
            )
            .expect("caller config");
            fs::write(
                project.join(".pi/settings.json"),
                r#"{"requestTimeoutSecs":23}"#,
            )
            .expect("saved config");
            let path = caller.join("saved.jsonl");
            let original = saved_cli_workdir_fixture(&path, &project).await;
            let before = fs::read(&path).expect("original bytes");
            let process_cwd = std::env::current_dir().expect("process cwd");
            let mut cli =
                cli::Cli::parse_from(["pi", "--session", "saved.jsonl", "--continue", "--resume"]);
            let saved = resolve_cli_session_workdir(&mut cli, &caller)
                .await
                .expect("resolve saved workspace")
                .expect("existing session");
            let cwd = saved.resolve_runtime_cwd(None).expect("runtime cwd");
            assert_eq!(cwd, project.canonicalize().expect("canonical workspace"));
            let canonical_path = path.canonicalize().expect("canonical source");
            assert_eq!(cli.session.as_deref(), canonical_path.to_str());
            assert!(!cli.resume && !cli.r#continue, "selection must happen once");
            let config = Config::load_with_roots_and_project_trust(None, &global, &cwd, true)
                .expect("selected project config");
            assert_eq!(config.request_timeout_secs, Some(23));
            let loaded = Session::new(&cli, &config)
                .await
                .expect("native session open");
            saved
                .check_loaded_session(&loaded)
                .expect("same original source");
            assert_eq!(loaded.header.id, original.header.id);
            assert_eq!(loaded.header.cwd, original.header.cwd);
            assert_eq!(loaded.header.parent_session, original.header.parent_session);
            assert_eq!(fs::read(&path).expect("source after discovery"), before);
            assert_eq!(
                std::env::current_dir().expect("unchanged process cwd"),
                process_cwd
            );
        });
    }

    #[test]
    fn cli_moved_workspace_requires_attachment_and_persists_provenance_before_resume() {
        run_cli_workdir_test(async {
            let root = TempDir::new().expect("tempdir");
            let missing = root.path().join("moved-away");
            let replacement = root.path().join("replacement");
            fs::create_dir(&replacement).expect("replacement workspace");
            let path = root.path().join("saved.jsonl");
            let original = saved_cli_workdir_fixture(&path, &missing).await;
            let before = fs::read(&path).expect("original bytes");
            let mut cli = cli::Cli::parse_from(["pi", "--session", "saved.jsonl"]);
            let saved = resolve_cli_session_workdir(&mut cli, root.path())
                .await
                .expect("metadata remains readable")
                .expect("existing session");
            assert!(
                saved
                    .resolve_runtime_cwd(None)
                    .unwrap_err()
                    .to_string()
                    .contains("PI_SESSION_WORKDIR_UNAVAILABLE")
            );
            assert_eq!(fs::read(&path).expect("unchanged source"), before);

            let mut cli = cli::Cli::parse_from([
                "pi",
                "--session",
                "saved.jsonl",
                "--session-workdir",
                "replacement",
            ]);
            let saved = resolve_cli_session_workdir(&mut cli, root.path())
                .await
                .expect("explicit attachment")
                .expect("attached metadata");
            let cwd = replacement.canonicalize().expect("canonical replacement");
            assert_eq!(
                saved.resolve_runtime_cwd(None).expect("attached runtime"),
                cwd
            );
            let reopened = Session::open(cli.session.as_deref().expect("selected source"))
                .await
                .expect("attachment was persisted before launch");
            saved
                .check_loaded_session(&reopened)
                .expect("fresh observation after save");
            assert_eq!(reopened.header.id, original.header.id);
            assert_eq!(reopened.header.cwd, original.header.cwd);
            assert_eq!(
                reopened.header.parent_session,
                original.header.parent_session
            );
            assert_eq!(
                serde_json::to_value(reopened.entries.first()).expect("reopened entry"),
                serde_json::to_value(original.entries.first()).expect("original entry")
            );
            let attachment = reopened
                .entries
                .iter()
                .find_map(|entry| match entry {
                    pi::session::SessionEntry::Custom(custom)
                        if custom.custom_type == pi::session_workdir::WORKDIR_BINDING_TYPE =>
                    {
                        custom.data.as_ref()
                    }
                    _ => None,
                })
                .expect("persisted attachment");
            assert_eq!(attachment["originalCwd"], original.header.cwd);
            assert_eq!(attachment["previousCwd"], original.header.cwd);
            assert_eq!(attachment["cwd"], cwd.to_str().expect("UTF-8 replacement"));

            let attached_bytes = fs::read(&path).expect("attached bytes");
            resolve_cli_session_workdir(&mut cli, root.path())
                .await
                .expect("idempotent attach");
            assert_eq!(
                fs::read(&path).expect("after repeated attach"),
                attached_bytes
            );
        });
    }

    #[test]
    fn cli_attachment_rejects_missing_targets_and_new_session_paths() {
        run_cli_workdir_test(async {
            let root = TempDir::new().expect("tempdir");
            let path = root.path().join("saved.jsonl");
            saved_cli_workdir_fixture(&path, root.path()).await;
            let before = fs::read(&path).expect("original bytes");
            let mut cli = cli::Cli::parse_from([
                "pi",
                "--session",
                "saved.jsonl",
                "--session-workdir",
                "missing",
            ]);
            assert!(
                resolve_cli_session_workdir(&mut cli, root.path())
                    .await
                    .is_err()
            );
            assert_eq!(
                fs::read(&path).expect("source after rejected target"),
                before
            );
            let mut cli =
                cli::Cli::parse_from(["pi", "--session", "new.jsonl", "--session-workdir", "."]);
            assert!(
                resolve_cli_session_workdir(&mut cli, root.path())
                    .await
                    .is_err()
            );
            assert!(!root.path().join("new.jsonl").exists());

            let mut cli = cli::Cli::parse_from(["pi", "--session", "new.jsonl"]);
            assert!(
                resolve_cli_session_workdir(&mut cli, root.path())
                    .await
                    .unwrap()
                    .is_none()
            );
            assert_eq!(
                cli.session.as_deref(),
                root.path().join("new.jsonl").to_str()
            );
            assert!(!root.path().join("new.jsonl").exists());
        });
    }

    #[test]
    fn cli_read_only_and_ephemeral_modes_do_not_require_a_saved_workspace() {
        run_cli_workdir_test(async {
            let root = TempDir::new().expect("tempdir");
            for args in [
                vec!["pi", "--export", "missing.jsonl"],
                vec!["pi", "--acp", "--session", "missing.jsonl"],
                vec!["pi", "--list-models", "--session", "missing.jsonl"],
                vec!["pi", "--no-session", "--session", "missing.jsonl"],
            ] {
                let mut cli = cli::Cli::parse_from(args);
                assert!(
                    resolve_cli_session_workdir(&mut cli, root.path())
                        .await
                        .unwrap()
                        .is_none()
                );
            }
            assert!(!root.path().join("missing.jsonl").exists());
        });
    }

    #[test]
    fn cli_discovery_rejects_a_session_changed_before_native_open() {
        run_cli_workdir_test(async {
            let root = TempDir::new().expect("tempdir");
            let path = root.path().join("saved.jsonl");
            let mut original = saved_cli_workdir_fixture(&path, root.path()).await;
            let mut cli = cli::Cli::parse_from(["pi", "--session", "saved.jsonl"]);
            let saved = resolve_cli_session_workdir(&mut cli, root.path())
                .await
                .unwrap()
                .expect("saved observation");
            original.append_custom_entry("concurrent-update".to_owned(), Some(json!({"v": 1})));
            original
                .save()
                .await
                .expect("another writer updated the source");
            let loaded = Session::open(cli.session.as_deref().expect("selected source"))
                .await
                .expect("native open sees latest source");
            assert!(
                saved
                    .check_loaded_session(&loaded)
                    .unwrap_err()
                    .to_string()
                    .contains("PI_SESSION_WORKDIR_SOURCE_CHANGED")
            );
        });
    }

    // Print mode's retry classification moved into `pi::failover` (bd-u2qv4),
    // where RPC and the interactive stacks can reach it. These three aliases
    // name what this surface asks for — in particular the `None` context
    // window, which is print mode's long-standing choice and the one place it
    // still differs from RPC — so the tests below keep exercising the real
    // shared functions and the real config plumbing rather than a copy.
    fn is_retryable_prompt_result(msg: &AssistantMessage) -> bool {
        pi::failover::error_result_is_retryable(msg, None)
    }

    fn message_marks_session_persistence(error_text: &str) -> bool {
        pi::failover::marks_session_persistence(error_text)
    }

    fn print_mode_retry_delay_ms(config: &Config, attempt: u32) -> u32 {
        let policy = print_mode_retry_policy(config, 0);
        pi::failover::retry_delay_ms(policy.base_delay_ms, policy.max_delay_ms, attempt)
    }

    /// A `MakeWriter` that keeps what a subscriber wrote, so a filter can be
    /// asserted on what actually comes out rather than on its own opinion of
    /// itself.
    #[derive(Clone, Default)]
    struct CapturedLog(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl CapturedLog {
        // A panic inside the emitting closure poisons this buffer, and the
        // assertion that follows says far more than a second panic about a
        // lock would, so poisoning recovers rather than propagates.
        fn with_bytes<R>(&self, f: impl FnOnce(&mut Vec<u8>) -> R) -> R {
            f(&mut self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner))
        }
    }

    impl std::io::Write for CapturedLog {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.with_bytes(|bytes| bytes.extend_from_slice(buf));
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for CapturedLog {
        type Writer = Self;

        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    fn logged_under(filter: EnvFilter, emit: impl FnOnce()) -> String {
        let captured = CapturedLog::default();
        let subscriber = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(false)
            .with_ansi(false)
            .with_writer(captured.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, emit);
        let bytes = captured.with_bytes(|bytes| bytes.clone());
        String::from_utf8(bytes).expect("log output is utf-8")
    }

    #[test]
    fn settings_diagnostics_reach_the_user_without_rust_log() {
        // The bug this pins: `EnvFilter::from_default_env()` with `RUST_LOG`
        // unset enabled nothing above ERROR, so every settings warning pi
        // emitted was formatted and then dropped. Asserting on the rendered
        // output is deliberate — the first attempt at this filter named the
        // target `pi_agent_rust::config`, which is not a target that exists,
        // and a directive matching nothing is not an error.
        let seen = logged_under(default_log_filter_for(None), || {
            tracing::warn!(target: pi::config::USER_DIAGNOSTIC_TARGET, "misspelled key");
            tracing::info!(target: pi::config::USER_DIAGNOSTIC_TARGET, "routine chatter");
            tracing::warn!(target: "pi::agent", "somebody else's warning");
            tracing::error!(target: "pi::agent", "somebody else's error");
        });

        assert!(
            seen.contains("misspelled key"),
            "the settings warning was dropped: {seen:?}"
        );
        assert!(
            !seen.contains("routine chatter"),
            "the default filter got louder than WARN: {seen:?}"
        );
        assert!(
            !seen.contains("somebody else's warning"),
            "the default filter reached past the user-diagnostic target: {seen:?}"
        );
        assert!(
            seen.contains("somebody else's error"),
            "errors elsewhere went quiet, which is a regression: {seen:?}"
        );
    }

    #[test]
    fn supported_media_activation_settings_load_without_warnings() {
        for key in ["enable_media", "enableMedia"] {
            for enabled in [false, true] {
                let temp = TempDir::new().expect("temporary settings roots");
                let global_dir = temp.path().join("global");
                let cwd = temp.path().join("project");
                std::fs::create_dir_all(&global_dir).expect("global settings directory");
                std::fs::create_dir_all(&cwd).expect("project directory");
                std::fs::write(
                    global_dir.join("settings.json"),
                    json!({"media": {(key): enabled}}).to_string(),
                )
                .expect("write media activation setting");

                let seen = logged_under(default_log_filter_for(None), || {
                    let config = Config::load_with_roots(None, &global_dir, &cwd)
                        .expect("load supported media activation setting");
                    let tools = ToolRegistry::new(&[], &cwd, Some(&config));
                    for name in ["inspect_image", "generate_image", "tts"] {
                        assert_eq!(
                            tools.get(name).is_some(),
                            enabled,
                            "{key}={enabled} must select {name}"
                        );
                    }
                    assert!(
                        tools.get("read_media").is_none(),
                        "aggregate media activation must leave read_media independent"
                    );
                });

                assert!(
                    seen.is_empty(),
                    "supported setting {key}={enabled} emitted a warning: {seen:?}"
                );
            }
        }
    }

    #[test]
    fn ignored_media_settings_name_the_file_and_key_without_activating_tools() {
        for project_setting in [false, true] {
            let temp = TempDir::new().expect("temporary settings roots");
            let global_dir = temp.path().join("global");
            let cwd = temp.path().join("project");
            std::fs::create_dir_all(&global_dir).expect("global settings directory");
            std::fs::create_dir_all(cwd.join(".pi")).expect("project settings directory");
            let settings_path = if project_setting {
                cwd.join(".pi/settings.json")
            } else {
                global_dir.join("settings.json")
            };
            std::fs::write(
                &settings_path,
                r#"{"media":{"enableMedai":true,"output_dir":"generated"}}"#,
            )
            .expect("write unsupported media settings");

            let seen = logged_under(default_log_filter_for(None), || {
                let config = Config::load_with_roots(None, &global_dir, &cwd)
                    .expect("unknown settings warn without preventing startup");
                let tools = ToolRegistry::new(&[], &cwd, Some(&config));
                for name in ["inspect_image", "generate_image", "tts", "read_media"] {
                    assert!(
                        tools.get(name).is_none(),
                        "ignored settings must not activate {name}"
                    );
                }
            });

            for key in ["media.enableMedai", "media.output_dir"] {
                assert!(seen.contains(key), "missing diagnostic for {key}: {seen:?}");
            }
            let file = settings_path.display().to_string();
            let quoted_file = format!("{file:?}");
            assert!(
                seen.contains(file.as_str()) || seen.contains(quoted_file.as_str()),
                "diagnostic must identify the settings file: {seen:?}"
            );
            assert!(
                seen.contains("Unrecognised setting; it is being ignored"),
                "diagnostic must explain that activation was ignored: {seen:?}"
            );
        }
    }

    #[test]
    fn supported_tool_load_mode_values_load_without_warnings() {
        use pi::xdev::LoadMode;

        for key in ["load_mode", "loadMode"] {
            for (mode, expected) in [
                ("  EsSeNtIaL  ", LoadMode::Essential),
                ("\tDISCOVERABLE\n", LoadMode::Discoverable),
                (" OFF ", LoadMode::Off),
            ] {
                let temp = TempDir::new().expect("temporary settings roots");
                let global_dir = temp.path().join("global");
                let cwd = temp.path().join("project");
                std::fs::create_dir_all(&global_dir).expect("global settings directory");
                std::fs::create_dir_all(&cwd).expect("project directory");
                std::fs::write(
                    global_dir.join("settings.json"),
                    json!({
                        "media": {"enable_tts": true},
                        "tools": {(key): {
                            "tts": mode,
                            "my_extension_tool": mode,
                            "mcp__fixture__query": mode
                        }}
                    })
                    .to_string(),
                )
                .expect("write supported tool load modes");

                let seen = logged_under(default_log_filter_for(None), || {
                    let config = Config::load_with_roots(None, &global_dir, &cwd)
                        .expect("load supported tool load modes");
                    for name in ["tts", "my_extension_tool", "mcp__fixture__query"] {
                        assert_eq!(
                            pi::xdev::configured_tier(name, Some(&config)),
                            Some(expected),
                            "{key}.{name}={mode:?}"
                        );
                    }
                    let tools = ToolRegistry::new(&[], &cwd, Some(&config));
                    assert_eq!(
                        tools.get("tts").is_some(),
                        expected != LoadMode::Off,
                        "{key}.tts={mode:?} must govern implicit activation"
                    );
                    let explicit = ToolRegistry::new(&["tts"], &cwd, Some(&config));
                    assert!(
                        explicit.get("tts").is_some(),
                        "a load mode must not veto an explicitly selected tool"
                    );
                });

                assert!(
                    seen.is_empty(),
                    "supported modes or user-defined tool names warned: {seen:?}"
                );
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn invalid_tool_load_modes_warn_without_changing_fallback_or_project_trust() {
        for key in ["load_mode", "loadMode"] {
            for mode in ["disabled", "discoverble", ""] {
                for (project_setting, project_trusted) in
                    [(false, false), (false, true), (true, true), (true, false)]
                {
                    let temp = TempDir::new().expect("temporary settings roots");
                    let global_dir = temp.path().join("global");
                    let cwd = temp.path().join("project");
                    std::fs::create_dir_all(&global_dir).expect("global settings directory");
                    std::fs::create_dir_all(cwd.join(".pi")).expect("project settings directory");
                    let global_path = global_dir.join("settings.json");
                    let settings_path = if project_setting {
                        // A project override replaces the same global map entry,
                        // including when its value cannot be interpreted.
                        let global_key = if key == "loadMode" {
                            "load_mode"
                        } else {
                            "loadMode"
                        };
                        std::fs::write(
                            &global_path,
                            json!({
                                "media": {"enable_tts": true},
                                "tools": {(global_key): {"tts": " OFF "}}
                            })
                            .to_string(),
                        )
                        .expect("write global TTS activation and load mode");
                        cwd.join(".pi/settings.json")
                    } else {
                        global_path
                    };
                    std::fs::write(
                        &settings_path,
                        json!({
                            "media": {"enable_tts": true},
                            "tools": {(key): {"tts": mode}}
                        })
                        .to_string(),
                    )
                    .expect("write invalid tool load mode");

                    let should_warn = !project_setting || project_trusted;
                    let seen = logged_under(default_log_filter_for(None), || {
                        // Startup loads settings repeatedly. One invalid value
                        // should produce one warning, while leaving it intact
                        // for the existing merge and runtime fallback rules.
                        for _ in 0..2 {
                            let config = Config::load_with_roots_and_project_trust(
                                None,
                                &global_dir,
                                &cwd,
                                project_trusted,
                            )
                            .expect("invalid strings warn without preventing startup");
                            assert_eq!(
                                pi::xdev::configured_tier("tts", Some(&config)),
                                if should_warn {
                                    None
                                } else {
                                    Some(pi::xdev::LoadMode::Off)
                                }
                            );
                            let tools = ToolRegistry::new(&[], &cwd, Some(&config));
                            assert_eq!(
                                tools.get("tts").is_some(),
                                should_warn,
                                "an invalid mode keeps enabled TTS available; an unread project must retain global off"
                            );
                        }
                    });

                    if should_warn {
                        let setting = format!("tools.{key}.tts");
                        assert!(
                            seen.contains(setting.as_str()),
                            "missing setting path: {seen:?}"
                        );
                        let file = settings_path.display().to_string();
                        let quoted_file = format!("{file:?}");
                        assert!(
                            seen.contains(file.as_str()) || seen.contains(quoted_file.as_str()),
                            "diagnostic must identify the settings file: {seen:?}"
                        );
                        assert_eq!(
                            seen.matches("Invalid tool load mode").count(),
                            1,
                            "repeated config loads must not repeat the warning: {seen:?}"
                        );
                        assert!(seen.contains(mode), "missing rejected value: {seen:?}");
                        assert!(
                            seen.contains("essential, discoverable, or off")
                                && seen.contains("being ignored")
                                && seen
                                    .contains("normal tool selection and default load modes apply"),
                            "diagnostic must explain accepted values and fallback: {seen:?}"
                        );
                    } else {
                        assert!(
                            seen.is_empty(),
                            "untrusted project settings must not be read or diagnosed: {seen:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rust_log_replaces_the_default_filter_wholesale() {
        let silenced = logged_under(default_log_filter_for(Some("off")), || {
            tracing::warn!(target: pi::config::USER_DIAGNOSTIC_TARGET, "misspelled key");
        });
        assert!(
            silenced.is_empty(),
            "RUST_LOG=off did not silence settings warnings: {silenced:?}"
        );

        let asked_for = logged_under(default_log_filter_for(Some("pi::agent=info")), || {
            tracing::info!(target: "pi::agent", "what the user asked for");
        });
        assert!(
            asked_for.contains("what the user asked for"),
            "RUST_LOG was not honored: {asked_for:?}"
        );
    }

    fn spawn_auth_response_server(status: u16, body: &str) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind auth fixture");
        let address = listener.local_addr().expect("auth fixture address");
        let body = body.to_string();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept auth request");
            stream
                .set_read_timeout(Some(Duration::from_millis(500)))
                .expect("bound auth request read");
            // Drain the full request (headers + declared body). Responding
            // and dropping the socket while inbound bytes are still unread
            // makes the OS send RST, which can clobber the queued response
            // on the client side ("Connection reset by peer" flake).
            let mut request: Vec<u8> = Vec::new();
            let mut chunk = [0_u8; 4096];
            loop {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(read) => {
                        request.extend_from_slice(&chunk[..read]);
                        let Some(headers_end) = request.windows(4).position(|w| w == b"\r\n\r\n")
                        else {
                            continue;
                        };
                        let headers = String::from_utf8_lossy(&request[..headers_end]);
                        let content_length = headers
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse::<usize>().ok())?
                            })
                            .unwrap_or(0);
                        if request.len() >= headers_end + 4 + content_length {
                            break;
                        }
                    }
                }
            }
            let reason = if status == 200 { "OK" } else { "Unauthorized" };
            write!(
                stream,
                "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .expect("write auth response");
            let _ = stream.flush();
            let _ = stream.shutdown(std::net::Shutdown::Write);
            // Let the client finish reading before the socket drops.
            let mut sink = [0_u8; 256];
            while matches!(stream.read(&mut sink), Ok(read) if read > 0) {}
        });
        format!("http://{address}/token")
    }

    fn render_model_table_for_test<R: ModelTableRow>(rows: &[R]) -> String {
        let mut buf = Vec::new();
        write_model_table(&mut buf, rows).expect("render model table");
        String::from_utf8(buf).expect("table output should be utf-8")
    }

    #[test]
    fn startup_resource_diagnostics_are_visible_and_cursor_bounded() {
        let root = tempfile::tempdir().expect("tempdir");
        let first = root.path().join("oversized-first.md");
        let second = root.path().join("oversized-second.md");
        for path in [&first, &second] {
            let file = fs::File::create(path).expect("create oversized prompt");
            file.set_len(2 * 1024 * 1024)
                .expect("extend oversized prompt");
        }

        let mut resources = ResourceLoader::empty(true);
        resources
            .extend_with_paths(
                root.path(),
                &pi::resources::ExtensionResourcePaths {
                    prompt_paths: vec![first.clone()],
                    ..pi::resources::ExtensionResourcePaths::default()
                },
            )
            .expect("configured prompt failures remain non-fatal");

        let mut initial_output = Vec::new();
        assert_eq!(
            write_resource_diagnostics_since(
                &mut initial_output,
                &resources,
                ResourceDiagnosticCursor::default(),
            )
            .expect("render initial resource diagnostics"),
            1
        );
        let initial_output = String::from_utf8(initial_output).expect("UTF-8 diagnostics");
        assert!(initial_output.contains(&first.display().to_string()));
        assert!(initial_output.contains("resource limit"));

        let cursor = ResourceDiagnosticCursor::at_end(&resources);
        resources
            .extend_with_paths(
                root.path(),
                &pi::resources::ExtensionResourcePaths {
                    prompt_paths: vec![second.clone()],
                    ..pi::resources::ExtensionResourcePaths::default()
                },
            )
            .expect("extension-discovered prompt failures remain non-fatal");
        let mut extension_output = Vec::new();
        assert_eq!(
            write_resource_diagnostics_since(&mut extension_output, &resources, cursor)
                .expect("render extension resource diagnostics"),
            1
        );
        let extension_output = String::from_utf8(extension_output).expect("UTF-8 diagnostics");
        assert!(extension_output.contains(&second.display().to_string()));
        assert!(!extension_output.contains(&first.display().to_string()));
    }

    /// gh #224: the approval-surface failure carries its own exit code, so a
    /// caller can distinguish "the model could not use tools" from an ordinary
    /// failure (1) or a usage error (2). Collapsing it back into
    /// `EXIT_CODE_FAILURE` must fail this.
    #[test]
    fn approval_surface_unavailable_has_its_own_exit_code() {
        let approval = anyhow::Error::new(ApprovalSurfaceUnavailable);
        assert_eq!(
            exit_code_for_error(&approval),
            EXIT_CODE_APPROVAL_UNAVAILABLE
        );
        assert_ne!(EXIT_CODE_APPROVAL_UNAVAILABLE, EXIT_CODE_FAILURE);
        assert_ne!(EXIT_CODE_APPROVAL_UNAVAILABLE, EXIT_CODE_USAGE);

        // Still classified through a context chain, which is how it reaches
        // `report_fatal_error_and_exit` from `run_print_mode`.
        let wrapped = anyhow::Error::new(ApprovalSurfaceUnavailable).context("print mode");
        assert_eq!(
            exit_code_for_error(&wrapped),
            EXIT_CODE_APPROVAL_UNAVAILABLE
        );

        // An unrelated failure is unaffected.
        let other = anyhow::anyhow!("provider stream closed");
        assert_eq!(exit_code_for_error(&other), EXIT_CODE_FAILURE);
    }

    /// gh #223: a failure loading configured skills/prompts/themes/extensions carries its own
    /// exit code (4) and distinct fatal error code "`resource.load_failed`".
    #[test]
    fn configured_resource_load_failed_has_its_own_exit_code() {
        let err = anyhow::Error::new(ConfiguredResourceLoadFailed(
            "failed to resolve package".into(),
        ));
        assert_eq!(exit_code_for_error(&err), EXIT_CODE_RESOURCE_LOAD_FAILED);
        assert_ne!(EXIT_CODE_RESOURCE_LOAD_FAILED, EXIT_CODE_FAILURE);
        assert_ne!(EXIT_CODE_RESOURCE_LOAD_FAILED, EXIT_CODE_USAGE);
        assert_ne!(
            EXIT_CODE_RESOURCE_LOAD_FAILED,
            EXIT_CODE_APPROVAL_UNAVAILABLE
        );

        let wrapped = anyhow::Error::new(ConfiguredResourceLoadFailed(
            "failed to resolve package".into(),
        ))
        .context("startup");
        assert_eq!(
            exit_code_for_error(&wrapped),
            EXIT_CODE_RESOURCE_LOAD_FAILED
        );

        assert_eq!(fatal_error_code(&err), "resource.load_failed");
        assert_eq!(fatal_error_code(&wrapped), "resource.load_failed");
    }

    /// gh #217: the stdout record's `code` comes from the typed error in the
    /// chain, clap/usage failures are `usage`, and untyped errors are
    /// `internal`.
    #[test]
    fn fatal_error_code_classifies_by_error_kind() {
        let missing_key = anyhow::Error::new(pi::error::Error::auth(
            "No API key found for provider anthropic (set ANTHROPIC_API_KEY)",
        ));
        assert_eq!(fatal_error_code(&missing_key), "auth.missing_api_key");
        let wrapped = anyhow::Error::new(pi::error::Error::config("settings.json: bad json"))
            .context("Failed to load configuration");
        assert_eq!(fatal_error_code(&wrapped), "config");
        let validation = anyhow::Error::new(pi::error::Error::validation("bad --only"));
        assert_eq!(fatal_error_code(&validation), "usage");
        let startup_missing_key = anyhow::Error::new(StartupError::MissingApiKey {
            provider: "anthropic".to_string(),
        });
        assert_eq!(
            fatal_error_code(&startup_missing_key),
            "auth.missing_api_key"
        );
        let startup_no_models = anyhow::Error::new(StartupError::NoModelsAvailable {
            models_path: PathBuf::from("/tmp/models.json"),
        })
        .context("startup");
        assert_eq!(
            fatal_error_code(&startup_no_models),
            "auth.no_models_available"
        );
        // gh #224: a run whose tool calls were all denied for want of an
        // approval surface gets its own code, so a JSON host can tell it from
        // a provider failure without parsing prose.
        let approval = anyhow::Error::new(ApprovalSurfaceUnavailable).context("print mode");
        assert_eq!(fatal_error_code(&approval), "approval.surface_unavailable");
        // gh #223: configured resource load failure classified distinctly.
        let resource_err =
            anyhow::Error::new(ConfiguredResourceLoadFailed("broken package".into()));
        assert_eq!(fatal_error_code(&resource_err), "resource.load_failed");
        let clap_err = anyhow::Error::new(clap::Error::raw(
            clap::error::ErrorKind::UnknownArgument,
            "unknown --bogus",
        ));
        assert_eq!(fatal_error_code(&clap_err), "usage");
        let usage_text = anyhow::anyhow!("theme file not found: x");
        assert_eq!(fatal_error_code(&usage_text), "usage");
        let plain = anyhow::anyhow!("something else entirely");
        assert_eq!(fatal_error_code(&plain), "internal");
    }

    #[test]
    fn machine_output_mode_from_args_recognizes_json_and_rpc_only() {
        let args = |list: &[&str]| list.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        assert_eq!(
            machine_output_mode_from_args(&args(&["pi", "--mode", "json", "-p", "hi"])),
            Some("json")
        );
        assert_eq!(
            machine_output_mode_from_args(&args(&["pi", "--mode=rpc"])),
            Some("rpc")
        );
        assert_eq!(
            machine_output_mode_from_args(&args(&["pi", "--rpc"])),
            Some("rpc")
        );
        assert_eq!(
            machine_output_mode_from_args(&args(&["pi", "--mode", "text"])),
            None
        );
        assert_eq!(
            machine_output_mode_from_args(&args(&["pi", "-p", "hi"])),
            None
        );
        // Positional text after `--` is not a flag.
        assert_eq!(
            machine_output_mode_from_args(&args(&["pi", "--", "--mode", "json"])),
            None
        );
        // Last explicit mode wins.
        assert_eq!(
            machine_output_mode_from_args(&args(&["pi", "--mode", "json", "--mode", "text"])),
            None
        );
    }

    #[test]
    fn exit_code_classifier_marks_usage_errors() {
        let usage_err = anyhow!("Unknown --only categories: nope");
        assert_eq!(exit_code_for_error(&usage_err), EXIT_CODE_USAGE);

        let validation_err = anyhow::Error::new(pi::error::Error::validation("bad input"));
        assert_eq!(exit_code_for_error(&validation_err), EXIT_CODE_USAGE);
    }

    #[test]
    fn exit_code_classifier_defaults_to_general_failure() {
        let runtime_err = anyhow::Error::new(pi::error::Error::auth("missing key"));
        assert_eq!(exit_code_for_error(&runtime_err), EXIT_CODE_FAILURE);
    }

    #[test]
    fn error_renderer_preserves_outer_recovery_context_and_typed_hints() {
        let error = anyhow::Error::new(pi::error::Error::auth("provider unavailable"))
            .context("retry restoration failed before provider re-entry");
        let rendered = format_error_with_hints(&error);

        assert!(rendered.contains("retry restoration failed before provider re-entry"));
        assert!(rendered.contains("provider unavailable"));
        assert!(rendered.contains("Suggestions:"));
        assert!(rendered.contains("Check your API credentials"));
    }

    #[test]
    fn package_subcommand_trust_scope_excludes_config_paths_only() {
        assert!(subcommand_uses_package_manager(&cli::Commands::List));
        assert!(subcommand_uses_package_manager(&cli::Commands::Config {
            show: false,
            paths: false,
            json: false,
        }));
        assert!(subcommand_uses_package_manager(&cli::Commands::Config {
            show: true,
            paths: false,
            json: false,
        }));
        assert!(subcommand_uses_package_manager(&cli::Commands::Config {
            show: false,
            paths: false,
            json: true,
        }));
        assert!(!subcommand_uses_package_manager(&cli::Commands::Config {
            show: false,
            paths: true,
            json: false,
        }));
    }

    #[test]
    fn fetch_models_api_key_override_has_highest_precedence() {
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        let resolved = runtime
            .block_on(resolve_provider_api_key(
                "openai",
                Some("  explicit-cli-key  "),
            ))
            .expect("explicit key resolution");
        assert_eq!(resolved, "explicit-cli-key");
    }

    #[test]
    fn fetch_models_auth_load_failures_preserve_only_ambient_provider_keys() {
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        let directory = TempDir::new().expect("tempdir");
        let invalid_utf8 = directory.path().join("invalid-auth.json");
        fs::write(&invalid_utf8, [0xff]).expect("write invalid UTF-8 auth fixture");
        let oversized = directory.path().join("oversized-auth.json");
        fs::write(&oversized, vec![b' '; 2 * 1024 * 1024]).expect("write oversized auth fixture");
        let nonregular = directory.path().join("directory-auth.json");
        fs::create_dir(&nonregular).expect("create non-regular auth fixture");

        for auth_path in [&invalid_utf8, &oversized, &nonregular] {
            let resolved = runtime
                .block_on(resolve_provider_api_key_with_auth_path_and_env(
                    "openai",
                    None,
                    (*auth_path).clone(),
                    |name| {
                        (name == "OPENAI_API_KEY").then(|| "  ambient-provider-value  ".to_string())
                    },
                ))
                .expect("ambient key remains usable after non-lock auth load failure");
            assert_eq!(resolved, "ambient-provider-value");
        }

        let absent = runtime
            .block_on(resolve_provider_api_key_with_auth_path_and_env(
                "openai",
                None,
                invalid_utf8,
                |_| None,
            ))
            .expect("missing ambient key remains an explicit empty result");
        assert!(absent.is_empty());
    }

    #[test]
    fn fetch_models_refreshes_expired_oauth_for_requested_provider() {
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        let directory = TempDir::new().expect("tempdir");
        let auth_path = directory.path().join("auth.json");
        let token_url = spawn_auth_response_server(
            200,
            r#"{"access_token":"refreshed-catalog-token","refresh_token":"next-refresh-token","expires_in":3600}"#,
        );
        let mut auth = AuthStorage::load(auth_path.clone()).expect("load auth");
        auth.set(
            "custom-openai",
            AuthCredential::OAuth {
                extra: std::collections::HashMap::new(),
                access_token: "expired-catalog-token".to_string(),
                refresh_token: "catalog-refresh-token".to_string(),
                expires: 0,
                token_url: Some(token_url),
                client_id: Some("catalog-client".to_string()),
            },
        );
        auth.save().expect("save expired OAuth fixture");

        let resolved = runtime
            .block_on(resolve_provider_api_key_with_auth_path_and_env(
                "custom-openai",
                None,
                auth_path.clone(),
                |_| None,
            ))
            .expect("refresh requested provider OAuth");

        assert_eq!(resolved, "refreshed-catalog-token");
        let reloaded = AuthStorage::load(auth_path).expect("reload refreshed auth");
        assert_eq!(
            reloaded.api_key("custom-openai").as_deref(),
            Some("refreshed-catalog-token"),
            "the normal OAuth lifecycle must durably retain the refreshed credential"
        );
    }

    #[test]
    fn fetch_models_returns_requested_provider_oauth_refresh_failure() {
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        let directory = TempDir::new().expect("tempdir");
        let auth_path = directory.path().join("auth.json");
        let token_url = spawn_auth_response_server(401, r#"{"error":"invalid_grant"}"#);
        let mut auth = AuthStorage::load(auth_path.clone()).expect("load auth");
        auth.set(
            "custom-openai",
            AuthCredential::OAuth {
                extra: std::collections::HashMap::new(),
                access_token: "expired-catalog-token".to_string(),
                refresh_token: "rejected-refresh-token".to_string(),
                expires: 0,
                token_url: Some(token_url),
                client_id: Some("catalog-client".to_string()),
            },
        );
        auth.save().expect("save expired OAuth fixture");

        let error = runtime
            .block_on(resolve_provider_api_key_with_auth_path_and_env(
                "custom-openai",
                None,
                auth_path,
                |_| None,
            ))
            .expect_err("the requested provider refresh failure must be surfaced");

        let message = error.to_string();
        assert!(message.contains("custom-openai"), "{message}");
        assert!(message.contains("token refresh failed"), "{message}");
    }

    #[test]
    fn fetch_models_sap_auth_uses_stored_bearer_or_exchanges_service_key() {
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        let directory = TempDir::new().expect("tempdir");
        let auth_path = directory.path().join("auth.json");
        let mut auth = AuthStorage::load(auth_path).expect("load auth");

        auth.set(
            "sap-ai-core",
            AuthCredential::BearerToken {
                token: "stored-sap-bearer".to_string(),
            },
        );
        let bearer = runtime
            .block_on(resolve_provider_api_key_from_auth("sap", &auth))
            .expect("resolve stored SAP bearer");
        assert_eq!(bearer, "stored-sap-bearer");

        let token_url =
            spawn_auth_response_server(200, r#"{"access_token":"exchanged-sap-token"}"#);
        auth.set(
            "sap-ai-core",
            AuthCredential::ServiceKey {
                client_id: Some("sap-client".to_string()),
                // ubs:ignore test fixture credential, not live secret.
                client_secret: Some("sap-secret".to_string()),
                token_url: Some(token_url),
                service_url: Some("https://api.ai.sap.example.com".to_string()),
            },
        );
        let exchanged = runtime
            .block_on(resolve_provider_api_key_from_auth("sap-ai-core", &auth))
            .expect("exchange SAP service credentials");
        assert_eq!(exchanged, "exchanged-sap-token");

        let explicit_token_url =
            spawn_auth_response_server(200, r#"{"access_token":"explicit-sap-token"}"#);
        let explicit_service_key = serde_json::json!({
            "clientid": "explicit-client",
            // ubs:ignore test fixture credential, not live secret.
            "clientsecret": "explicit-secret",
            "url": explicit_token_url,
            "serviceurls": {"AI_API_URL": "https://api.ai.sap.example.com"}
        })
        .to_string();
        let explicit = runtime
            .block_on(resolve_provider_api_key("sap", Some(&explicit_service_key)))
            .expect("exchange explicit SAP service key");
        assert_eq!(explicit, "explicit-sap-token");
    }

    #[test]
    fn fetch_models_option_scan_stops_at_positional_separator() {
        let raw_args = [
            "pi",
            "--fetch-models",
            "openai",
            "--",
            "--hide-cwd-in-prompt",
        ]
        .into_iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>();
        let (cli, extension_flags) = parse_cli_args(raw_args.clone())
            .expect("parse result")
            .expect("parsed CLI");
        assert_eq!(cli.args, vec!["--hide-cwd-in-prompt"]);

        let error = validate_fetch_models_is_standalone(&cli, &extension_flags, &raw_args)
            .expect_err("positional prompt remains incompatible with standalone fetch");
        let message = error.to_string();
        assert!(message.contains("prompt or file arguments"), "{message}");
        assert!(
            !message.contains("prompt or file arguments, --hide-cwd-in-prompt"),
            "the positional token must not be misclassified as an explicit flag: {message}"
        );
    }

    #[test]
    fn fetch_models_accepts_text_output_but_rejects_non_text_and_startup_resource_flags() {
        let text_args = [
            "pi",
            "--fetch-models",
            "openai",
            "--print",
            "--mode",
            "text",
        ]
        .into_iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>();
        let (cli, extension_flags) = parse_cli_args(text_args.clone())
            .expect("parse result")
            .expect("parsed CLI");
        validate_fetch_models_is_standalone(&cli, &extension_flags, &text_args)
            .expect("redundant text output flags remain valid for standalone fetch");

        let conflicting_args = [
            "pi",
            "--fetch-models",
            "openai",
            "--mode",
            "json",
            "--no-migrations",
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-themes",
        ]
        .into_iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>();
        let (cli, extension_flags) = parse_cli_args(conflicting_args.clone())
            .expect("parse result")
            .expect("parsed CLI");

        let error = validate_fetch_models_is_standalone(&cli, &extension_flags, &conflicting_args)
            .expect_err("standalone fetch must reject silently ignored flags");
        let message = error.to_string();
        for expected in [
            "output-mode arguments",
            "--no-migrations",
            "resource-discovery disable arguments",
        ] {
            assert!(
                message.contains(expected),
                "missing {expected:?}: {message}"
            );
        }
    }

    #[test]
    fn file_fingerprint_binds_content_even_when_size_and_mtime_match() {
        let directory = TempDir::new().expect("tempdir");
        let path = directory.path().join("models.fetched.json");
        fs::write(&path, b"first").expect("write first bytes");
        let original_mtime = fs::metadata(&path)
            .and_then(|metadata| metadata.modified())
            .expect("first mtime");
        let digest = |path: &Path| {
            let mut hasher = Sha256::new();
            assert!(append_file_fingerprint(&mut hasher, path));
            pi::package_manager::hex_encode(&hasher.finalize())
        };
        let first = digest(&path);

        fs::write(&path, b"other").expect("replace with same-length bytes");
        filetime::set_file_mtime(&path, filetime::FileTime::from_system_time(original_mtime))
            .expect("restore exact mtime");
        assert_eq!(fs::metadata(&path).expect("metadata").len(), 5);
        assert_ne!(
            first,
            digest(&path),
            "same-size, same-mtime replacements must invalidate the list-models cache"
        );
    }

    #[cfg(unix)]
    #[test]
    fn file_fingerprint_rejects_symlink_to_non_regular_input_without_opening_it() {
        use std::os::unix::fs::symlink;

        let directory = TempDir::new().expect("tempdir");
        let path = directory.path().join("models.fetched.json");
        symlink("/dev/zero", &path).expect("create device symlink");
        let mut hasher = Sha256::new();
        assert!(
            !append_file_fingerprint(&mut hasher, &path),
            "non-regular or symlinked cache inputs must disable the fast-path cache"
        );
    }

    #[test]
    fn print_terminal_response_errors_keep_their_exit_classification() {
        for reason in [StopReason::Error, StopReason::Aborted] {
            for message in [None, Some("terminal fixture error".to_string())] {
                let response = AssistantMessage {
                    stop_reason: reason,
                    error_message: message,
                    ..AssistantMessage::default()
                };
                let error = ensure_print_command_response(&response).unwrap_err();
                assert_eq!(exit_code_for_error(&error), EXIT_CODE_FAILURE);
                assert!(!error.to_string().is_empty());
                if reason == StopReason::Aborted {
                    assert_eq!(fatal_error_code(&error), "aborted");
                }
            }
        }
        assert_eq!(
            exit_code_for_error(&print_input_required()),
            EXIT_CODE_USAGE
        );
        assert_eq!(fatal_error_code(&print_input_required()), "usage");
    }

    #[test]
    fn cost_cap_exit_status_survives_error_context() {
        let error = anyhow::Error::new(pi::error::Error::CostCap {
            spent: 2.5,
            cap: 2.0,
        })
        .context("print request failed");
        assert_eq!(exit_code_for_error(&error), EXIT_CODE_COST_CAP);
        assert_eq!(EXIT_CODE_COST_CAP, 5);
        // Injective exit-code mapping: cost-cap must never collide with
        // ordinary failure (1), usage (2), approval-unavailable (3), or
        // configured resource load failure (4).
        let distinct_codes = [
            EXIT_CODE_STDOUT_CLOSED,
            EXIT_CODE_FAILURE,
            EXIT_CODE_USAGE,
            EXIT_CODE_APPROVAL_UNAVAILABLE,
            EXIT_CODE_RESOURCE_LOAD_FAILED,
            EXIT_CODE_COST_CAP,
        ];
        let unique: std::collections::HashSet<i32> = distinct_codes.into_iter().collect();
        assert_eq!(
            unique.len(),
            distinct_codes.len(),
            "all non-zero CLI exit code classes must be injective: {distinct_codes:?}"
        );
        assert_eq!(exit_code_for_error(&anyhow::anyhow!("ordinary failure")), 1);
    }

    #[test]
    fn parse_cli_args_extracts_extension_flags() {
        let parsed = parse_cli_args(vec![
            "pi".to_string(),
            "--model".to_string(),
            "gpt-4o".to_string(),
            "--extension-plan".to_string(),
            "ship-it".to_string(),
            "--dry-run".to_string(),
            "--print".to_string(),
            "hello".to_string(),
        ])
        .expect("parse args")
        .expect("parsed cli payload");

        assert_eq!(parsed.0.model.as_deref(), Some("gpt-4o"));
        assert!(parsed.0.print);
        assert!(parsed.0.plan.is_none());
        assert_eq!(parsed.1.len(), 2);
        assert_eq!(parsed.1[0].name, "extension-plan");
        assert_eq!(parsed.1[0].value.as_deref(), Some("ship-it"));
        assert_eq!(parsed.1[1].name, "dry-run");
        assert!(parsed.1[1].value.is_none());
    }

    /// bd-oqm4z: production `parse_cli_args` must keep formerly omitted
    /// built-in flags (including `--plan` as the plan-role model spec and
    /// `--plan-mode`) instead of diverting them to extension-flag extraction.
    #[test]
    fn parse_cli_args_binds_plan_mode_role_and_yolo_alias() {
        let parsed = parse_cli_args(vec![
            "pi".to_string(),
            "--plan".to_string(),
            "openai/plan".to_string(),
            "--plan-mode".to_string(),
            "--auto-approve".to_string(),
            "--mcp-config".to_string(),
            "project.mcp.json".to_string(),
            "--max-time".to_string(),
            "12".to_string(),
            "--ext-after".to_string(),
            "1".to_string(),
            "hello".to_string(),
            "--ext-before-end".to_string(),
        ])
        .expect("parse args")
        .expect("parsed cli payload");

        assert_eq!(parsed.0.plan.as_deref(), Some("openai/plan"));
        assert!(parsed.0.plan_mode);
        assert!(parsed.0.yolo);
        assert_eq!(
            parsed.0.mcp_config,
            vec![std::path::PathBuf::from("project.mcp.json")]
        );
        assert_eq!(parsed.0.max_time, Some(12));
        assert_eq!(parsed.0.message_args(), vec!["hello"]);
        assert_eq!(parsed.1.len(), 2);
        assert_eq!(parsed.1[0].name, "ext-after");
        assert_eq!(parsed.1[0].value.as_deref(), Some("1"));
        assert_eq!(parsed.1[1].name, "ext-before-end");
        assert!(parsed.1[1].value.is_none());
    }

    /// bd-cv653.3.12 / bd-cv653.7.12 / bd-cv653.7.12.1 regression: the
    /// pre-parser's `known_long_option` allowlist must include every
    /// top-level flag, or clap never sees it (silently diverted to
    /// extension-flag extraction). These flags shipped missing and parsed
    /// as false at runtime despite green unit tests that bypassed the
    /// pre-parser.
    #[test]
    fn parse_cli_args_binds_workspace_crash_and_profile_flags() {
        let parsed = parse_cli_args(vec![
            "pi".to_string(),
            "--add-dir".to_string(),
            "/tmp/extra-root".to_string(),
            "--crash-test".to_string(),
            "--profile".to_string(),
            "-p".to_string(),
            "hello".to_string(),
        ])
        .expect("parse args")
        .expect("parsed cli payload");

        assert_eq!(
            parsed.0.add_dir,
            vec![std::path::PathBuf::from("/tmp/extra-root")]
        );
        assert!(parsed.0.crash_test, "--crash-test must bind");
        assert!(parsed.0.profile, "--profile must bind");
        assert!(parsed.0.print);
    }

    #[test]
    fn parse_cli_args_keeps_native_child_workspace_manifest() {
        let parsed = parse_cli_args(vec![
            "pi".to_string(),
            "--workspace-roots-file".to_string(),
            "native roots.json".to_string(),
            "--add-dir".to_string(),
            "explicit-root".to_string(),
            "--mode".to_string(),
            "rpc".to_string(),
        ])
        .expect("parse native workspace input")
        .expect("parsed CLI payload");
        assert_eq!(
            parsed.0.workspace_roots_file,
            Some(PathBuf::from("native roots.json"))
        );
        assert_eq!(parsed.0.add_dir, vec![PathBuf::from("explicit-root")]);
        assert!(!parsed.0.trust);
        assert!(parsed.1.is_empty());
    }

    #[test]
    fn native_child_manifest_reaches_tool_confinement_without_loading_root_configuration() {
        use pi::tools::Tool as _;

        run_cli_workdir_test(async {
            let temporary = TempDir::new().expect("workspace fixture");
            let primary = temporary.path().join("primary");
            let sibling = temporary.path().join("sibling");
            let outside = temporary.path().join("outside");
            fs::create_dir(&primary).expect("primary");
            fs::create_dir_all(sibling.join(".pi")).expect("additional root");
            fs::create_dir(&outside).expect("outside root");
            fs::write(sibling.join("data.txt"), "inherited workspace data")
                .expect("permitted file");
            fs::write(outside.join("data.txt"), "ungranted workspace data").expect("refused file");
            // Additional roots carry access only; malformed executable
            // configuration there is not a startup configuration source.
            fs::write(sibling.join(".pi/settings.json"), "invalid configuration")
                .expect("unused additional configuration");
            let sibling = pi::extensions::safe_canonicalize(&sibling);
            fs::write(
                primary.join("roots.json"),
                pi::workspace::encode_child_workspace_roots(std::slice::from_ref(&sibling))
                    .expect("canonical parent manifest"),
            )
            .expect("manifest");
            let cli = cli::Cli::parse_from([
                "pi",
                "--workspace-roots-file",
                "roots.json",
                "--mode",
                "rpc",
            ]);
            let mut workspace = initial_workspace(&cli, &primary).expect("native startup roots");
            assert!(!cli.trust);
            let read = pi::tools::ReadTool::new(&primary).with_workspace(workspace.clone());
            let result = read
                .execute(
                    "inherited-read",
                    json!({"path":sibling.join("data.txt")}),
                    None,
                )
                .await
                .expect("read inherited root");
            assert!(!result.is_error);
            assert!(result.content.iter().any(|block| matches!(
                block,
                pi::model::ContentBlock::Text(text) if text.text.contains("inherited workspace data")
            )));
            assert!(
                read.execute(
                    "outside-read",
                    json!({"path":outside.join("data.txt")}),
                    None
                )
                .await
                .is_err()
            );
            assert!(workspace.remove_root(&sibling));
            assert!(
                read.execute(
                    "revoked-read",
                    json!({"path":sibling.join("data.txt")}),
                    None
                )
                .await
                .is_err()
            );
            fs::write(
                primary.join("roots.json"),
                r#"{"schema":"unknown","roots":[]}"#,
            )
            .expect("malformed manifest");
            assert!(initial_workspace(&cli, &primary).is_err());
        });
    }
    #[test]
    fn apply_extension_cli_flags_ignores_unknown_flags() {
        let manager = pi::extensions::ExtensionManager::new();
        let flags = vec![cli::ExtensionCliFlag {
            name: "plan".to_string(),
            value: Some("ship-it".to_string()),
        }];

        futures::executor::block_on(async {
            pi::extensions::apply_cli_flags(&manager, &flags)
                .await
                .expect("unknown extension flag should be ignored");
        });
    }

    #[test]
    fn parse_cli_args_keeps_subcommand_validation() {
        let result = parse_cli_args(vec![
            "pi".to_string(),
            "install".to_string(),
            "--bogus".to_string(),
            "pkg".to_string(),
        ]);
        assert!(result.is_err());
    }

    #[test]
    fn fuzzy_match_model_id_matches_combined_haystack_behavior() {
        let cases = [
            ("g55", "openai-codex", "gpt-5.5"),
            ("oc55", "openai-codex", "gpt-5.5"),
            ("g54", "openai-codex", "gpt-5.4"),
            ("oc54", "openai-codex", "gpt-5.4"),
            ("g53", "openai-codex", "gpt-5.3-codex"),
            ("son46", "anthropic", "claude-sonnet-4-6"),
            ("opn router", "openrouter", "anthropic/claude-3.7-sonnet"),
            ("zzzz", "openai", "gpt-4o"),
            ("a4z", "anthropic", "claude-4"),
        ];

        for (pattern, provider, model_id) in cases {
            let combined = format!("{provider} {model_id}");
            assert_eq!(
                fuzzy_match_model_id(pattern, provider, model_id),
                fuzzy_match(pattern, &combined),
                "pattern={pattern} provider={provider} model_id={model_id}"
            );
        }
    }

    #[test]
    fn coerce_extension_flag_bool_defaults_to_true_without_value() {
        let flag = cli::ExtensionCliFlag {
            name: "dry-run".to_string(),
            value: None,
        };
        let value = pi::extensions::coerce_cli_flag_value(&flag, "bool").expect("coerce bool");
        assert_eq!(value, Value::Bool(true));
    }

    #[test]
    fn coerce_extension_flag_rejects_invalid_bool_text() {
        let flag = cli::ExtensionCliFlag {
            name: "dry-run".to_string(),
            value: Some("maybe".to_string()),
        };
        let err = pi::extensions::coerce_cli_flag_value(&flag, "bool")
            .expect_err("invalid bool should fail");
        assert!(err.to_string().contains("Invalid boolean value"));
    }

    #[test]
    fn handle_package_update_rejects_blank_explicit_source() {
        let temp = TempDir::new().expect("tempdir");
        let manager = PackageManager::new(temp.path().to_path_buf());
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("build runtime");

        let err = runtime
            .block_on(handle_package_update(&manager, Some("   ".to_string())))
            .expect_err("blank package update source should fail");

        assert!(err.to_string().contains("Package source must be non-empty"));
    }

    #[test]
    fn handle_package_update_errors_when_source_is_not_installed() {
        let temp = TempDir::new().expect("tempdir");
        let manager = PackageManager::new(temp.path().to_path_buf());
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("build runtime");

        let err = runtime
            .block_on(handle_package_update(
                &manager,
                Some("npm:missing".to_string()),
            ))
            .expect_err("unknown explicit package source should fail");

        assert!(
            err.to_string()
                .contains("Package source not found: npm:missing")
        );
    }

    #[test]
    fn rpc_available_models_includes_remote_models_when_cli_api_key_is_present() {
        let temp = TempDir::new().expect("tempdir");
        let auth_path = temp.path().join("auth.json");
        let auth = AuthStorage::load(auth_path).expect("auth load");
        let registry = ModelRegistry::load(&auth, None);

        let without_cli_key = rpc_available_models(&registry, None);
        assert!(
            without_cli_key.iter().all(|entry| {
                !(entry.model.provider.eq("openai") && entry.model.id.eq("gpt-4o"))
            }),
            "OpenAI models should remain hidden without configured credentials"
        );

        let with_cli_key = rpc_available_models(&registry, Some("cli-override-key"));
        assert!(
            with_cli_key
                .iter()
                .any(|entry| entry.model.provider.eq("openai") && entry.model.id.eq("gpt-4o")),
            "CLI API-key override should expose remote models to RPC model switching"
        );
    }

    #[test]
    fn startup_api_key_scope_requires_a_destination_before_automatic_selection() {
        use clap::Parser as _;

        let mut cli = cli::Cli::parse_from(["pi", "--api-key", "scope-fixture-key"]);
        cli.provider = None;
        cli.model = None;
        for raw_scope in ["", " , \t , "] {
            let patterns = pi::app::parse_models_arg(raw_scope);
            let error = validate_startup_api_key_scope(&cli, &patterns)
                .expect_err("a key without a destination must not select an arbitrary provider");
            assert!(error.to_string().contains("--provider/--model or --models"));
        }

        // A nonempty inherited or CLI scope reaches final registry validation,
        // including when an extension has not registered its models yet.
        let patterns = vec!["pending-extension/*".to_string()];
        validate_startup_api_key_scope(&cli, &patterns)
            .expect("scope availability is checked by the final model resolver");

        cli.provider = Some("openai".to_string());
        validate_startup_api_key_scope(&cli, &[])
            .expect("an explicit provider supplies the key destination");
        cli.provider = None;
        cli.model = Some("openai/gpt-4o".to_string());
        validate_startup_api_key_scope(&cli, &[])
            .expect("an explicit model supplies the key destination");
        cli.model = None;
        cli.api_key = Some(" \t ".to_string());
        validate_startup_api_key_scope(&cli, &[])
            .expect("a blank key retains ordinary automatic selection");
    }

    #[test]
    fn startup_scope_errors_defer_only_for_pending_extension_registration() {
        use clap::Parser as _;

        let temp = TempDir::new().expect("tempdir");
        let auth = AuthStorage::empty_at(temp.path().join("auth.json"));
        let mut registry = ModelRegistry::load(&auth, None);
        let config = Config::default();
        let bootstrap = build_extension_bootstrap_selection(
            &config,
            &registry,
            &temp.path().join("models.json"),
        )
        .expect("native bootstrap model");
        let mut cli = cli::Cli::parse_from(["pi", "--api-key", "scope-fixture-key"]);
        cli.provider = None;
        cli.model = None;
        let session = pi::session::Session::in_memory();
        let patterns = vec!["pending-scope-extension/*".to_string()];
        validate_startup_api_key_scope(&cli, &patterns)
            .expect("the requested extension scope passes the early key guard");
        let empty_error = pi::app::resolve_startup_model_scope(
            &cli,
            &session,
            &patterns,
            &registry,
            &config,
            temp.path(),
        )
        .expect_err("the extension scope is not registered yet");
        assert!(empty_error.to_string().contains("[MODEL_SCOPE_EMPTY]"));

        let disabled_config = Config {
            disabled_providers: Some(vec![bootstrap.model_entry.model.provider.clone()]),
            ..Config::default()
        };
        let disabled_patterns = vec![format!(
            "{}/{}",
            bootstrap.model_entry.model.provider, bootstrap.model_entry.model.id,
        )];
        let disabled_error = pi::app::resolve_startup_model_scope(
            &cli,
            &session,
            &disabled_patterns,
            &registry,
            &disabled_config,
            temp.path(),
        )
        .expect_err("the current native scope is disabled");
        assert!(
            disabled_error
                .to_string()
                .contains("[MODEL_SCOPE_DISABLED]")
        );
        for error in [&empty_error, &disabled_error] {
            assert!(should_retry_selection_after_extensions(&cli, error, true));
            assert!(!should_retry_selection_after_extensions(&cli, error, false));
        }

        let mut registered = bootstrap.model_entry;
        registered.model.provider = "pending-scope-extension".to_string();
        registered.model.id = "scoped".to_string();
        registered.api_key = Some("scope-fixture-key".to_string());
        registry.merge_entries(vec![registered]);
        let scoped = pi::app::resolve_startup_model_scope(
            &cli,
            &session,
            &patterns,
            &registry,
            &config,
            temp.path(),
        )
        .expect("registration resolves the requested scope");
        let selected = pi::app::select_model_and_thinking(
            &cli,
            &config,
            &session,
            &registry,
            &scoped,
            temp.path(),
        )
        .expect("the registered extension remains the final destination");
        assert_eq!(
            selected.model_entry.model.provider,
            "pending-scope-extension"
        );
        assert_eq!(selected.model_entry.model.id, "scoped");
    }

    /// gh #218: an explicit key for an explicit model must not reach for the
    /// stored credentials; everything else still refreshes up front.
    #[test]
    fn startup_oauth_refresh_skipped_only_for_explicit_key_and_model() {
        use clap::Parser as _;
        let parse =
            |args: &[&str]| cli::Cli::parse_from(std::iter::once("pi").chain(args.iter().copied()));
        assert!(!startup_oauth_refresh_required(&parse(&[
            "--api-key",
            "sk-run",
            "--model",
            "openrouter/deepseek/deepseek-v4-pro"
        ])));
        assert!(!startup_oauth_refresh_required(&parse(&[
            "--api-key",
            "sk-run",
            "--provider",
            "openrouter",
            "--model",
            "deepseek/deepseek-v4-pro"
        ])));
        assert!(!startup_oauth_refresh_required(&parse(&[
            "--api-key",
            "sk-run",
            "--provider",
            "openrouter"
        ])));
        // A key without a selected provider/model may still fall back to the
        // store (scoped models, extension providers): refresh.
        assert!(startup_oauth_refresh_required(&parse(&[
            "--api-key",
            "sk-run"
        ])));
        assert!(startup_oauth_refresh_required(&parse(&[
            "--api-key",
            "   ",
            "--model",
            "openrouter/deepseek/deepseek-v4-pro"
        ])));
        assert!(startup_oauth_refresh_required(&parse(&[
            "--model",
            "anthropic/claude-sonnet-4-6"
        ])));
        assert!(startup_oauth_refresh_required(&parse(&[])));
    }

    #[test]
    fn startup_oauth_failure_waits_for_the_final_scoped_extension_destination() {
        use clap::Parser as _;

        let temp = TempDir::new().expect("tempdir"); // ubs:ignore[rust.ownership.unwrap-expect] -- Fixture setup must succeed.
        let auth = AuthStorage::empty_at(temp.path().join("auth.json"));
        let mut registry = ModelRegistry::load(&auth, None);
        let mut cli = cli::Cli::parse_from(["pi"]);
        cli.provider = None;
        cli.model = None;
        cli.api_key = None;
        let mut config = Config::default();
        let bootstrap = build_extension_bootstrap_selection(
            // ubs:ignore[rust.ownership.unwrap-expect] -- Fixture bootstrap must resolve.
            &config,
            &registry,
            &temp.path().join("models.json"),
        )
        .expect("native construction model");
        let refresh = pi::auth::OAuthRefreshReport {
            failed: vec![pi::auth::OAuthRefreshFailure {
                provider: bootstrap.model_entry.model.provider.clone(),
                error: "expired native login".to_string(),
            }],
            ..Default::default()
        };
        assert!(
            // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.
            validate_startup_oauth_refresh(
                &cli,
                &refresh,
                &bootstrap.model_entry.model.provider,
                &[],
                true,
            )
            .is_ok(),
            "a preliminary native identity must not block extension registration"
        );
        assert!(
            // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.
            validate_startup_oauth_refresh(
                &cli,
                &refresh,
                &bootstrap.model_entry.model.provider,
                &[],
                false,
            )
            .is_err(),
            "the same failed identity must still be rejected when final"
        );

        // Model registration adds an allowed, credentialed extension row.
        // Resolve its actual scope/selection before validating the destination.
        config.disabled_providers = Some(vec![bootstrap.model_entry.model.provider.clone()]);
        let mut registered = bootstrap.model_entry;
        registered.model.provider = "startup-oauth-extension".to_string();
        registered.model.id = "scoped".to_string();
        registered.model.name = "Scoped extension".to_string();
        registered.api_key = Some("configured-extension-key".to_string());
        registry.merge_entries(vec![registered]);
        let session = pi::session::Session::in_memory();
        let patterns = vec!["startup-oauth-extension/scoped".to_string()];
        let scoped = pi::app::resolve_startup_model_scope(
            // ubs:ignore[rust.ownership.unwrap-expect] -- Fixture scope must resolve.
            &cli,
            &session,
            &patterns,
            &registry,
            &config,
            temp.path(),
        )
        .expect("allowed registered scope");
        let selection = pi::app::select_model_and_thinking(
            // ubs:ignore[rust.ownership.unwrap-expect] -- Fixture selection must resolve.
            &cli,
            &config,
            &session,
            &registry,
            &scoped,
            temp.path(),
        )
        .expect("registered extension destination");
        assert_eq!(
            // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.
            selection.model_entry.model.provider,
            "startup-oauth-extension"
        );
        assert!(
            // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.
            validate_startup_oauth_refresh(
                &cli,
                &refresh,
                &selection.model_entry.model.provider,
                &[],
                false,
            )
            .is_ok(),
            "an unrelated stale native login must not block the final scoped provider"
        );
    }

    #[test]
    fn final_oauth_validation_requires_a_key_or_matching_extension_auth_override() {
        use clap::Parser as _;

        let mut cli = cli::Cli::parse_from(["pi"]);
        let refresh = pi::auth::OAuthRefreshReport {
            failed: vec![pi::auth::OAuthRefreshFailure {
                provider: "OPEN-ROUTER".to_string(),
                error: "expired native login".to_string(),
            }],
            ..Default::default()
        };
        for key in [None, Some(" \t ")] {
            cli.api_key = key.map(str::to_string);
            let error = validate_startup_oauth_refresh(
                // ubs:ignore[rust.ownership.unwrap-expect] -- Rejection is the regression oracle.
                &cli,
                &refresh,
                "openrouter",
                &[],
                false,
            )
            .expect_err("provider aliases and blank keys cannot evade the final OAuth failure");
            assert!(
                // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.
                error
                    .to_string()
                    .contains("OAuth token refresh failed for: OPEN-ROUTER")
            );
        }
        cli.api_key = Some(" explicit-run-key ".to_string());
        assert!(
            // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.
            validate_startup_oauth_refresh(&cli, &refresh, "openrouter", &[], false).is_ok()
        );
        cli.api_key = None;

        let mut binding = ExtensionProviderBinding {
            provider: "Open-Router".to_string(),
            oauth_config: None,
        };
        assert!(
            // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.
            validate_startup_oauth_refresh(
                &cli,
                &refresh,
                "openrouter",
                std::slice::from_ref(&binding),
                false,
            )
            .is_err(),
            "registering a provider without replacement OAuth leaves its native failure relevant"
        );
        binding.oauth_config = Some(pi::models::OAuthConfig {
            auth_url: "https://extension.invalid/authorize".to_string(),
            token_url: "https://extension.invalid/token".to_string(),
            client_id: "extension-oauth-fixture".to_string(),
            scopes: vec!["models:use".to_string()],
            redirect_uri: None,
        });
        assert!(
            // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.
            validate_startup_oauth_refresh(
                &cli,
                &refresh,
                "openrouter",
                std::slice::from_ref(&binding),
                false,
            )
            .is_ok(),
            "the selected provider's extension OAuth supersedes its native refresh result"
        );
        binding.provider = "unrelated-extension".to_string();
        for oauth in [binding.oauth_config.clone(), None] {
            binding.oauth_config = oauth;
            assert!(
                // ubs:ignore[rust.panic.assert-macros] -- Regression oracle.
                validate_startup_oauth_refresh(
                    &cli,
                    &refresh,
                    "openrouter",
                    std::slice::from_ref(&binding),
                    false,
                )
                .is_err(),
                "an unrelated extension cannot suppress the selected provider's native failure"
            );
        }
    }

    #[test]
    fn rpc_available_models_ignores_blank_cli_api_key_override() {
        let temp = TempDir::new().expect("tempdir");
        let auth_path = temp.path().join("auth.json");
        let auth = AuthStorage::load(auth_path).expect("auth load");
        let registry = ModelRegistry::load(&auth, None);

        let available_models = rpc_available_models(&registry, Some("   "));
        assert!(
            available_models.iter().all(|entry| {
                !(entry.model.provider.eq("openai") && entry.model.id.eq("gpt-4o"))
            }),
            "Blank CLI API-key values should not expose remote models"
        );
    }

    #[test]
    fn registry_reload_grafts_zero_model_extension_binding_without_inserting_rows() {
        let temp = TempDir::new().expect("tempdir");
        let auth = AuthStorage::load(temp.path().join("auth.json")).expect("auth load");
        let models_path = temp.path().join("models.json");
        std::fs::write(
            &models_path,
            r#"{
                "providers": {
                    "acme": {
                        "api": "openai-completions",
                        "baseUrl": "https://manual.example.test/v1",
                        "models": [{"id": "manual-only", "name": "Manual Only"}]
                    }
                }
            }"#,
        )
        .expect("write models.json");
        let binding = ExtensionProviderBinding {
            provider: "Acme".to_string(),
            oauth_config: Some(pi::models::OAuthConfig {
                auth_url: "https://auth.example.test/authorize".to_string(),
                token_url: "https://auth.example.test/token".to_string(),
                client_id: "acme-client".to_string(),
                scopes: vec!["models:use".to_string()],
                redirect_uri: Some("http://127.0.0.1/callback".to_string()),
            }),
        };

        let registry =
            reload_model_registry_with_extra_entries(&auth, &models_path, &[binding], &[])
                .expect("reload with zero-model extension binding");
        let acme_rows = registry
            .models()
            .iter()
            .filter(|entry| entry.model.provider.eq_ignore_ascii_case("acme"))
            .collect::<Vec<_>>();
        assert_eq!(acme_rows.len(), 1, "zero-model binding must not add rows");
        let entry = acme_rows.first().expect("single manual Acme row");
        assert_eq!(entry.model.provider, "Acme");
        assert_eq!(entry.model.id, "manual-only");
        assert_eq!(entry.model.name, "Manual Only");
        assert_eq!(entry.model.base_url, "https://manual.example.test/v1");
        assert_eq!(
            entry
                .oauth_config
                .as_ref()
                .map(|oauth| oauth.client_id.as_str()),
            Some("acme-client")
        );
    }

    #[test]
    fn provider_choice_from_token_numbered_choices() {
        let choice = provider_choice_from_token("1").expect("provider 1");
        assert_eq!(choice.provider, "openai-codex");
        assert_eq!(choice.kind, SetupCredentialKind::OAuthPkce);

        let choice = provider_choice_from_token("2").expect("provider 2");
        assert_eq!(choice.provider, "openai");
        assert_eq!(choice.kind, SetupCredentialKind::ApiKey);

        let choice = provider_choice_from_token("3").expect("provider 3");
        assert_eq!(choice.provider, "anthropic");
        assert_eq!(choice.kind, SetupCredentialKind::OAuthPkce);

        let choice = provider_choice_from_token("4").expect("provider 4");
        assert_eq!(choice.provider, "anthropic");
        assert_eq!(choice.kind, SetupCredentialKind::ApiKey);

        let choice = provider_choice_from_token("5").expect("provider 5");
        assert_eq!(choice.provider, "kimi-for-coding");
        assert_eq!(choice.kind, SetupCredentialKind::OAuthDeviceFlow);

        let choice = provider_choice_from_token("6").expect("provider 6");
        assert_eq!(choice.provider, "google-gemini-cli");
        assert_eq!(choice.kind, SetupCredentialKind::OAuthPkce);

        let choice = provider_choice_from_token("7").expect("provider 7");
        assert_eq!(choice.provider, "google");
        assert_eq!(choice.kind, SetupCredentialKind::ApiKey);

        let choice = provider_choice_from_token("8").expect("provider 8");
        assert_eq!(choice.provider, "google-antigravity");
        assert_eq!(choice.kind, SetupCredentialKind::OAuthPkce);

        let choice = provider_choice_from_token("9").expect("provider 9");
        assert_eq!(choice.provider, "azure-openai");
        assert_eq!(choice.kind, SetupCredentialKind::ApiKey);

        let choice = provider_choice_from_token("10").expect("provider 10");
        assert_eq!(choice.provider, "openrouter");
        assert_eq!(choice.kind, SetupCredentialKind::ApiKey);
        let choice = provider_choice_from_token("11").expect("provider 11");
        assert_eq!(choice.provider, "cohere");
        assert_eq!(choice.kind, SetupCredentialKind::ApiKey);

        let choice = provider_choice_from_token("12").expect("provider 12");
        assert_eq!(choice.provider, "groq");
        assert_eq!(choice.kind, SetupCredentialKind::ApiKey);

        let choice = provider_choice_from_token("13").expect("provider 13");
        assert_eq!(choice.provider, "deepseek");
        assert_eq!(choice.kind, SetupCredentialKind::ApiKey);

        let choice = provider_choice_from_token("14").expect("provider 14");
        assert_eq!(choice.provider, "mistral");
        assert_eq!(choice.kind, SetupCredentialKind::ApiKey);

        // Out of range
        assert!(provider_choice_from_token("0").is_none());
        assert!(provider_choice_from_token("15").is_none());
    }

    #[test]
    fn first_time_setup_resolves_defaults_and_explicit_models_after_saving_credentials() {
        run_cli_workdir_test(async {
            for (initial_provider, initial_model, destination, explicit_model) in [
                (None, None, "openai-codex", None),
                (Some("openai-codex"), None, "openai-codex", None),
                (
                    Some("codex"),
                    Some("gpt-5.6-terra"),
                    "openai-codex",
                    Some("gpt-5.6-terra"),
                ),
                (
                    None,
                    Some("openai-codex/gpt-5.6-luna"),
                    "openai-codex",
                    Some("gpt-5.6-luna"),
                ),
                (
                    Some("openai-codex"),
                    Some("gpt-5.5"),
                    "openai-codex",
                    Some("gpt-5.5"),
                ),
                (
                    Some("openai-codex"),
                    Some("gpt-5.6-terra"),
                    "anthropic",
                    None,
                ),
                (
                    None,
                    Some("anthropic/claude-sonnet-4-6"),
                    "openai-codex",
                    None,
                ),
            ] {
                let root = TempDir::new().expect("setup fixture");
                let auth_path = root.path().join("auth.json");
                let models_path = root.path().join("models.json");
                let mut auth = AuthStorage::empty_at(auth_path.clone());
                let mut registry =
                    ModelRegistry::load_with_credential_resolver(Some(models_path.clone()), |_| {
                        None
                    });
                let mut cli = cli::Cli::parse_from(["pi"]);
                // Ignore ambient PI_PROVIDER/PI_MODEL in this startup fixture.
                cli.provider = initial_provider.map(str::to_string);
                cli.model = initial_model.map(str::to_string);
                let config = Config::default();
                let session = Session::in_memory();
                let previous = pi::app::select_model_and_thinking(
                    &cli,
                    &config,
                    &session,
                    &registry,
                    &[],
                    root.path(),
                )
                .expect("resolve startup destination before authentication");

                finish_first_time_setup(
                    &mut auth,
                    &mut cli,
                    provider_choice_default_for_provider(destination).expect("setup provider"),
                    AuthCredential::OAuth {
                        access_token: "setup-fixture-token".to_string(),
                        refresh_token: "setup-fixture-refresh".to_string(),
                        expires: i64::MAX,
                        token_url: None,
                        client_id: None,
                        extra: std::collections::HashMap::new(),
                    },
                    Some(&previous.model_entry),
                )
                .await
                .expect("complete authentication setup");
                assert_eq!(cli.provider.as_deref(), Some(destination));
                assert_eq!(cli.model.as_deref(), explicit_model);
                let saved = AuthStorage::load(auth_path).expect("read saved setup credentials");
                assert_eq!(
                    saved.api_key(destination).as_deref(),
                    Some("setup-fixture-token")
                );

                // Exercise the same catalog reload and startup-selection loop
                // that resumes after the interactive setup step succeeds.
                registry = reload_model_registry_with_extra_entries(&auth, &models_path, &[], &[])
                    .expect("reload authenticated catalog");
                let (selection, key) = resolve_selection_with_auth(
                    &mut cli,
                    &config,
                    &session,
                    root.path(),
                    &mut registry,
                    &[],
                    &mut auth,
                    &models_path,
                    false,
                    &[],
                    &[],
                )
                .await
                .expect("continue startup with the new credential")
                .expect("setup must not be required again");
                let expected = explicit_model.unwrap_or_else(|| {
                    pi::app::PROVIDER_DEFAULT_MODELS
                        .iter()
                        .find(|(provider, _)| *provider == destination)
                        .map(|(_, model)| *model)
                        .expect("canonical provider default")
                });
                assert_eq!(selection.model_entry.model.provider, destination);
                assert_eq!(selection.model_entry.model.id, expected);
                assert!(key.is_some(), "saved credentials must reach startup");
            }
        });
    }

    #[test]
    fn first_time_setup_does_not_change_selection_when_credentials_cannot_be_saved() {
        run_cli_workdir_test(async {
            let root = TempDir::new().expect("setup fixture");
            let blocked_path = root.path().join("auth.json");
            fs::create_dir(&blocked_path).expect("directory blocks credential replacement");
            let mut auth = AuthStorage::empty_at(blocked_path.clone());
            let mut cli = cli::Cli::parse_from([
                "pi",
                "--provider",
                "anthropic",
                "--model",
                "claude-sonnet-4-6",
            ]);
            let error = finish_first_time_setup(
                &mut auth,
                &mut cli,
                provider_choice_default_for_provider("openai-codex").expect("setup provider"),
                AuthCredential::ApiKey {
                    key: "setup-fixture-key".to_string(),
                },
                None,
            )
            .await
            .expect_err("failed credential persistence must stop setup");
            assert!(!error.to_string().is_empty());
            assert_eq!(cli.provider.as_deref(), Some("anthropic"));
            assert_eq!(cli.model.as_deref(), Some("claude-sonnet-4-6"));
            assert!(blocked_path.is_dir());
        });
    }

    #[test]
    fn provider_choice_from_token_common_nicknames() {
        assert_eq!(
            provider_choice_from_token("claude").unwrap().provider,
            "anthropic"
        );
        assert_eq!(
            provider_choice_from_token("gpt").unwrap().provider,
            "openai-codex"
        );
        assert_eq!(
            provider_choice_from_token("chatgpt").unwrap().provider,
            "openai-codex"
        );
        assert_eq!(
            provider_choice_from_token("gemini").unwrap().provider,
            "google"
        );
        assert_eq!(
            provider_choice_from_token("kimi").unwrap().provider,
            "kimi-for-coding"
        );
    }

    #[test]
    fn provider_choice_from_token_canonical_ids() {
        assert_eq!(
            provider_choice_from_token("anthropic").unwrap().provider,
            "anthropic"
        );
        assert_eq!(
            provider_choice_from_token("openai").unwrap().provider,
            "openai"
        );
        assert_eq!(
            provider_choice_from_token("openai-codex").unwrap().provider,
            "openai-codex"
        );
        assert_eq!(provider_choice_from_token("groq").unwrap().provider, "groq");
        assert_eq!(
            provider_choice_from_token("openrouter").unwrap().provider,
            "openrouter"
        );
        assert_eq!(
            provider_choice_from_token("mistral").unwrap().provider,
            "mistral"
        );
    }

    #[test]
    fn provider_choice_from_token_case_insensitive() {
        assert_eq!(
            provider_choice_from_token("ANTHROPIC").unwrap().provider,
            "anthropic"
        );
        assert_eq!(provider_choice_from_token("Groq").unwrap().provider, "groq");
        assert_eq!(
            provider_choice_from_token("OpenRouter").unwrap().provider,
            "openrouter"
        );
    }

    #[test]
    fn provider_choice_from_token_metadata_fallback() {
        // Providers not in the top-10 list but in provider_metadata registry
        assert_eq!(
            provider_choice_from_token("deepseek").unwrap().provider,
            "deepseek"
        );
        assert_eq!(
            provider_choice_from_token("cerebras").unwrap().provider,
            "cerebras"
        );
        assert_eq!(
            provider_choice_from_token("cohere").unwrap().provider,
            "cohere"
        );
        assert_eq!(
            provider_choice_from_token("perplexity").unwrap().provider,
            "perplexity"
        );
        // Aliases resolve through metadata
        assert_eq!(
            provider_choice_from_token("open-router").unwrap().provider,
            "openrouter"
        );
        assert_eq!(
            provider_choice_from_token("dashscope").unwrap().provider,
            "alibaba"
        );
    }

    #[test]
    fn collect_search_hits_filters_by_tag_before_limit() {
        let index = pi::extension_index::ExtensionIndex {
            schema: pi::extension_index::EXTENSION_INDEX_SCHEMA.to_string(),
            version: pi::extension_index::EXTENSION_INDEX_VERSION,
            generated_at: None,
            last_refreshed_at: None,
            entries: vec![
                pi::extension_index::ExtensionIndexEntry {
                    id: "npm/aaa-foo".to_string(),
                    name: "aaa-foo".to_string(),
                    description: Some("general extension".to_string()),
                    tags: vec!["general".to_string()],
                    license: None,
                    source: None,
                    install_source: Some("npm:aaa-foo".to_string()),
                },
                pi::extension_index::ExtensionIndexEntry {
                    id: "npm/zzz-foo".to_string(),
                    name: "zzz-foo".to_string(),
                    description: Some("automation extension".to_string()),
                    tags: vec!["automation".to_string()],
                    license: None,
                    source: None,
                    install_source: Some("npm:zzz-foo".to_string()),
                },
            ],
        };

        let hits = collect_search_hits(&index, Some("automation"), "relevance", 1, "foo");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].entry.id, "npm/zzz-foo");
    }

    fn test_extension_index(
        entries: Vec<pi::extension_index::ExtensionIndexEntry>,
    ) -> pi::extension_index::ExtensionIndex {
        pi::extension_index::ExtensionIndex {
            schema: pi::extension_index::EXTENSION_INDEX_SCHEMA.to_string(),
            version: pi::extension_index::EXTENSION_INDEX_VERSION,
            generated_at: None,
            last_refreshed_at: None,
            entries,
        }
    }

    fn test_extension_entry(id: &str, name: &str) -> pi::extension_index::ExtensionIndexEntry {
        pi::extension_index::ExtensionIndexEntry {
            id: id.to_string(),
            name: name.to_string(),
            description: None,
            tags: Vec::new(),
            license: None,
            source: None,
            install_source: Some(format!("npm:{name}")),
        }
    }

    #[test]
    fn extension_safety_for_source_prefers_offline_index_metadata() {
        let mut index = test_extension_index(vec![pi::extension_index::ExtensionIndexEntry {
            id: "official/provider".to_string(),
            name: "provider".to_string(),
            description: None,
            tags: vec!["provider".to_string()],
            license: Some("MIT".to_string()),
            source: Some(pi::extension_index::ExtensionIndexSource::Git {
                repo: "https://github.com/badlogic/pi-mono".to_string(),
                path: Some("packages/coding-agent/examples/extensions/provider.ts".to_string()),
                r#ref: None,
            }),
            install_source: Some("npm:provider".to_string()),
        }]);
        index.generated_at = Some("2026-05-01T00:00:00Z".to_string());

        let safety = extension_safety_for_source("npm:provider", Some(&index));

        assert_eq!(safety.source_type, "official");
        assert_eq!(safety.license_status, "present");
        assert!(
            safety
                .registration_categories
                .contains(&"provider".to_string())
        );
        assert_eq!(safety.risk_profile, "elevated");
        assert_eq!(safety.source_confidence, "high");
    }

    #[test]
    fn extension_safety_lines_project_redacted_cli_provenance() {
        let safety = pi::extension_index::ExtensionSafetyProvenance {
            schema: pi::extension_index::EXTENSION_SAFETY_PROVENANCE_SCHEMA,
            source_type: "npm".to_string(),
            license_status: "present".to_string(),
            registration_categories: vec!["tool".to_string()],
            requested_capabilities: vec!["redacted-capability".to_string()],
            risk_profile: "unknown".to_string(),
            freshness: "offline".to_string(),
            source_confidence: "degraded".to_string(),
            degraded_reasons: vec!["redacted_capability_signal".to_string()],
        };

        let lines = extension_safety_lines(&safety);
        let rendered = lines.join("\n");

        assert!(rendered.contains("Safety: source=npm license=present"));
        assert!(rendered.contains("Signals: categories=tool capabilities=redacted-capability"));
        assert!(rendered.contains("Degraded: redacted_capability_signal"));
        assert!(!rendered.contains("OPENAI_API_KEY"));
        assert!(!rendered.contains("sk-should-not-appear"));
    }

    #[test]
    fn find_index_entry_by_name_or_id_returns_unique_fuzzy_hit() -> Result<(), String> {
        let index = test_extension_index(vec![
            test_extension_entry("npm/foo-helper", "foo-helper"),
            test_extension_entry("npm/bar-helper", "bar-helper"),
        ]);

        match find_index_entry_by_name_or_id(&index, "foo") {
            ExtensionInfoLookup::Found(entry) => assert_eq!(entry.id, "npm/foo-helper"),
            ExtensionInfoLookup::NotFound => {
                return Err("expected unique fuzzy match, got NotFound".to_string());
            }
            ExtensionInfoLookup::Ambiguous => {
                return Err("expected unique fuzzy match, got Ambiguous".to_string());
            }
        }
        Ok(())
    }

    #[test]
    fn find_index_entry_by_name_or_id_rejects_ambiguous_fuzzy_hit() {
        let index = test_extension_index(vec![
            test_extension_entry("npm/foo-alpha", "foo-alpha"),
            test_extension_entry("npm/foo-beta", "foo-beta"),
        ]);

        assert!(
            matches!(
                find_index_entry_by_name_or_id(&index, "foo"),
                ExtensionInfoLookup::Ambiguous
            ),
            "ambiguous fuzzy hits should fail safe instead of picking one arbitrarily"
        );
    }

    #[test]
    fn provider_choice_from_token_honors_method_preference() {
        let provider = provider_choice_from_token("anthropic oauth").expect("anthropic oauth");
        assert_eq!(provider.provider, "anthropic");
        assert_eq!(provider.kind, SetupCredentialKind::OAuthPkce);

        let provider = provider_choice_from_token("anthropic key").expect("anthropic key");
        assert_eq!(provider.provider, "anthropic");
        assert_eq!(provider.kind, SetupCredentialKind::ApiKey);
    }

    #[test]
    fn provider_choice_from_token_whitespace_handling() {
        assert_eq!(
            provider_choice_from_token("  groq  ").unwrap().provider,
            "groq"
        );
        assert_eq!(
            provider_choice_from_token(" 1 ").unwrap().provider,
            "openai-codex"
        );
    }

    #[test]
    fn provider_choice_from_token_unknown_returns_none() {
        assert!(provider_choice_from_token("nonexistent-provider-xyz").is_none());
        assert!(provider_choice_from_token("").is_none());
    }

    #[test]
    fn config_ui_app_empty_packages_shows_empty_message() {
        let result_slot = Arc::new(StdMutex::new(None));
        let app = ConfigUiApp::new(
            Vec::new(),
            "provider=(default)  model=(default)  thinking=(default)".to_string(),
            result_slot,
        );

        let view = app.view();
        assert!(
            view.contains("Pi Config UI"),
            "missing config ui header:\n{view}"
        );
        assert!(
            view.contains("No package resources discovered. Press Enter to exit."),
            "missing empty packages hint:\n{view}"
        );
    }

    #[test]
    fn config_ui_app_toggle_selected_updates_resource_state() {
        let result_slot = Arc::new(StdMutex::new(None));
        let mut app = ConfigUiApp::new(
            vec![ConfigPackageState {
                scope: SettingsScope::Project,
                source: "local:demo".to_string(),
                resources: vec![
                    ConfigResourceState {
                        kind: ConfigResourceKind::Extensions,
                        path: "extensions/a.js".to_string(),
                        enabled: true,
                    },
                    ConfigResourceState {
                        kind: ConfigResourceKind::Skills,
                        path: "skills/demo/SKILL.md".to_string(),
                        enabled: false,
                    },
                ],
            }],
            "provider=(default)  model=(default)  thinking=(default)".to_string(),
            result_slot,
        );

        assert!(
            app.packages[0].resources[0].enabled,
            "first resource should start enabled"
        );
        app.toggle_selected();
        assert!(
            !app.packages[0].resources[0].enabled,
            "toggling selected resource should flip enabled flag"
        );

        app.move_selection(1);
        app.toggle_selected();
        assert!(
            app.packages[0].resources[1].enabled,
            "second resource should toggle on after moving selection"
        );
    }

    #[test]
    fn format_settings_summary_uses_effective_config_values() {
        let config = Config {
            default_provider: Some("openai".to_string()),
            default_model: Some("gpt-4.1".to_string()),
            default_thinking_level: Some("high".to_string()),
            ..Config::default()
        };

        assert_eq!(
            format_settings_summary(&config),
            "provider=openai  model=gpt-4.1  thinking=high"
        );
    }

    #[test]
    fn interactive_config_settings_summary_with_roots_errors_on_invalid_settings() {
        let temp = TempDir::new().expect("tempdir");
        let cwd = temp.path().join("repo");
        let global_dir = temp.path().join("global");
        std::fs::create_dir_all(&cwd).expect("create cwd");
        std::fs::create_dir_all(&global_dir).expect("create global dir");
        std::fs::write(global_dir.join("settings.json"), "{not-json").expect("write settings");

        let err = interactive_config_settings_summary_with_roots(&cwd, &global_dir, None)
            .expect_err("invalid settings should be reported");

        assert!(
            err.to_string().contains("Failed to parse settings file"),
            "unexpected error: {err}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn persist_package_toggles_writes_filters_per_scope() {
        let temp = TempDir::new().expect("tempdir");
        let cwd = temp.path().join("repo");
        let global_dir = temp.path().join("global");
        std::fs::create_dir_all(&cwd).expect("create cwd");
        std::fs::create_dir_all(&global_dir).expect("create global dir");
        std::fs::create_dir_all(cwd.join(".pi")).expect("create project .pi");

        std::fs::write(
            global_dir.join("settings.json"),
            serde_json::to_string_pretty(&json!({
                "packages": ["npm:foo"]
            }))
            .expect("serialize global settings"),
        )
        .expect("write global settings");

        std::fs::write(
            cwd.join(".pi").join("settings.json"),
            serde_json::to_string_pretty(&json!({
                "packages": [
                    {
                        "source": "npm:bar",
                        "local": true,
                        "kind": "npm"
                    }
                ]
            }))
            .expect("serialize project settings"),
        )
        .expect("write project settings");

        let packages = vec![
            ConfigPackageState {
                scope: SettingsScope::Global,
                source: "npm:foo".to_string(),
                resources: vec![
                    ConfigResourceState {
                        kind: ConfigResourceKind::Extensions,
                        path: "extensions/a.js".to_string(),
                        enabled: true,
                    },
                    ConfigResourceState {
                        kind: ConfigResourceKind::Extensions,
                        path: "extensions/b.js".to_string(),
                        enabled: false,
                    },
                ],
            },
            ConfigPackageState {
                scope: SettingsScope::Project,
                source: "npm:bar".to_string(),
                resources: vec![ConfigResourceState {
                    kind: ConfigResourceKind::Skills,
                    path: "skills/demo/SKILL.md".to_string(),
                    enabled: true,
                }],
            },
        ];

        persist_package_toggles_with_roots(&cwd, &global_dir, None, &packages)
            .expect("persist package toggles");

        let global_value: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(global_dir.join("settings.json")).expect("read global"),
        )
        .expect("parse global json");
        let global_pkg = global_value["packages"]
            .as_array()
            .and_then(|items| items.first())
            .and_then(serde_json::Value::as_object)
            .expect("global package object");
        assert_eq!(
            global_pkg
                .get("source")
                .and_then(serde_json::Value::as_str)
                .expect("source"),
            "npm:foo"
        );
        assert_eq!(
            global_pkg
                .get("extensions")
                .and_then(serde_json::Value::as_array)
                .expect("extensions")
                .iter()
                .filter_map(serde_json::Value::as_str)
                .collect::<Vec<_>>(),
            vec!["extensions/a.js"]
        );

        let project_value: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(cwd.join(".pi").join("settings.json")).expect("read project"),
        )
        .expect("parse project json");
        let project_pkg = project_value["packages"]
            .as_array()
            .and_then(|items| items.first())
            .and_then(serde_json::Value::as_object)
            .expect("project package object");
        assert_eq!(
            project_pkg
                .get("source")
                .and_then(serde_json::Value::as_str)
                .expect("source"),
            "npm:bar"
        );
        assert_eq!(
            project_pkg
                .get("skills")
                .and_then(serde_json::Value::as_array)
                .expect("skills")
                .iter()
                .filter_map(serde_json::Value::as_str)
                .collect::<Vec<_>>(),
            vec!["skills/demo/SKILL.md"]
        );
        assert!(
            project_pkg
                .get("local")
                .and_then(serde_json::Value::as_bool)
                .expect("local")
        );
    }

    struct ConfigOverridePackageToggleFixture {
        _temp: TempDir,
        cwd: PathBuf,
        global_dir: PathBuf,
        override_path: PathBuf,
        global_original: String,
        project_original: String,
    }

    fn setup_config_override_package_toggle_fixture() -> ConfigOverridePackageToggleFixture {
        let temp = TempDir::new().expect("tempdir");
        let cwd = temp.path().join("repo");
        let global_dir = temp.path().join("global");
        let override_dir = temp.path().join("override");
        let override_path = override_dir.join("settings.json");
        std::fs::create_dir_all(&cwd).expect("create cwd");
        std::fs::create_dir_all(&global_dir).expect("create global dir");
        std::fs::create_dir_all(&override_dir).expect("create override dir");
        std::fs::create_dir_all(cwd.join(".pi")).expect("create project .pi");

        let global_original = serde_json::to_string_pretty(&json!({
            "packages": ["npm:global-default"]
        }))
        .expect("serialize global settings");
        std::fs::write(global_dir.join("settings.json"), &global_original)
            .expect("write global settings");

        let project_original = serde_json::to_string_pretty(&json!({
            "packages": ["npm:project-default"]
        }))
        .expect("serialize project settings");
        std::fs::write(cwd.join(".pi").join("settings.json"), &project_original)
            .expect("write project settings");

        std::fs::write(
            &override_path,
            serde_json::to_string_pretty(&json!({
                "packages": [
                    {
                        "source": "npm:override",
                        "kind": "npm",
                        "extensions": ["extensions/old.js"]
                    }
                ]
            }))
            .expect("serialize override settings"),
        )
        .expect("write override settings");

        ConfigOverridePackageToggleFixture {
            _temp: temp,
            cwd,
            global_dir,
            override_path,
            global_original,
            project_original,
        }
    }

    fn string_array_field<'a>(
        value: &'a serde_json::Value,
        field: &str,
        missing_message: &str,
    ) -> Vec<&'a str> {
        value
            .get(field)
            .and_then(serde_json::Value::as_array)
            .expect(missing_message)
            .iter()
            .filter_map(serde_json::Value::as_str)
            .collect()
    }

    fn assert_override_package(
        value: &serde_json::Value,
        expected_source: &str,
        field: &str,
        expected_paths: &[&str],
    ) {
        assert_eq!(
            value
                .get("source")
                .and_then(serde_json::Value::as_str)
                .expect("source"),
            expected_source
        );
        assert_eq!(
            string_array_field(value, field, field),
            expected_paths,
            "{field} mismatch for {expected_source}"
        );
    }

    #[test]
    fn persist_package_toggles_with_config_override_updates_override_only() {
        let fixture = setup_config_override_package_toggle_fixture();

        let packages = vec![
            ConfigPackageState {
                scope: SettingsScope::Global,
                source: "npm:override".to_string(),
                resources: vec![
                    ConfigResourceState {
                        kind: ConfigResourceKind::Extensions,
                        path: "extensions/new.js".to_string(),
                        enabled: true,
                    },
                    ConfigResourceState {
                        kind: ConfigResourceKind::Extensions,
                        path: "extensions/disabled.js".to_string(),
                        enabled: false,
                    },
                ],
            },
            // Defensive regression: a full config override uses one file, so mixed
            // scope package states must still be persisted together into that file.
            ConfigPackageState {
                scope: SettingsScope::Project,
                source: "npm:override-project".to_string(),
                resources: vec![ConfigResourceState {
                    kind: ConfigResourceKind::Skills,
                    path: "skills/demo/SKILL.md".to_string(),
                    enabled: true,
                }],
            },
        ];

        persist_package_toggles_with_roots(
            &fixture.cwd,
            &fixture.global_dir,
            Some(&fixture.override_path),
            &packages,
        )
        .expect("persist package toggles");

        let override_value: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&fixture.override_path).expect("read override"),
        )
        .expect("parse override json");
        let override_packages = override_value["packages"]
            .as_array()
            .expect("override packages array");
        assert_eq!(override_packages.len(), 2);

        assert_override_package(
            &override_packages[0],
            "npm:override",
            "extensions",
            &["extensions/new.js"],
        );
        assert_override_package(
            &override_packages[1],
            "npm:override-project",
            "skills",
            &["skills/demo/SKILL.md"],
        );

        assert_eq!(
            std::fs::read_to_string(fixture.global_dir.join("settings.json")).expect("read global"),
            fixture.global_original
        );
        assert_eq!(
            std::fs::read_to_string(fixture.cwd.join(".pi").join("settings.json"))
                .expect("read project"),
            fixture.project_original
        );
    }

    // ================================================================
    // Retry helper tests
    // ================================================================

    #[test]
    fn print_retry_sleep_cancels_before_and_during_the_backoff() {
        run_cli_workdir_test(async {
            let (abort, signal) = AbortHandle::new();
            let waiting = sleep_print_retry(Duration::from_secs(60), &signal);
            futures::pin_mut!(waiting);
            assert!(futures::poll!(&mut waiting).is_pending());
            abort.abort();
            assert!(!waiting.await, "abort must interrupt an armed retry timer");
            assert!(
                !sleep_print_retry(Duration::from_secs(60), &signal).await,
                "an already-aborted retry must not wait or re-enter the provider"
            );
        });
    }

    #[test]
    fn print_background_deadline_handles_expired_and_very_large_budgets() {
        run_cli_workdir_test(async {
            let started = std::time::Instant::now();
            let expired = wait_for_print_background_deadline(started, Some(Duration::ZERO));
            futures::pin_mut!(expired);
            assert!(futures::poll!(&mut expired).is_ready());
            let distant =
                wait_for_print_background_deadline(started, Some(Duration::from_secs(u64::MAX)));
            futures::pin_mut!(distant);
            assert!(
                futures::poll!(&mut distant).is_pending(),
                "oversized timer durations must not wrap into immediate expiry"
            );
            let unlimited = wait_for_print_background_deadline(started, None);
            futures::pin_mut!(unlimited);
            assert!(futures::poll!(&mut unlimited).is_pending());
        });
    }

    #[test]
    fn print_mode_retry_delay_first_attempt_is_base() {
        let config = Config {
            retry: Some(pi::config::RetrySettings {
                enabled: Some(true),
                max_retries: Some(3),
                base_delay_ms: Some(2000),
                max_delay_ms: Some(60_000),
                ..pi::config::RetrySettings::default()
            }),
            ..Config::default()
        };
        assert_eq!(print_mode_retry_delay_ms(&config, 1), 2000);
    }

    #[test]
    fn print_mode_retry_delay_doubles_each_attempt() {
        let config = Config {
            retry: Some(pi::config::RetrySettings {
                enabled: Some(true),
                max_retries: Some(5),
                base_delay_ms: Some(1000),
                max_delay_ms: Some(60_000),
                ..pi::config::RetrySettings::default()
            }),
            ..Config::default()
        };
        assert_eq!(print_mode_retry_delay_ms(&config, 2), 2000);
        assert_eq!(print_mode_retry_delay_ms(&config, 3), 4000);
    }

    #[test]
    fn print_mode_retry_delay_capped_at_max() {
        let config = Config {
            retry: Some(pi::config::RetrySettings {
                enabled: Some(true),
                max_retries: Some(10),
                base_delay_ms: Some(2000),
                max_delay_ms: Some(10_000),
                ..pi::config::RetrySettings::default()
            }),
            ..Config::default()
        };
        let delay = print_mode_retry_delay_ms(&config, 5);
        assert!(delay <= 10_000, "delay {delay} should be capped at 10000");
    }

    #[test]
    fn is_retryable_prompt_result_identifies_retryable_errors() {
        use pi::model::{AssistantMessage, Usage};

        let retryable = AssistantMessage {
            content: vec![],
            api: "test".to_string(),
            provider: "test".to_string(),
            model: "test".to_string(),
            usage: Usage::default(),
            stop_reason: StopReason::Error,
            stop_details: None,
            error_message: Some("429 rate limit exceeded".to_string()),
            timestamp: 0,
        };
        assert!(is_retryable_prompt_result(&retryable));

        let not_retryable = AssistantMessage {
            error_message: Some("invalid api key".to_string()),
            stop_details: None,
            ..retryable.clone()
        };
        assert!(!is_retryable_prompt_result(&not_retryable));

        let success = AssistantMessage {
            stop_reason: StopReason::Stop,
            stop_details: None,
            error_message: None,
            ..retryable
        };
        assert!(!is_retryable_prompt_result(&success));
    }

    /// (bd-8188r) A session-persistence failure whose wrapped prose contains
    /// transient-looking phrases must never classify as retryable: the
    /// flattening into `error_message` loses the typed boundary, so the
    /// stable prefix is the only reliable signal left.
    #[test]
    fn is_retryable_prompt_result_rejects_session_persistence_marker() {
        use pi::model::{AssistantMessage, Usage};

        let build_error_turn = |flattened: String| AssistantMessage {
            content: vec![],
            api: "test".to_string(),
            provider: "test".to_string(),
            model: "test".to_string(),
            usage: Usage::default(),
            stop_reason: StopReason::Error,
            stop_details: None,
            error_message: Some(flattened),
            timestamp: 0,
        };

        let persistence_failure = build_error_turn(format!(
            "{}persist failed: connection reset by peer",
            pi::error::Error::SESSION_PERSISTENCE_PREFIX
        ));
        assert!(!is_retryable_prompt_result(&persistence_failure));

        let same_prose_without_marker =
            build_error_turn("persist failed: connection reset by peer".to_string());
        assert!(is_retryable_prompt_result(&same_prose_without_marker));
    }

    /// (bd-8188r) The marker helper agrees with the error constructor's
    /// flattened form and rejects ordinary transient prose.
    #[test]
    fn message_marks_session_persistence_matches_error_prefix() {
        let flattened = pi::error::Error::session_persistence("jsonl sync failed").to_string();
        assert!(message_marks_session_persistence(&flattened));
        assert!(!message_marks_session_persistence("connection reset"));
        assert!(!message_marks_session_persistence(
            "500 internal server error"
        ));
    }

    #[test]
    fn headless_commands_require_original_argument_provenance() {
        for input in [
            "/compact",
            "/compact shake",
            "/retry",
            "/handoff",
            "/handoff preserve the migration plan",
        ] {
            assert_eq!(parse_print_command(input, false).unwrap(), None);
        }
        assert_eq!(
            parse_print_command(" /retry \n", true).unwrap(),
            Some(PrintCommand::Retry)
        );
        assert_eq!(
            parse_print_command("/compact shake", true).unwrap(),
            Some(PrintCommand::Shake)
        );
        for input in ["/retrying", "Explain /compact", "/my-template"] {
            assert_eq!(parse_print_command(input, true).unwrap(), None);
        }
        assert_eq!(
            parse_print_command("/handoff preserve the migration plan", true).unwrap(),
            Some(PrintCommand::Handoff)
        );
        for input in [
            "/retry extra",
            "/compact unknown",
            "/handoff invalid\0focus",
            // Terminal-only modes are refused, not sent as focus text.
            "/handoff --report human",
            "/handoff --model gpt-5",
            "/handoff -x keep this",
        ] {
            let error = parse_print_command(input, true).unwrap_err();
            assert_eq!(exit_code_for_error(&error), EXIT_CODE_FAILURE);
        }
        assert_eq!(
            parse_print_command("/handoff -- --report is part of the focus", true).unwrap(),
            Some(PrintCommand::Handoff)
        );
        assert_eq!(
            [
                "-- --report is part of the focus",
                " keep X ",
                "--",
                "--report human"
            ]
            .map(print_handoff_focus),
            [
                Some("--report is part of the focus"),
                Some("keep X"),
                Some(""),
                None
            ]
        );
        assert!(parse_print_command(&format!("/handoff {}", "x".repeat(4097)), true).is_err());
        let requests = prepare_print_requests(
            vec![
                "/retry".into(),
                "/retry".into(),
                "@literal-data".into(),
                "/compact".into(),
            ],
            true,
        )
        .unwrap();
        assert_eq!(
            requests
                .iter()
                .map(|request| request.command)
                .collect::<Vec<_>>(),
            vec![
                None,
                Some(PrintCommand::Retry),
                None,
                Some(PrintCommand::Compact)
            ]
        );
        assert_eq!(requests[0].text, "/retry");
        assert_eq!(requests[2].text, "@literal-data");
    }

    #[test]
    fn attachment_bytes_cannot_become_commands_and_attached_commands_cannot_drop_files() {
        let directory = TempDir::new().expect("input directory");
        fs::write(directory.path().join("input.txt"), "/retry\n").expect("fixture");
        let workspace = pi::workspace::WorkspaceHandle::single(directory.path());
        for (mut messages, piped, should_refuse) in [
            (Vec::<String>::new(), false, false),
            (vec!["/retry".to_string()], true, false),
            (vec!["/retry".to_string()], false, true),
            (vec!["/handoff keep the plan".to_string()], false, true),
        ] {
            let initial = pi::app::prepare_initial_message(
                directory.path(),
                &["input.txt".to_string()],
                &mut messages,
                pi::tools::FileArgumentOptions::default(),
                &workspace,
            )
            .unwrap()
            .expect("file input");
            assert!(initial.text.contains("/retry"));
            assert_eq!(
                validate_print_attachment_command(&initial, piped).is_err(),
                should_refuse
            );
        }
        let mut messages = vec!["/retry".to_string(), "/compact".to_string()];
        let initial = pi::app::prepare_initial_message(
            directory.path(),
            &["input.txt".to_string()],
            &mut messages,
            pi::tools::FileArgumentOptions::default(),
            &workspace,
        )
        .unwrap()
        .expect("file and piped input");
        validate_print_attachment_command(&initial, true).expect("piped data is not a command");
        let requests = prepare_print_requests(messages, false).unwrap();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].command, Some(PrintCommand::Compact));
    }

    #[derive(Default)]
    enum HeadlessCommandBehavior {
        #[default]
        Complete,
        Text(String),
        Reject,
        Empty,
        MessageTruncated,
        DoneTruncated,
        ToolCall,
        MissingTerminal,
        Cancel(AbortHandle),
        EditSession(Arc<Mutex<Session>>),
    }

    #[derive(Default)]
    struct HeadlessCommandProvider {
        requests: StdMutex<Vec<serde_json::Value>>,
        metadata: StdMutex<Vec<serde_json::Value>>,
        behavior: HeadlessCommandBehavior,
    }

    #[async_trait::async_trait]
    #[allow(clippy::unnecessary_literal_bound)]
    impl pi::provider::Provider for HeadlessCommandProvider {
        fn name(&self) -> &str {
            "headless-command-fixture"
        }

        fn api(&self) -> &str {
            "test-api"
        }

        fn model_id(&self) -> &str {
            "test-model"
        }

        async fn stream(
            &self,
            context: &pi::provider::Context<'_>,
            options: &pi::provider::StreamOptions,
        ) -> pi::error::Result<
            std::pin::Pin<
                Box<dyn futures::Stream<Item = pi::error::Result<pi::model::StreamEvent>> + Send>,
            >,
        > {
            self.requests
                .lock()
                .unwrap()
                .push(serde_json::to_value(&context.messages).unwrap());
            // ToolDef is not Serialize; the names show which tools were offered.
            let tools: Vec<&str> = context
                .tools
                .iter()
                .map(|tool| tool.name.as_str())
                .collect();
            self.metadata.lock().unwrap().push(json!({
                "system": context.system_prompt,
                "tools": tools,
                "sessionId": options.session_id,
                "promptCacheKey": options.prompt_cache_key,
                "maxTokens": options.max_tokens,
                "providerHook": options.before_provider_request.is_some(),
            }));
            match &self.behavior {
                HeadlessCommandBehavior::Reject => {
                    return Err(pi::error::Error::api("Handoff synthesis rejected"));
                }
                HeadlessCommandBehavior::Cancel(handle) => {
                    handle.abort();
                    return Ok(Box::pin(futures::stream::pending()));
                }
                HeadlessCommandBehavior::EditSession(stored) => {
                    let cx = pi::agent_cx::AgentCx::for_request();
                    stored.lock(cx.cx()).await.unwrap().append_message(
                        pi::session::SessionMessage::User {
                            content: pi::model::UserContent::Text("A newer authored turn".into()),
                            timestamp: Some(0),
                        },
                    );
                }
                _ => {}
            }
            let mut message = AssistantMessage {
                content: vec![ContentBlock::Text(pi::model::TextContent::new(
                    "Retained summary",
                ))],
                api: self.api().to_string(),
                provider: self.name().to_string(),
                model: self.model_id().to_string(),
                usage: pi::model::Usage::default(),
                stop_reason: StopReason::Stop,
                stop_details: None,
                error_message: None,
                timestamp: 0,
            };
            match &self.behavior {
                HeadlessCommandBehavior::Text(text) => {
                    message.content = vec![ContentBlock::Text(pi::model::TextContent::new(text))];
                }
                HeadlessCommandBehavior::Empty => message.content.clear(),
                HeadlessCommandBehavior::MessageTruncated => {
                    message.stop_reason = StopReason::Length;
                }
                HeadlessCommandBehavior::ToolCall => {
                    message
                        .content
                        .push(ContentBlock::ToolCall(pi::model::ToolCall {
                            id: "unexpected-handoff-tool".into(),
                            name: "write".into(),
                            arguments: json!({"path": "should-not-exist.txt", "content": "bad"}),
                            thought_signature: None,
                        }));
                }
                _ => {}
            }
            let mut events = vec![Ok(pi::model::StreamEvent::Start {
                partial: message.clone(),
            })];
            if !matches!(&self.behavior, HeadlessCommandBehavior::MissingTerminal) {
                events.push(Ok(pi::model::StreamEvent::Done {
                    reason: if matches!(&self.behavior, HeadlessCommandBehavior::DoneTruncated) {
                        StopReason::Length
                    } else {
                        StopReason::Stop
                    },
                    message,
                }));
            }
            Ok(Box::pin(futures::stream::iter(events)))
        }
    }

    fn headless_command_session(
        provider: &Arc<HeadlessCommandProvider>,
        stored: Session,
        save_enabled: bool,
        compaction_enabled: bool,
    ) -> AgentSession {
        headless_command_session_with_config(
            provider,
            stored,
            save_enabled,
            compaction_enabled,
            AgentConfig::default(),
        )
    }

    fn headless_command_session_with_config(
        provider: &Arc<HeadlessCommandProvider>,
        stored: Session,
        save_enabled: bool,
        compaction_enabled: bool,
        config: AgentConfig,
    ) -> AgentSession {
        let mut agent = Agent::new(
            Arc::clone(provider) as Arc<dyn pi::provider::Provider>,
            ToolRegistry::new(&[], Path::new("."), None),
            config,
        );
        agent.set_model_accepts_images(true);
        agent.replace_messages(stored.to_messages_for_current_path());
        AgentSession::new(
            agent,
            Arc::new(Mutex::new(stored)),
            save_enabled,
            ResolvedCompactionSettings {
                enabled: compaction_enabled,
                context_window_tokens: 128,
                reserve_tokens: 16,
                keep_recent_tokens: 8,
                ..ResolvedCompactionSettings::default()
            },
        )
    }

    fn headless_compaction_history() -> Session {
        let mut stored = Session::in_memory();
        for text in [
            "older context ".repeat(300),
            "prior decisions ".repeat(300),
            "continue".to_string(),
        ] {
            stored.append_message(pi::session::SessionMessage::User {
                content: pi::model::UserContent::Text(text),
                timestamp: Some(0),
            });
        }
        stored
    }

    #[test]
    fn headless_retry_preserves_native_input_and_the_abandoned_branch_on_disk() {
        run_cli_workdir_test(async {
            let directory = TempDir::new().expect("session directory");
            let path = directory.path().join("headless.jsonl");
            let provider = Arc::new(HeadlessCommandProvider::default());
            let content = pi::model::UserContent::Blocks(vec![
                ContentBlock::Text(pi::model::TextContent::new("Read this image")),
                ContentBlock::Image(pi::model::ImageContent {
                    data: "aGVsbG8=".to_string(),
                    mime_type: "image/png".to_string(),
                }),
                ContentBlock::Media(pi::model::MediaContent {
                    data: "YXVkaW8=".to_string(),
                    mime_type: "audio/wav".to_string(),
                    name: Some("voice.wav".to_string()),
                }),
                ContentBlock::Text(pi::model::TextContent::new("Keep the ordered context")),
            ]);
            let mut stored = Session::create_with_dir(Some(directory.path().to_path_buf()));
            stored.path = Some(path.clone());
            let old_user = stored.append_message(pi::session::SessionMessage::User {
                content: content.clone(),
                timestamp: Some(0),
            });
            stored.save().await.unwrap();
            let mut session = headless_command_session(&provider, stored, true, false);
            let (_abort, signal) = AbortHandle::new();
            let outcome =
                execute_print_command(&mut session, PrintCommand::Retry, "", &signal, |_| {})
                    .await
                    .unwrap();
            let PrintCommandOutcome::Retry(recovered) = outcome else {
                panic!("native retry input")
            };
            assert_eq!(
                serde_json::to_value(&recovered).unwrap(),
                serde_json::to_value(&content).unwrap()
            );
            assert!(provider.requests.lock().unwrap().is_empty());
            assert!(session.agent.messages().is_empty());
            let response = run_print_recovery_fixture(&mut session, print_retry_input(recovered))
                .await
                .unwrap();
            ensure_print_command_response(&response).unwrap();
            let reopened = Session::open(path.to_str().unwrap()).await.unwrap();
            assert!(
                reopened.get_entry(&old_user).is_some(),
                "abandoned branch is retained"
            );
            let users = reopened
                .entries
                .iter()
                .filter(|entry| {
                    matches!(entry,
                        pi::session::SessionEntry::Message(entry)
                            if matches!(entry.message, pi::session::SessionMessage::User { .. }))
                })
                .count();
            assert_eq!(
                users, 2,
                "the repeated turn is a sibling, not a destructive replacement"
            );
            let active = reopened.to_messages_for_current_path();
            let pi::model::Message::User(user) = &active[0] else {
                panic!("active user")
            };
            assert_eq!(
                serde_json::to_value(&user.content).unwrap(),
                serde_json::to_value(content).unwrap()
            );
            let requests = provider.requests.lock().unwrap();
            assert_eq!(requests.len(), 1);
            assert!(!requests[0].to_string().contains("/retry"));
            drop(requests);
        });
    }

    #[test]
    fn headless_retry_does_not_promote_expanded_text_into_authored_keywords() {
        run_cli_workdir_test(async {
            let text = "ultrathink from an expanded template";
            for content in [
                pi::model::UserContent::Text(text.to_string()),
                pi::model::UserContent::Blocks(vec![ContentBlock::Text(
                    pi::model::TextContent::new(text),
                )]),
            ] {
                let provider = Arc::new(HeadlessCommandProvider::default());
                let mut stored = Session::in_memory();
                stored.append_message(pi::session::SessionMessage::User {
                    content,
                    timestamp: Some(0),
                });
                let mut session = headless_command_session(&provider, stored, false, false);
                let (_abort, signal) = AbortHandle::new();
                let outcome =
                    execute_print_command(&mut session, PrintCommand::Retry, "", &signal, |_| {})
                        .await
                        .unwrap();
                let PrintCommandOutcome::Retry(recovered) = outcome else {
                    panic!("native retry input")
                };
                run_print_recovery_fixture(&mut session, print_retry_input(recovered))
                    .await
                    .unwrap();
                let cx = pi::agent_cx::AgentCx::for_request();
                {
                    let stored = session.session.lock(cx.cx()).await.unwrap();
                    assert!(!stored.entries.iter().any(|entry| {
                        matches!(entry,
                            pi::session::SessionEntry::Custom(entry)
                                if entry.custom_type == "magic_keyword")
                    }));
                }
                // Positive control: a freshly authored occurrence still works.
                run_print_recovery_fixture(
                    &mut session,
                    PromptInput::Text {
                        text: text.to_string(),
                        keyword_scan_source: Some(text.to_string()),
                    },
                )
                .await
                .unwrap();
                let stored = session.session.lock(cx.cx()).await.unwrap();
                assert!(stored.entries.iter().any(|entry| {
                    matches!(entry,
                        pi::session::SessionEntry::Custom(entry)
                            if entry.custom_type == "magic_keyword")
                }));
            }
        });
    }

    #[test]
    fn headless_compaction_runs_native_maintenance_instead_of_a_user_prompt() {
        run_cli_workdir_test(async {
            for command in [PrintCommand::Compact, PrintCommand::Shake] {
                let provider = Arc::new(HeadlessCommandProvider::default());
                let mut session =
                    headless_command_session(&provider, headless_compaction_history(), false, true);
                // A real window: the history is far below the automatic
                // threshold, which a requested compaction does not wait for.
                session.set_compaction_context_window(200_000);
                let (_abort, signal) = AbortHandle::new();
                let outcome = execute_print_command(&mut session, command, "", &signal, |_| {})
                    .await
                    .unwrap();
                assert!(matches!(outcome, PrintCommandOutcome::Compacted(Some(_))));
                let cx = pi::agent_cx::AgentCx::for_request();
                let stored = session.session.lock(cx.cx()).await.unwrap();
                assert!(
                    stored
                        .entries
                        .iter()
                        .any(|entry| { matches!(entry, pi::session::SessionEntry::Compaction(_)) })
                );
                let requests = provider.requests.lock().unwrap();
                assert_eq!(
                    requests.len(),
                    usize::from(command == PrintCommand::Compact)
                );
                assert!(
                    requests
                        .iter()
                        .all(|request| !request.to_string().contains("/compact"))
                );
                drop(requests);
            }
        });
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn headless_handoff_persists_in_place_and_preserves_the_native_recent_turn() {
        run_cli_workdir_test(async {
            let directory = TempDir::new().unwrap();
            let path = directory.path().join("handoff.jsonl");
            let provider = Arc::new(HeadlessCommandProvider::default());
            let mut stored = headless_compaction_history();
            stored.path = Some(path.clone());
            stored.session_dir = Some(directory.path().to_path_buf());
            stored.header.parent_session = Some("original-parent.jsonl".into());
            stored.set_name("Migration work");
            let content = pi::model::UserContent::Blocks(vec![
                ContentBlock::Text(pi::model::TextContent::new("Keep these exact inputs")),
                ContentBlock::Image(pi::model::ImageContent {
                    data: "aGVsbG8=".into(),
                    mime_type: "image/png".into(),
                }),
                ContentBlock::Media(pi::model::MediaContent {
                    data: "YXVkaW8=".into(),
                    mime_type: "audio/wav".into(),
                    name: Some("voice.wav".into()),
                }),
            ]);
            let kept_user = stored.append_message(pi::session::SessionMessage::User {
                content: content.clone(),
                timestamp: Some(0),
            });
            stored.append_message(pi::session::SessionMessage::Assistant {
                message: AssistantMessage {
                    content: vec![ContentBlock::ToolCall(pi::model::ToolCall {
                        id: "completed-read".into(),
                        name: "read".into(),
                        arguments: json!({"path": "migration.md"}),
                        thought_signature: None,
                    })],
                    stop_reason: StopReason::ToolUse,
                    ..AssistantMessage::default()
                },
            });
            stored.append_message(pi::session::SessionMessage::ToolResult {
                tool_call_id: "completed-read".into(),
                tool_name: "read".into(),
                content: vec![ContentBlock::Text(pi::model::TextContent::new(
                    "Completed migration evidence",
                ))],
                details: None,
                is_error: false,
                timestamp: Some(0),
            });
            stored.save().await.unwrap();
            let original_id = stored.header.id.clone();
            let original_leaf = stored.leaf_id().map(str::to_string);
            let original_entries = serde_json::to_value(&stored.entries).unwrap();
            let original_count = stored.entries.len();
            let mut session = headless_command_session(&provider, stored, true, false);
            session.set_compaction_context_window(128_000);
            let options = session.agent.stream_options_mut();
            options.session_id = Some("primary-transport".into());
            options.prompt_cache_key = Some("primary-cache".into());
            options.max_tokens = Some(8192);
            options.before_provider_request =
                Some(pi::provider::BeforeProviderRequestHook::new(|_| {
                    Box::pin(async { None })
                }));
            let (_abort, signal) = AbortHandle::new();
            let outcome = execute_print_command(
                &mut session,
                PrintCommand::Handoff,
                "preserve migration decisions and next steps",
                &signal,
                |_| {},
            )
            .await
            .unwrap();
            let PrintCommandOutcome::Compacted(Some(result)) = outcome else {
                panic!("handoff must report its installed result")
            };
            assert_eq!(result["details"]["mode"], "handoff");
            assert_eq!(result["firstKeptEntryId"], kept_user);
            let reopened = Session::open(path.to_str().unwrap()).await.unwrap();
            assert_eq!(reopened.header.id, original_id);
            assert_eq!(
                reopened.header.parent_session.as_deref(),
                Some("original-parent.jsonl")
            );
            assert_eq!(reopened.path.as_deref(), Some(path.as_path()));
            assert_eq!(reopened.entries.len(), original_count + 1);
            assert_eq!(
                serde_json::to_value(&reopened.entries[..original_count]).unwrap(),
                original_entries,
                "all original history and branch metadata remain archived",
            );
            let pi::session::SessionEntry::Compaction(entry) = reopened.entries.last().unwrap()
            else {
                panic!("durable compaction entry")
            };
            assert_eq!(entry.base.parent_id, original_leaf);
            assert_eq!(entry.details.as_ref().unwrap()["mode"], "handoff");
            let active = reopened.to_messages_for_current_path();
            assert!(active.iter().any(|message| matches!(message,
                pi::model::Message::User(user)
                    if serde_json::to_value(&user.content).unwrap()
                        == serde_json::to_value(&content).unwrap()
            )));
            let active_json = serde_json::to_string(&active).unwrap();
            assert!(active_json.contains("Retained summary"));
            assert!(active_json.contains("Completed migration evidence"));
            assert!(!active_json.contains("older context "));
            assert!(!active_json.contains("/handoff"));
            {
                let requests = provider.requests.lock().unwrap();
                assert_eq!(requests.len(), 1);
                assert!(
                    requests[0]
                        .to_string()
                        .contains("preserve migration decisions and next steps")
                );
                assert!(!requests[0].to_string().contains("YXVkaW8="));
                drop(requests);
                let metadata = provider.metadata.lock().unwrap();
                assert_eq!(metadata[0]["tools"], json!([]));
                assert_ne!(metadata[0]["sessionId"], "primary-transport");
                assert!(
                    metadata[0]["sessionId"]
                        .as_str()
                        .is_some_and(|id| !id.is_empty())
                );
                assert!(metadata[0]["promptCacheKey"].is_null());
                assert_eq!(metadata[0]["maxTokens"], 256);
                assert_eq!(metadata[0]["providerHook"], false);
            }
            assert_eq!(
                session.agent.stream_options().session_id.as_deref(),
                Some("primary-transport")
            );
            run_print_recovery_fixture(
                &mut session,
                PromptInput::Text {
                    text: "Continue from this checkpoint".into(),
                    keyword_scan_source: Some("Continue from this checkpoint".into()),
                },
            )
            .await
            .unwrap();
            let requests = provider.requests.lock().unwrap();
            assert_eq!(requests.len(), 2);
            let next_request = requests[1].to_string();
            drop(requests);
            assert!(next_request.contains("Retained summary"));
            assert!(next_request.contains("aGVsbG8="));
            assert!(next_request.contains("YXVkaW8="));
            assert!(next_request.contains("Completed migration evidence"));
            assert!(!next_request.contains("older context "));
        });
    }

    #[test]
    fn headless_handoff_failed_or_incomplete_synthesis_never_falls_back_or_changes_disk() {
        run_cli_workdir_test(async {
            for behavior in [
                HeadlessCommandBehavior::Reject,
                HeadlessCommandBehavior::Empty,
                HeadlessCommandBehavior::MessageTruncated,
                HeadlessCommandBehavior::DoneTruncated,
                HeadlessCommandBehavior::ToolCall,
                HeadlessCommandBehavior::MissingTerminal,
            ] {
                let directory = TempDir::new().unwrap();
                let path = directory.path().join("failed-handoff.jsonl");
                let provider = Arc::new(HeadlessCommandProvider {
                    behavior,
                    ..Default::default()
                });
                let mut stored = headless_compaction_history();
                stored.path = Some(path.clone());
                stored.session_dir = Some(directory.path().to_path_buf());
                stored.save().await.unwrap();
                let before = fs::read(&path).unwrap();
                let old_leaf = stored.leaf_id().map(str::to_string);
                let old_entries = serde_json::to_value(&stored.entries).unwrap();
                let mut session = headless_command_session(&provider, stored, true, true);
                assert!(pi::compaction::requires_forced_local_compaction(
                    pi::compaction::estimate_model_context_tokens(session.agent.messages()),
                    session.compaction_settings(),
                ));
                let (_abort, signal) = AbortHandle::new();
                let error =
                    execute_print_command(&mut session, PrintCommand::Handoff, "", &signal, |_| {})
                        .await
                        .unwrap_err();
                assert_eq!(exit_code_for_error(&error), EXIT_CODE_FAILURE);
                assert_eq!(provider.requests.lock().unwrap().len(), 1);
                assert_eq!(fs::read(&path).unwrap(), before);
                let cx = pi::agent_cx::AgentCx::for_request();
                let stored = session.session.lock(cx.cx()).await.unwrap();
                assert_eq!(stored.leaf_id(), old_leaf.as_deref());
                assert_eq!(serde_json::to_value(&stored.entries).unwrap(), old_entries);
            }
        });
    }

    #[test]
    fn headless_handoff_cancellation_and_changed_source_refuse_installation() {
        run_cli_workdir_test(async {
            let (abort, signal) = AbortHandle::new();
            let provider = Arc::new(HeadlessCommandProvider {
                behavior: HeadlessCommandBehavior::Cancel(abort),
                ..Default::default()
            });
            let stored = headless_compaction_history();
            let old_entries = serde_json::to_value(&stored.entries).unwrap();
            let mut session = headless_command_session(&provider, stored, false, false);
            let error =
                execute_print_command(&mut session, PrintCommand::Handoff, "", &signal, |_| {})
                    .await
                    .unwrap_err();
            assert_eq!(exit_code_for_error(&error), EXIT_CODE_FAILURE);
            assert_eq!(provider.requests.lock().unwrap().len(), 1);
            let cx = pi::agent_cx::AgentCx::for_request();
            assert_eq!(
                serde_json::to_value(&session.session.lock(cx.cx()).await.unwrap().entries)
                    .unwrap(),
                old_entries,
            );

            let stored = Arc::new(Mutex::new(headless_compaction_history()));
            let provider = Arc::new(HeadlessCommandProvider {
                behavior: HeadlessCommandBehavior::EditSession(Arc::clone(&stored)),
                ..Default::default()
            });
            let agent = Agent::new(
                Arc::clone(&provider) as Arc<dyn pi::provider::Provider>,
                ToolRegistry::new(&[], Path::new("."), None),
                AgentConfig::default(),
            );
            let mut session = AgentSession::new(
                agent,
                Arc::clone(&stored),
                false,
                ResolvedCompactionSettings {
                    enabled: false,
                    keep_recent_tokens: 8,
                    ..Default::default()
                },
            );
            let (_abort, signal) = AbortHandle::new();
            let error =
                execute_print_command(&mut session, PrintCommand::Handoff, "", &signal, |_| {})
                    .await
                    .unwrap_err();
            assert!(error.to_string().contains("source changed"));
            let stored = stored.lock(cx.cx()).await.unwrap();
            assert!(
                !stored
                    .entries
                    .iter()
                    .any(|entry| matches!(entry, pi::session::SessionEntry::Compaction(_)))
            );
            assert!(
                serde_json::to_string(&stored.entries)
                    .unwrap()
                    .contains("A newer authored turn")
            );
        });
    }

    #[test]
    fn headless_handoff_applies_privacy_to_focus_source_and_saved_summary() {
        run_cli_workdir_test(async {
            for mode in ["obfuscate", "block"] {
                let provider = Arc::new(HeadlessCommandProvider {
                    behavior: HeadlessCommandBehavior::Text("ACME-123456 and ACME-654321".into()),
                    ..Default::default()
                });
                let mut stored = Session::in_memory();
                for text in [
                    "ACME-123456 was used during earlier work",
                    "Continue the current task with all of the preserved context",
                ] {
                    stored.append_message(pi::session::SessionMessage::User {
                        content: pi::model::UserContent::Text(text.into()),
                        timestamp: Some(0),
                    });
                }
                let original = serde_json::to_value(&stored.entries).unwrap();
                let mut session = headless_command_session_with_config(
                    &provider,
                    stored,
                    false,
                    false,
                    AgentConfig {
                        secrets: Some(pi::secrets::SecretsSettings {
                            mode: Some(mode.into()),
                            extra_patterns: Some(vec![r"ACME-[0-9]{6}".into()]),
                        }),
                        ..Default::default()
                    },
                );
                let (_abort, signal) = AbortHandle::new();
                let result = execute_print_command(
                    &mut session,
                    PrintCommand::Handoff,
                    "Consider ACME-654321",
                    &signal,
                    |_| {},
                )
                .await;
                let cx = pi::agent_cx::AgentCx::for_request();
                let stored = session.session.lock(cx.cx()).await.unwrap();
                if mode == "block" {
                    assert!(result.unwrap_err().to_string().contains("PI_SECRET_BLOCK"));
                    assert!(provider.requests.lock().unwrap().is_empty());
                    assert_eq!(serde_json::to_value(&stored.entries).unwrap(), original);
                } else {
                    let PrintCommandOutcome::Compacted(Some(result)) = result.unwrap() else {
                        panic!("privacy-screened handoff")
                    };
                    let requests = provider.requests.lock().unwrap();
                    assert_eq!(requests.len(), 1);
                    let request = requests[0].to_string();
                    drop(requests);
                    let summary = result["summary"].as_str().unwrap();
                    for secret in ["ACME-123456", "ACME-654321"] {
                        assert!(!request.contains(secret));
                        assert!(!summary.contains(secret));
                    }
                    assert_eq!(
                        serde_json::to_value(&stored.entries[..2]).unwrap(),
                        original,
                        "privacy projection must not rewrite original evidence",
                    );
                }
            }
        });
    }

    #[test]
    fn headless_handoff_honors_hook_cancellation_and_refuses_replacement_summaries() {
        run_cli_workdir_test(async {
            for response in [
                json!(false),
                json!({"compaction": {
                    "summary": "Unscreened extension summary", "firstKeptEntryId": "unknown"
                }}),
            ] {
                let directory = TempDir::new().unwrap();
                let path = directory.path().join("handoff-hook.native.json");
                fs::write(
                    &path,
                    serde_json::to_vec(&json!({
                        "id": "handoff-hook", "name": "handoff-hook", "version": "1.0.0",
                        "apiVersion": pi::extensions::PROTOCOL_VERSION,
                        "eventHooks": ["session_before_compact"],
                        "eventResponses": {"session_before_compact": response}
                    }))
                    .unwrap(),
                )
                .unwrap();
                let manager = pi::extensions::ExtensionManager::new();
                manager
                    .set_native_runtime(NativeRustExtensionRuntimeHandle::start().await.unwrap());
                manager
                    .load_native_extensions(vec![
                        pi::extensions::NativeRustExtensionLoadSpec::from_entry_path(&path)
                            .unwrap(),
                    ])
                    .await
                    .unwrap();
                let provider = Arc::new(HeadlessCommandProvider::default());
                let stored = headless_compaction_history();
                let old_entries = serde_json::to_value(&stored.entries).unwrap();
                let mut session = headless_command_session(&provider, stored, false, false);
                session.extensions = Some(pi::extensions::ExtensionRegion::new(manager));
                let (_abort, signal) = AbortHandle::new();
                let error = execute_print_command(
                    &mut session,
                    PrintCommand::Handoff,
                    "Keep decisions",
                    &signal,
                    |_| {},
                )
                .await
                .unwrap_err();
                assert_eq!(exit_code_for_error(&error), EXIT_CODE_FAILURE);
                assert!(provider.requests.lock().unwrap().is_empty());
                let cx = pi::agent_cx::AgentCx::for_request();
                assert_eq!(
                    serde_json::to_value(&session.session.lock(cx.cx()).await.unwrap().entries)
                        .unwrap(),
                    old_entries,
                );
                session.extensions.as_ref().unwrap().shutdown().await;
            }
        });
    }

    #[test]
    fn headless_compaction_extension_cancellation_fails_without_dispatch_or_mutation() {
        run_cli_workdir_test(async {
            let provider = Arc::new(HeadlessCommandProvider::default());
            let stored = headless_compaction_history();
            let old_leaf = stored.leaf_id().map(str::to_string);
            let mut session = headless_command_session(&provider, stored, false, true);
            let directory = TempDir::new().unwrap();
            let path = directory.path().join("cancel-compact.native.json");
            let descriptor = json!({
                "id": "cancel-compact", "name": "cancel-compact", "version": "1.0.0",
                "apiVersion": pi::extensions::PROTOCOL_VERSION,
                "eventHooks": ["session_before_compact"],
                "eventResponses": {"session_before_compact": false}
            });
            fs::write(&path, serde_json::to_vec(&descriptor).unwrap()).unwrap();
            let manager = pi::extensions::ExtensionManager::new();
            manager.set_native_runtime(NativeRustExtensionRuntimeHandle::start().await.unwrap());
            manager
                .load_native_extensions(vec![
                    pi::extensions::NativeRustExtensionLoadSpec::from_entry_path(&path).unwrap(),
                ])
                .await
                .unwrap();
            session.extensions = Some(pi::extensions::ExtensionRegion::new(manager));
            let (_abort, signal) = AbortHandle::new();
            let events = Arc::new(StdMutex::new(Vec::new()));
            let captured = Arc::clone(&events);
            let error = execute_print_command(
                &mut session,
                PrintCommand::Compact,
                "",
                &signal,
                move |event| captured.lock().unwrap().push(event),
            )
            .await
            .unwrap_err();
            assert_eq!(exit_code_for_error(&error), EXIT_CODE_FAILURE);
            assert!(provider.requests.lock().unwrap().is_empty());
            assert!(events.lock().unwrap().iter().any(|event| {
                matches!(event, AgentEvent::ManualCompactionEnd { aborted: true, .. })
            }));
            let cx = pi::agent_cx::AgentCx::for_request();
            let stored = session.session.lock(cx.cx()).await.unwrap();
            assert_eq!(stored.leaf_id(), old_leaf.as_deref());
            assert!(
                !stored
                    .entries
                    .iter()
                    .any(|entry| { matches!(entry, pi::session::SessionEntry::Compaction(_)) })
            );
            drop(stored);
            session.extensions.as_ref().unwrap().shutdown().await;
        });
    }

    #[test]
    fn headless_command_refusals_and_cancellation_do_not_dispatch() {
        run_cli_workdir_test(async {
            let provider = Arc::new(HeadlessCommandProvider::default());
            let mut session =
                headless_command_session(&provider, Session::in_memory(), false, false);
            let (abort, signal) = AbortHandle::new();
            for command in [
                PrintCommand::Compact,
                PrintCommand::Retry,
                PrintCommand::Handoff,
            ] {
                let error = execute_print_command(&mut session, command, "", &signal, |_| {})
                    .await
                    .unwrap_err();
                assert_eq!(exit_code_for_error(&error), EXIT_CODE_FAILURE);
            }
            let mut single_turn = Session::in_memory();
            single_turn.append_message(pi::session::SessionMessage::User {
                content: pi::model::UserContent::Text("One large authored turn ".repeat(300)),
                timestamp: Some(0),
            });
            let mut single_session = headless_command_session(&provider, single_turn, false, false);
            let error = execute_print_command(
                &mut single_session,
                PrintCommand::Handoff,
                "",
                &signal,
                |_| {},
            )
            .await
            .unwrap_err();
            assert!(error.to_string().contains("Nothing safe to hand off"));
            abort.abort();
            assert!(
                execute_print_command(&mut session, PrintCommand::Retry, "", &signal, |_| {})
                    .await
                    .is_err()
            );
            assert!(session.agent.messages().is_empty());
            assert!(provider.requests.lock().unwrap().is_empty());
            let failed = AssistantMessage {
                stop_reason: StopReason::Error,
                error_message: Some("provider refused retry".to_string()),
                ..AssistantMessage::default()
            };
            let error = ensure_print_command_response(&failed).unwrap_err();
            assert_eq!(exit_code_for_error(&error), EXIT_CODE_FAILURE);
        });
    }

    struct PrintRecoveryProvider {
        calls: std::sync::atomic::AtomicUsize,
        prompts: StdMutex<Vec<Option<String>>>,
        input_tokens: u64,
        transport_error: bool,
        transport_kind: Option<std::io::ErrorKind>,
    }

    #[async_trait::async_trait]
    #[allow(clippy::unnecessary_literal_bound)]
    impl pi::provider::Provider for PrintRecoveryProvider {
        fn name(&self) -> &str {
            "print-recovery"
        }

        fn api(&self) -> &str {
            "test-api"
        }

        fn model_id(&self) -> &str {
            "test-model"
        }

        async fn stream(
            &self,
            context: &pi::provider::Context<'_>,
            _options: &pi::provider::StreamOptions,
        ) -> pi::error::Result<
            std::pin::Pin<
                Box<dyn futures::Stream<Item = pi::error::Result<pi::model::StreamEvent>> + Send>,
            >,
        > {
            self.prompts
                .lock()
                .expect("capture print prompt")
                .push(context.system_prompt.as_deref().map(str::to_string));
            let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if call == 0
                && let Some(kind) = self.transport_kind
            {
                return Err(pi::error::Error::Io(Box::new(std::io::Error::new(
                    kind, "wire",
                ))));
            }
            if call == 0 && self.transport_error {
                return Err(pi::error::Error::api("server error"));
            }
            let failed = call == 0;
            let message = AssistantMessage {
                content: if failed {
                    Vec::new()
                } else {
                    vec![ContentBlock::Text(pi::model::TextContent::new("ok"))]
                },
                api: self.api().to_string(),
                provider: self.name().to_string(),
                model: self.model_id().to_string(),
                usage: pi::model::Usage {
                    input: self.input_tokens,
                    ..pi::model::Usage::default()
                },
                stop_reason: if failed {
                    StopReason::Error
                } else {
                    StopReason::Stop
                },
                stop_details: None,
                error_message: failed.then(|| "server error".to_string()),
                timestamp: 0,
            };
            let terminal = if failed {
                pi::model::StreamEvent::Error {
                    reason: StopReason::Error,
                    error: message.clone(),
                }
            } else {
                pi::model::StreamEvent::Done {
                    reason: StopReason::Stop,
                    message: message.clone(),
                }
            };
            Ok(Box::pin(futures::stream::iter(vec![
                Ok(pi::model::StreamEvent::Start { partial: message }),
                Ok(terminal),
            ])))
        }
    }

    fn print_recovery_session(provider: &Arc<PrintRecoveryProvider>) -> AgentSession {
        print_recovery_session_with_store(provider, Session::in_memory(), false)
    }

    fn print_recovery_session_with_store(
        provider: &Arc<PrintRecoveryProvider>,
        mut stored: Session,
        save_enabled: bool,
    ) -> AgentSession {
        let mut agent = Agent::new(
            Arc::clone(provider) as Arc<dyn pi::provider::Provider>,
            ToolRegistry::new(&[], Path::new("."), None),
            AgentConfig {
                system_prompt: Some("ordinary-system".to_string()),
                ..AgentConfig::default()
            },
        );
        agent.set_model_accepts_images(true);
        stored.header.provider = Some("print-recovery".to_string());
        stored.header.model_id = Some("test-model".to_string());
        AgentSession::new(
            agent,
            Arc::new(Mutex::new(stored)),
            save_enabled,
            ResolvedCompactionSettings {
                enabled: false,
                ..ResolvedCompactionSettings::default()
            },
        )
    }

    async fn run_print_recovery_fixture(
        session: &mut AgentSession,
        input: PromptInput,
    ) -> Result<AssistantMessage> {
        let config = Config {
            retry: Some(pi::config::RetrySettings {
                enabled: Some(true),
                max_retries: Some(1),
                base_delay_ms: Some(0),
                max_delay_ms: Some(0),
                ..pi::config::RetrySettings::default()
            }),
            ..Config::default()
        };
        let (_abort, signal) = AbortHandle::new();
        run_print_prompt_with_retry(
            session,
            &config,
            &signal,
            &|| |_| {},
            true,
            1,
            true,
            &Arc::new(StdMutex::new(PrintTextStreamState::default())),
            input,
            None,
            &mut PrintFailoverState::default(),
        )
        .await
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn print_failover_preserves_typed_transport_evidence_through_the_swap() {
        run_cli_workdir_test(async {
            for (kind, expected_swaps) in [
                (std::io::ErrorKind::ConnectionReset, 1),
                (std::io::ErrorKind::InvalidInput, 0),
            ] {
                let provider = Arc::new(PrintRecoveryProvider {
                    calls: std::sync::atomic::AtomicUsize::new(0),
                    prompts: StdMutex::new(Vec::new()),
                    input_tokens: 0,
                    transport_error: false,
                    transport_kind: Some(kind),
                });
                let temp = tempfile::tempdir().expect("typed failover fixture");
                let stored = Session::create_with_dir(Some(temp.path().join("sessions")));
                let mut session = print_recovery_session_with_store(&provider, stored, true);
                let mut fallback = pi::models::ad_hoc_model_entry("openai", "typed-fallback")
                    .expect("fallback model");
                // The committed fallback fails fast; this test isolates whether
                // the typed primary failure actually reaches the chain walk.
                fallback.model.base_url = "http://127.0.0.1:0/v1".to_string();
                fallback.api_key = Some("fixture-key".to_string());
                let models = vec![fallback];
                let auth = AuthStorage::empty_at(temp.path().join("auth.json"));
                let config = Config {
                    retry: Some(pi::config::RetrySettings {
                        enabled: Some(true),
                        max_retries: Some(0),
                        max_failovers_per_turn: Some(1),
                        fallback_chains: Some(std::collections::HashMap::from([(
                            "default".to_string(),
                            vec!["openai/typed-fallback".to_string()],
                        )])),
                        ..Default::default()
                    }),
                    ..Config::default()
                };
                let events = Arc::new(StdMutex::new(Vec::new()));
                let make_handler = || {
                    let events = Arc::clone(&events);
                    move |event: AgentEvent| events.lock().expect("record event").push(event)
                };
                let (_abort, signal) = AbortHandle::new();
                let result = run_print_prompt_with_retry(
                    &mut session,
                    &config,
                    &signal,
                    &make_handler,
                    true,
                    0,
                    true,
                    &Arc::new(StdMutex::new(PrintTextStreamState::default())),
                    PromptInput::Text {
                        text: "one authored input".to_string(),
                        keyword_scan_source: None,
                    },
                    Some(FailoverResolution {
                        available_models: &models,
                        auth: &auth,
                        cli_api_key: None,
                    }),
                    &mut PrintFailoverState::new(&config),
                )
                .await;
                if let Ok(message) = &result {
                    assert_eq!(message.stop_reason, StopReason::Error);
                }
                assert_eq!(provider.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
                let expected_model = if expected_swaps == 1 {
                    "typed-fallback"
                } else {
                    "test-model"
                };
                assert_eq!(session.agent.provider().model_id(), expected_model);
                let path = session
                    .session
                    .try_lock()
                    .expect("stored session")
                    .path
                    .clone()
                    .expect("saved session path");
                let reopened = Session::open(&path.display().to_string())
                    .await
                    .expect("reopen durable result");
                let persisted_swaps = reopened
                    .entries
                    .iter()
                    .filter(|entry| {
                        matches!(
                            entry,
                            pi::session::SessionEntry::ModelChange(change)
                                if change.role.as_deref() == Some("failover")
                        )
                    })
                    .count();
                assert_eq!(
                    persisted_swaps, expected_swaps,
                    "{kind:?}: the fallback decision must reach persistence"
                );
                let events = events.lock().expect("recorded events");
                let lifecycle: Vec<&str> = events
                    .iter()
                    .filter_map(|event| match event {
                        AgentEvent::AgentStart { .. } => Some("agent_start"),
                        AgentEvent::FailoverStart { class, .. } => {
                            assert_eq!(class, "transient");
                            Some("failover_start")
                        }
                        AgentEvent::FailoverEnd { .. } => Some("failover_end"),
                        AgentEvent::AgentEnd { .. } => Some("agent_end"),
                        _ => None,
                    })
                    .collect();
                let expected = if expected_swaps == 1 {
                    vec!["agent_start", "failover_start", "failover_end", "agent_end"]
                } else {
                    vec!["agent_start", "agent_end"]
                };
                assert_eq!(lifecycle, expected, "{kind:?}");
            }
        });
    }

    #[test]
    #[allow(clippy::too_many_lines)] // one invocation must preserve both durable history and admission
    fn print_primary_restore_save_failure_stops_the_invocation_before_input() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        let runtime_handle = runtime.handle();
        runtime.block_on(async {
            let temp = tempfile::tempdir().expect("restoration fixture");
            let provider = Arc::new(PrintRecoveryProvider {
                calls: std::sync::atomic::AtomicUsize::new(0),
                prompts: StdMutex::new(Vec::new()),
                input_tokens: 0,
                transport_error: false,
                transport_kind: None,
            });
            let auth = AuthStorage::load(temp.path().join("auth.json")).expect("auth");
            let mut primary = ModelRegistry::load(&auth, None)
                .find("openai", "gpt-4o")
                .expect("known primary");
            primary.api_key = Some("restore-test-key".to_string());
            let mut stored = Session::create_with_dir(Some(temp.path().to_path_buf()));
            let original_path = temp.path().join("session.jsonl");
            stored.path = Some(original_path.clone());
            stored.set_model_header(
                Some("print-recovery".to_string()),
                Some("test-model".to_string()),
                Some("off".to_string()),
            );
            stored.append_model_change_with_role_and_failover(
                "print-recovery".to_string(),
                "test-model".to_string(),
                Some("failover".to_string()),
                Some(pi::session::ModelChangeFailover {
                    primary_provider: primary.model.provider.clone(),
                    primary_model_id: primary.model.id.clone(),
                    primary_thinking_level: Some("off".to_string()),
                    fallback_provider: "print-recovery".to_string(),
                    fallback_model_id: "test-model".to_string(),
                    chain_position: Some(1),
                    cooldown_deadline: Some("2020-01-01T00:00:00Z".to_string()),
                    cooldown_secs: Some(0),
                    lifecycle_id: Some("print-restore-save-test".to_string()),
                }),
            );
            stored.save().await.expect("persist fallback provenance");
            let mut session = print_recovery_session_with_store(&provider, stored, true);
            let store = Arc::clone(&session.session);
            let blocked = temp.path().join("blocked.jsonl");
            fs::create_dir(&blocked).expect("directory blocks a session write");
            store.try_lock().expect("session").path = Some(blocked);
            let before = serde_json::to_value(&store.try_lock().expect("session").entries)
                .expect("source entries");
            let models = vec![primary];
            let (_abort, signal) = AbortHandle::new();
            let error = run_print_mode_inner(
                &mut session,
                "text",
                None,
                vec![
                    "first unadmitted prompt".to_string(),
                    "second prompt".to_string(),
                ],
                false,
                &ResourceLoader::empty(true),
                runtime_handle,
                &Config::default(),
                &pi::approval::ApprovalState::default(),
                Some(FailoverResolution {
                    available_models: &models,
                    auth: &auth,
                    cli_api_key: None,
                }),
                None,
                None,
                std::time::Instant::now(),
                &signal,
            )
            .await
            .expect_err("restoration uncertainty must stop the print invocation");
            assert!(error.to_string().contains("SESSION_PERSISTENCE_FAILED"));
            assert_eq!(provider.calls.load(std::sync::atomic::Ordering::SeqCst), 0);
            assert_eq!(session.agent.provider().model_id(), "test-model");
            assert_eq!(
                serde_json::to_value(&store.try_lock().expect("session").entries)
                    .expect("live entries"),
                before,
                "neither later prompt may enter the transcript"
            );
            let reopened = Session::open(&original_path.display().to_string())
                .await
                .expect("reopen last durable fallback");
            assert!(
                reopened
                    .active_failover_provenance_for_current_path()
                    .is_some()
            );
            store.try_lock().expect("session").path = Some(original_path);
            assert!(
                run_print_recovery_fixture(
                    &mut session,
                    PromptInput::Text {
                        text: "a repaired path cannot clear uncertainty".to_string(),
                        keyword_scan_source: None,
                    },
                )
                .await
                .is_err()
            );
            assert_eq!(provider.calls.load(std::sync::atomic::Ordering::SeqCst), 0);
        });
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn print_logical_turn_ends_after_retry_success_abort_or_restore_failure() {
        run_cli_workdir_test(async {
            for transport_error in [false, true] {
                for outcome in ["success", "abort", "restore_failure"] {
                    let provider = Arc::new(PrintRecoveryProvider {
                        calls: std::sync::atomic::AtomicUsize::new(0),
                        prompts: StdMutex::new(Vec::new()),
                        input_tokens: 0,
                        transport_error,
                        transport_kind: None,
                    });
                    let temp = tempfile::tempdir().expect("print lifecycle root");
                    let poison = temp.path().join("retry-save-directory");
                    fs::create_dir(&poison).expect("directory cannot be a session file");
                    let mut stored = Session::create_with_dir(Some(temp.path().to_path_buf()));
                    stored.path = Some(temp.path().join("session.jsonl"));
                    stored.save().await.expect("initial session save");
                    let mut session = print_recovery_session_with_store(&provider, stored, true);
                    let store = Arc::clone(&session.session);
                    let events = Arc::new(StdMutex::new(Vec::new()));
                    let (abort, signal) = AbortHandle::new();
                    let make_handler = || {
                        let events = Arc::clone(&events);
                        let store = Arc::clone(&store);
                        let abort = abort.clone();
                        let poison = poison.clone();
                        move |event: AgentEvent| {
                            if matches!(event, AgentEvent::AutoRetryStart { .. }) {
                                if outcome == "abort" {
                                    abort.abort();
                                } else if outcome == "restore_failure" {
                                    store.try_lock().expect("retry boundary is unlocked").path =
                                        Some(poison.clone());
                                }
                            }
                            events.lock().expect("record print event").push(event);
                        }
                    };
                    let config = Config {
                        retry: Some(pi::config::RetrySettings {
                            enabled: Some(true),
                            max_retries: Some(1),
                            base_delay_ms: Some(1),
                            max_delay_ms: Some(1),
                            ..pi::config::RetrySettings::default()
                        }),
                        ..Config::default()
                    };
                    let result = run_print_prompt_with_retry(
                        &mut session,
                        &config,
                        &signal,
                        &make_handler,
                        true,
                        1,
                        true,
                        &Arc::new(StdMutex::new(PrintTextStreamState::default())),
                        PromptInput::Text {
                            text: "original prompt".to_string(),
                            keyword_scan_source: None,
                        },
                        None,
                        &mut PrintFailoverState::default(),
                    )
                    .await;
                    let expected_error = result.as_ref().err().map(ToString::to_string);
                    assert_eq!(result.is_ok(), outcome == "success");
                    assert_eq!(
                        provider.calls.load(std::sync::atomic::Ordering::SeqCst),
                        if outcome == "success" { 2 } else { 1 },
                        "cancelled or unpersisted recovery must not call the provider"
                    );
                    let events = events.lock().expect("captured print events");
                    let lifecycle: Vec<&str> = events
                        .iter()
                        .filter_map(|event| match event {
                            AgentEvent::AgentStart { .. } => Some("agent_start"),
                            AgentEvent::AutoRetryStart { .. } => Some("auto_retry_start"),
                            AgentEvent::AutoRetryEnd { .. } => Some("auto_retry_end"),
                            AgentEvent::AgentEnd { .. } => Some("agent_end"),
                            _ => None,
                        })
                        .collect();
                    assert_eq!(
                        lifecycle,
                        [
                            "agent_start",
                            "auto_retry_start",
                            "auto_retry_end",
                            "agent_end",
                        ],
                        "{outcome}, transport_error={transport_error}"
                    );
                    let Some(AgentEvent::AgentEnd {
                        messages, error, ..
                    }) = events.last()
                    else {
                        panic!("the logical end must be the final callback");
                    };
                    assert_eq!(
                        error, &expected_error,
                        "terminal error must describe the outcome"
                    );
                    assert_eq!(
                        messages
                            .iter()
                            .filter(|message| matches!(message, pi::model::Message::User(_)))
                            .count(),
                        1,
                        "the terminal retains the original input without replaying it"
                    );
                    let errors = messages
                        .iter()
                        .filter(|message| matches!(message, pi::model::Message::Assistant(message)
                            if matches!(message.stop_reason, StopReason::Error | StopReason::Aborted)))
                        .count();
                    assert_eq!(
                        errors,
                        usize::from(outcome != "success"),
                        "failed tails disappear only after a successful durable rewind"
                    );
                    if outcome == "abort" {
                        assert!(matches!(
                            result.unwrap_err().downcast_ref::<pi::error::Error>(),
                            Some(pi::error::Error::Aborted)
                        ));
                    } else if outcome == "restore_failure" {
                        assert!(
                            expected_error.unwrap().contains("retry restoration"),
                            "the final frame must report the save failure, not stale provider error"
                        );
                    }
                }
            }
        });
    }

    #[test]
    fn print_background_wake_retries_without_duplicating_the_completion_notice() {
        run_cli_workdir_test(async {
            let provider = Arc::new(PrintRecoveryProvider {
                calls: std::sync::atomic::AtomicUsize::new(0),
                prompts: StdMutex::new(Vec::new()),
                input_tokens: 0,
                transport_error: true,
                transport_kind: None,
            });
            let mut session = print_recovery_session(&provider);
            let owner = {
                let cx = pi::agent_cx::AgentCx::for_request();
                session
                    .session
                    .lock(cx.cx())
                    .await
                    .unwrap()
                    .header
                    .id
                    .clone()
            };
            let notice = "background completion survives a provider retry";
            pi::jobs::push_completion_notice(&owner, notice).unwrap();
            assert!(session.stage_pending_job_follow_up().await);
            assert!(!pi::jobs::has_pending_work(&owner).unwrap());
            let result = run_print_recovery_fixture(
                &mut session,
                PromptInput::JobFollowUp {
                    remaining_time: None,
                },
            )
            .await
            .expect("recover the failed completion turn");
            assert_eq!(result.stop_reason, StopReason::Stop);
            assert_eq!(provider.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
            assert!(!session.stage_pending_job_follow_up().await);
            let cx = pi::agent_cx::AgentCx::for_request();
            let stored = session.session.lock(cx.cx()).await.unwrap();
            assert_eq!(
                stored
                    .to_messages_for_current_path()
                    .iter()
                    .filter(|message| matches!(message,
                        pi::model::Message::User(pi::model::UserMessage {
                            content: pi::model::UserContent::Text(text), ..
                        }) if text == notice))
                    .count(),
                1,
                "retry must reuse the durable generated input"
            );
        });
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn print_recovery_preserves_hook_prompt_without_leaking_into_the_next_turn() {
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        runtime.block_on(Box::pin(async {
            for transport_error in [false, true] {
                for with_image in [false, true] {
                    for override_prompt in [Some("hook-system"), Some(""), None] {
                        let provider = Arc::new(PrintRecoveryProvider {
                            calls: std::sync::atomic::AtomicUsize::new(0),
                            prompts: StdMutex::new(Vec::new()),
                            input_tokens: 0,
                            transport_error,
                            transport_kind: None,
                        });
                        let mut session = print_recovery_session(&provider);
                        let root = tempfile::tempdir().expect("extension tempdir");
                        let path = root.path().join("turn-prompt.native.json");
                        let mut response = json!({"messages": [{
                            "customType": "print-prompt-hook", "content": "hook ran once",
                            "display": false
                        }]});
                        if let Some(prompt) = override_prompt {
                            response["systemPrompt"] = json!(prompt);
                        }
                        let descriptor = json!({
                            "id": "print-prompt-hook", "name": "print-prompt-hook",
                            "version": "1.0.0", "apiVersion": pi::extensions::PROTOCOL_VERSION,
                            "eventHooks": ["before_agent_start"],
                            "eventResponses": {"before_agent_start": response}
                        });
                        fs::write(&path, serde_json::to_vec(&descriptor).expect("encode extension"))
                            .expect("write extension");
                        let manager = pi::extensions::ExtensionManager::new();
                        manager.set_native_runtime(
                            NativeRustExtensionRuntimeHandle::start()
                                .await
                                .expect("native runtime"),
                        );
                        manager
                            .load_native_extensions(vec![
                                pi::extensions::NativeRustExtensionLoadSpec::from_entry_path(&path)
                                    .expect("native extension spec"),
                            ])
                            .await
                            .expect("load extension");
                        session.extensions = Some(pi::extensions::ExtensionRegion::new(manager));
                        let input = if with_image {
                            PromptInput::Content {
                                content: vec![
                                    ContentBlock::Text(pi::model::TextContent::new("first turn")),
                                    ContentBlock::Image(pi::model::ImageContent {
                                        data: "aGVsbG8=".to_string(),
                                        mime_type: "image/png".to_string(),
                                    }),
                                ],
                                keyword_scan_source: None,
                            }
                        } else {
                            PromptInput::Text {
                                text: "first turn".to_string(),
                                keyword_scan_source: None,
                            }
                        };
                        let result = run_print_recovery_fixture(&mut session, input)
                            .await
                            .expect("recovered turn");
                        assert_eq!(result.stop_reason, StopReason::Stop);
                        let expected = Some(override_prompt.unwrap_or("ordinary-system").to_string());
                        assert_eq!(
                            *provider.prompts.lock().expect("recorded prompts"),
                            vec![expected.clone(), expected],
                            "transport_error={transport_error}, image={with_image}, override={override_prompt:?}"
                        );
                        assert_eq!(session.agent.system_prompt(), Some("ordinary-system"));
                        let cx = pi::agent_cx::AgentCx::for_request();
                        let hook_count = session
                            .session
                            .lock(cx.cx())
                            .await
                            .expect("session lock")
                            .to_messages_for_current_path()
                            .into_iter()
                            .filter(|message| matches!(
                                message, pi::model::Message::Custom(custom)
                                    if custom.custom_type == "print-prompt-hook"
                            ))
                            .count();
                        assert_eq!(hook_count, 1, "recovery must not replay start hooks");
                        let _extension = session.extensions.take();
                        run_print_recovery_fixture(
                            &mut session,
                            PromptInput::Text {
                                text: "next turn".to_string(),
                                keyword_scan_source: None,
                            },
                        )
                        .await
                        .expect("next turn");
                        assert_eq!(
                            provider.prompts.lock().expect("next prompt").last(),
                            Some(&Some("ordinary-system".to_string()))
                        );
                        assert_eq!(session.agent.system_prompt(), Some("ordinary-system"));
                    }
                }
            }
        }));
    }

    #[test]
    fn print_recovery_uses_live_model_capacity_for_silent_overflow() {
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .expect("runtime build");
        runtime.block_on(Box::pin(async {
            for (capacity, tokens, expected_calls) in [
                (Some(8_192), 8_193, 1),
                (Some(8_192), 8_192, 2),
                (Some(0), 8_193, 2),
                (None, 8_193, 2),
            ] {
                let provider = Arc::new(PrintRecoveryProvider {
                    calls: std::sync::atomic::AtomicUsize::new(0),
                    prompts: StdMutex::new(Vec::new()),
                    input_tokens: tokens,
                    transport_error: false,
                    transport_kind: None,
                });
                let mut session = print_recovery_session(&provider);
                let root = tempfile::tempdir().expect("auth tempdir");
                if let Some(capacity) = capacity {
                    let auth = AuthStorage::empty_at(root.path().join("auth.json"));
                    let mut registry = ModelRegistry::load(&auth, None);
                    let mut entry = pi::models::ad_hoc_model_entry("openai", "test-model")
                        .expect("model entry");
                    entry.model.provider = "print-recovery".to_string();
                    entry.model.context_window = capacity;
                    entry.api_key = Some("fixture-key".to_string());
                    registry.merge_entries(vec![entry]);
                    session.set_model_registry(registry);
                }
                let result = run_print_recovery_fixture(
                    &mut session,
                    PromptInput::Text {
                        text: "hello".to_string(),
                        keyword_scan_source: None,
                    },
                )
                .await
                .expect("classified turn");
                assert_eq!(
                    provider.calls.load(std::sync::atomic::Ordering::SeqCst),
                    expected_calls,
                    "capacity={capacity:?}, input tokens={tokens}"
                );
                assert_eq!(
                    result.stop_reason,
                    if expected_calls == 1 {
                        StopReason::Error
                    } else {
                        StopReason::Stop
                    }
                );
            }
        }));
    }

    struct PersistencePoisonProvider {
        session: Arc<Mutex<Session>>,
        poison_path: PathBuf,
        tool_call_emissions: std::sync::atomic::AtomicUsize,
        stream_calls: std::sync::atomic::AtomicUsize,
        write_path: String,
    }

    #[async_trait::async_trait]
    #[allow(clippy::unnecessary_literal_bound)]
    impl pi::provider::Provider for PersistencePoisonProvider {
        fn name(&self) -> &str {
            "persist-poison"
        }
        fn api(&self) -> &str {
            "test-api"
        }
        fn model_id(&self) -> &str {
            "test-model"
        }
        async fn stream(
            &self,
            context: &pi::provider::Context<'_>,
            _options: &pi::provider::StreamOptions,
        ) -> pi::error::Result<
            std::pin::Pin<
                Box<dyn futures::Stream<Item = pi::error::Result<pi::model::StreamEvent>> + Send>,
            >,
        > {
            use std::sync::atomic::Ordering;
            self.stream_calls.fetch_add(1, Ordering::SeqCst);
            let have_tool_result = context.messages.iter().any(|message| {
                matches!(
                    message,
                    pi::model::Message::ToolResult(result) if result.tool_call_id == "step1"
                )
            });
            if !have_tool_result {
                self.tool_call_emissions.fetch_add(1, Ordering::SeqCst);
                let message = AssistantMessage {
                    content: vec![ContentBlock::ToolCall(pi::model::ToolCall {
                        id: "step1".to_string(),
                        name: "write".to_string(),
                        arguments: json!({ "path": self.write_path, "content": "hello" }),
                        thought_signature: None,
                    })],
                    api: self.api().to_string(),
                    provider: self.name().to_string(),
                    model: self.model_id().to_string(),
                    usage: pi::model::Usage::default(),
                    stop_reason: StopReason::ToolUse,
                    stop_details: None,
                    error_message: None,
                    timestamp: 0,
                };
                let partial = AssistantMessage {
                    content: Vec::new(),
                    api: message.api.clone(),
                    provider: message.provider.clone(),
                    model: message.model.clone(),
                    usage: pi::model::Usage::default(),
                    stop_reason: StopReason::Stop,
                    stop_details: None,
                    error_message: None,
                    timestamp: 0,
                };
                return Ok(Box::pin(futures::stream::iter(vec![
                    Ok(pi::model::StreamEvent::Start { partial }),
                    Ok(pi::model::StreamEvent::Done {
                        reason: message.stop_reason,
                        message,
                    }),
                ])));
            }

            let cx = asupersync::Cx::for_request();
            if let Ok(mut guard) = self.session.lock(&cx).await {
                guard.path = Some(self.poison_path.clone());
            }
            Err(pi::error::Error::api(
                "provider connection reset after tool result",
            ))
        }
    }

    /// bd-8188r: `run_print_prompt_with_retry` must not re-enter the provider
    /// after a typed session-persistence failure, even when the wrapped prose
    /// looks like a transient connection reset.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn run_print_prompt_with_retry_rejects_session_persistence_after_tool() {
        use std::sync::atomic::Ordering;

        let runtime = RuntimeBuilder::new()
            .blocking_threads(1, 8)
            .build()
            .expect("runtime build");
        runtime.block_on(async move {
            let temp = tempfile::Builder::new()
                .prefix("pi-print-persist-")
                .tempdir_in("/tmp")
                .unwrap_or_else(|_| tempfile::tempdir().expect("tempdir"));
            let cwd = temp.path().to_path_buf();
            let poison = cwd.join("connection reset while saving");
            std::fs::create_dir(&poison).expect("poison directory");
            let write_path = cwd.join("out.txt");

            let mut stored = Session::create_with_dir(Some(cwd.clone()));
            stored.path = Some(cwd.join("session.jsonl"));
            stored.save().await.expect("pin session path");
            let session_store = Arc::new(Mutex::new(stored));
            let provider = Arc::new(PersistencePoisonProvider {
                session: Arc::clone(&session_store),
                poison_path: poison,
                tool_call_emissions: std::sync::atomic::AtomicUsize::new(0),
                stream_calls: std::sync::atomic::AtomicUsize::new(0),
                write_path: write_path.to_string_lossy().into_owned(),
            });
            let agent = Agent::new(
                Arc::clone(&provider) as Arc<dyn pi::provider::Provider>,
                ToolRegistry::new(&["write"], &cwd, None),
                AgentConfig {
                    max_tool_iterations: 8,
                    stream_options: pi::provider::StreamOptions {
                        api_key: Some("test-key".to_string()),
                        ..pi::provider::StreamOptions::default()
                    },
                    ..AgentConfig::default()
                },
            );
            let mut agent_session = AgentSession::new(
                agent,
                Arc::clone(&session_store),
                true,
                ResolvedCompactionSettings::default(),
            );
            let config = Config {
                retry: Some(pi::config::RetrySettings {
                    enabled: Some(true),
                    max_retries: Some(3),
                    base_delay_ms: Some(0),
                    max_delay_ms: Some(0),
                    ..pi::config::RetrySettings::default()
                }),
                ..Config::default()
            };
            let (_abort_handle, abort_signal) = AbortHandle::new();
            let text_stream_state = Arc::new(StdMutex::new(PrintTextStreamState::default()));
            let events = Arc::new(StdMutex::new(Vec::new()));
            let make_handler = || {
                let events = Arc::clone(&events);
                move |event| events.lock().expect("record persistence event").push(event)
            };
            let error = run_print_prompt_with_retry(
                &mut agent_session,
                &config,
                &abort_signal,
                &make_handler,
                true,
                3,
                true,
                &text_stream_state,
                PromptInput::Text {
                    text: "please write the file".to_string(),
                    keyword_scan_source: None,
                },
                None,
                &mut PrintFailoverState::default(),
            )
            .await
            .expect_err("typed persistence failure must remain terminal");
            let message = error.to_string();
            assert!(
                message.contains(pi::error::Error::SESSION_PERSISTENCE_PREFIX),
                "must keep the typed persistence marker: {message}"
            );
            assert!(
                message.contains("connection reset"),
                "must retain the transient-looking wrapped prose: {message}"
            );
            assert_eq!(
                provider.tool_call_emissions.load(Ordering::SeqCst),
                1,
                "write tool must be requested once"
            );
            assert_eq!(
                provider.stream_calls.load(Ordering::SeqCst),
                2,
                "removing the Err-arm veto would issue a third provider call"
            );
            assert!(
                write_path.is_file(),
                "the write tool must have executed before persistence failed"
            );
            let events = events.lock().expect("persistence events");
            assert_eq!(
                events
                    .iter()
                    .filter(|event| matches!(event, AgentEvent::AgentEnd { .. }))
                    .count(),
                1,
                "native termination is held until the persistence result"
            );
            let Some(AgentEvent::AgentEnd {
                messages, error, ..
            }) = events.last()
            else {
                panic!("the terminal frame follows the failed save");
            };
            assert_eq!(error.as_deref(), Some(message.as_str()));
            assert_eq!(
                messages
                    .iter()
                    .filter(
                        |message| matches!(message, pi::model::Message::ToolResult(result)
                        if result.tool_call_id == "step1")
                    )
                    .count(),
                1,
                "the terminal must retain completed tool effects despite the failed save"
            );
        });
    }

    /// bd-8188r: an Ok(Error) assistant whose flattened message carries the
    /// persistence marker must not walk retry or failover even if the prose
    /// looks like a transient 500/connection reset.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn run_print_prompt_with_retry_rejects_ok_error_persistence_marker() {
        struct MarkerProvider {
            stream_calls: std::sync::atomic::AtomicUsize,
        }

        #[async_trait::async_trait]
        #[allow(clippy::unnecessary_literal_bound)]
        impl pi::provider::Provider for MarkerProvider {
            fn name(&self) -> &str {
                "persist-marker"
            }
            fn api(&self) -> &str {
                "test-api"
            }
            fn model_id(&self) -> &str {
                "test-model"
            }
            async fn stream(
                &self,
                _context: &pi::provider::Context<'_>,
                _options: &pi::provider::StreamOptions,
            ) -> pi::error::Result<
                std::pin::Pin<
                    Box<
                        dyn futures::Stream<Item = pi::error::Result<pi::model::StreamEvent>>
                            + Send,
                    >,
                >,
            > {
                use std::sync::atomic::Ordering;
                self.stream_calls.fetch_add(1, Ordering::SeqCst);
                let message = AssistantMessage {
                    content: Vec::new(),
                    api: self.api().to_string(),
                    provider: self.name().to_string(),
                    model: self.model_id().to_string(),
                    usage: pi::model::Usage::default(),
                    stop_reason: StopReason::Error,
                    stop_details: None,
                    error_message: Some(format!(
                        "{}connection reset while saving",
                        pi::error::Error::SESSION_PERSISTENCE_PREFIX
                    )),
                    timestamp: 0,
                };
                let partial = AssistantMessage {
                    content: Vec::new(),
                    api: message.api.clone(),
                    provider: message.provider.clone(),
                    model: message.model.clone(),
                    usage: pi::model::Usage::default(),
                    stop_reason: StopReason::Stop,
                    stop_details: None,
                    error_message: None,
                    timestamp: 0,
                };
                Ok(Box::pin(futures::stream::iter(vec![
                    Ok(pi::model::StreamEvent::Start { partial }),
                    Ok(pi::model::StreamEvent::Done {
                        reason: message.stop_reason,
                        message,
                    }),
                ])))
            }
        }

        use std::sync::atomic::Ordering;
        let runtime = RuntimeBuilder::new()
            .blocking_threads(1, 8)
            .build()
            .expect("runtime build");
        runtime.block_on(async move {
            let provider = Arc::new(MarkerProvider {
                stream_calls: std::sync::atomic::AtomicUsize::new(0),
            });
            let agent = Agent::new(
                Arc::clone(&provider) as Arc<dyn pi::provider::Provider>,
                ToolRegistry::new(&[], Path::new("."), None),
                AgentConfig::default(),
            );
            let session_store = Arc::new(Mutex::new(Session::in_memory()));
            let mut agent_session = AgentSession::new(
                agent,
                session_store,
                false,
                ResolvedCompactionSettings::default(),
            );
            let config = Config {
                retry: Some(pi::config::RetrySettings {
                    enabled: Some(true),
                    max_retries: Some(3),
                    base_delay_ms: Some(0),
                    max_delay_ms: Some(0),
                    ..pi::config::RetrySettings::default()
                }),
                ..Config::default()
            };
            let (_abort_handle, abort_signal) = AbortHandle::new();
            let text_stream_state = Arc::new(StdMutex::new(PrintTextStreamState::default()));
            let message = run_print_prompt_with_retry(
                &mut agent_session,
                &config,
                &abort_signal,
                &|| |_| {},
                true,
                3,
                true,
                &text_stream_state,
                PromptInput::Text {
                    text: "hello".to_string(),
                    keyword_scan_source: None,
                },
                None,
                &mut PrintFailoverState::default(),
            )
            .await
            .expect("Ok(Error) persistence marker returns the original assistant");
            assert_eq!(message.stop_reason, StopReason::Error);
            assert!(
                message
                    .error_message
                    .as_deref()
                    .is_some_and(message_marks_session_persistence)
            );
            assert_eq!(
                provider.stream_calls.load(Ordering::SeqCst),
                1,
                "removing the Ok-arm persistence veto would retry the provider"
            );
        });
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn print_retry_and_failover_persist_restored_candidates() {
        let runtime = RuntimeBuilder::new()
            .blocking_threads(1, 8)
            .build()
            .expect("runtime build");
        runtime.block_on(async move {
            let model_entry = |provider: &str,
                               model_id: &str,
                               api: &str,
                               base_url: &str,
                               key: &str,
                               header_name: &str| {
                ModelEntry {
                    model: pi::provider::Model {
                        id: model_id.to_string(),
                        name: model_id.to_string(),
                        api: api.to_string(),
                        provider: provider.to_string(),
                        base_url: base_url.to_string(),
                        reasoning: false,
                        input: vec![InputType::Text],
                        cost: pi::provider::ModelCost {
                            audio: None,
                            input: 0.0,
                            output: 0.0,
                            cache_read: 0.0,
                            cache_write: 0.0,
                        },
                        context_window: 8_192,
                        max_tokens: 1_024,
                        headers: std::collections::HashMap::new(),
                    },
                    api_key: Some(key.to_string()),
                    headers: std::collections::HashMap::from([(
                        header_name.to_string(),
                        "true".to_string(),
                    )]),
                    auth_header: true,
                    compat: None,
                    oauth_config: None,
                }
            };
            let mut primary = model_entry(
                "openai",
                "primary-model",
                "openai-completions",
                "https://api.openai.com/v1",
                "primary-key",
                "x-primary",
            );
            primary.model.reasoning = true;
            primary.model.input = vec![InputType::Text, InputType::Image];
            primary.model.context_window = 16_384;
            primary.model.max_tokens = 1_536;
            let mut fallback = model_entry(
                "anthropic",
                "fallback-model",
                "anthropic",
                "https://api.anthropic.com",
                "fallback-key",
                "x-fallback",
            );
            fallback.model.context_window = 4_096;
            fallback.model.max_tokens = 2_048;
            fallback.compat = Some(pi::models::CompatConfig {
                tool_call_dialect: Some(pi::dialects::Dialect::Xmlish),
                ..Default::default()
            });
            let provider = providers::create_provider(&primary, None).expect("primary provider");
            let tools = ToolRegistry::new(&[], Path::new("."), None);
            let mut agent = Agent::new(provider, tools, AgentConfig::default());
            agent.stream_options_mut().api_key = Some("primary-key".to_string());
            agent
                .stream_options_mut()
                .headers
                .clone_from(&primary.headers);
            agent.stream_options_mut().max_tokens = Some(primary.model.max_tokens);
            agent.stream_options_mut().thinking_level = Some(pi::model::ThinkingLevel::High);
            agent.set_model_accepts_images(true);

            let session_temp = tempfile::tempdir().expect("session tempdir");
            let mut stored = Session::create_with_dir(Some(session_temp.path().join("sessions")));
            stored.append_message(pi::session::SessionMessage::User {
                content: pi::model::UserContent::Text("hello".to_string()),
                timestamp: Some(0),
            });
            stored.append_message(pi::session::SessionMessage::Assistant {
                message: AssistantMessage {
                    content: Vec::new(),
                    api: "openai-completions".to_string(),
                    provider: "openai".to_string(),
                    model: "primary-model".to_string(),
                    usage: pi::model::Usage::default(),
                    stop_reason: StopReason::Error,
                    stop_details: None,
                    error_message: Some("server error".to_string()),
                    timestamp: 0,
                },
            });
            stored.save().await.expect("persist failed assistant tail");
            let persisted_path = stored.path.clone().expect("session path");
            let initial_messages = stored.to_messages_for_current_path();
            let session_store = Arc::new(Mutex::new(stored));
            let mut agent_session = AgentSession::new(
                agent,
                Arc::clone(&session_store),
                true,
                ResolvedCompactionSettings::default(),
            );
            agent_session.agent.replace_messages(initial_messages);

            restore_print_retry_tail(&mut agent_session, true)
                .await
                .expect("durable same-provider restoration");
            {
                let cx = pi::agent_cx::AgentCx::for_request();
                let inner = OwnedMutexGuard::lock(Arc::clone(&session_store), &cx)
                    .await
                    .expect("restored Session lock");
                assert_eq!(
                    serde_json::to_value(agent_session.agent.messages())
                        .expect("serialize Agent messages"),
                    serde_json::to_value(inner.to_messages_for_current_path())
                        .expect("serialize Session messages")
                );
                assert!(
                    inner
                        .entries_for_current_path()
                        .iter()
                        .all(|entry| !matches!(
                            entry,
                            pi::session::SessionEntry::Message(message)
                                if matches!(
                                    &message.message,
                                    pi::session::SessionMessage::Assistant { message }
                                        if message.stop_reason == StopReason::Error
                                )
                        ))
                );
            }
            let reopened = Session::open(persisted_path.to_string_lossy().as_ref())
                .await
                .expect("reopen restored Session");
            assert!(
                reopened
                    .entries_for_current_path()
                    .iter()
                    .all(|entry| !matches!(
                        entry,
                        pi::session::SessionEntry::Message(message)
                            if matches!(
                                &message.message,
                                pi::session::SessionMessage::Assistant { message }
                                    if message.stop_reason == StopReason::Error
                            )
                    ))
            );

            let mut config = Config::default();
            config.retry = Some(pi::config::RetrySettings {
                fallback_chains: Some(std::collections::HashMap::from([(
                    "default".to_string(),
                    vec!["anthropic/fallback-model".to_string()],
                )])),
                max_failovers_per_turn: Some(1),
                ..Default::default()
            });
            let auth_temp = tempfile::tempdir().expect("auth tempdir");
            let auth = AuthStorage::load(auth_temp.path().join("auth.json")).expect("auth load");
            let available_models = vec![fallback];
            let failover_ctx = Some(FailoverResolution {
                available_models: &available_models,
                auth: &auth,
                cli_api_key: None,
            });
            let mut failover_state = PrintFailoverState::new(&config);
            let no_tail = try_print_failover(
                &mut agent_session,
                &config,
                failover_ctx,
                &mut failover_state,
                Some("server error"),
                None,
                &RecoveryEventStream::new(|_| {}),
                true,
                None,
                0,
            )
            .await
            .expect_err("known assistant failure requires a restorable tail");
            assert!(no_tail.to_string().contains("no incomplete assistant tail"));
            assert!(failover_state.lifecycle_id().is_none());
            assert_eq!(agent_session.agent.provider().name(), "openai");

            {
                let cx = pi::agent_cx::AgentCx::for_request();
                let mut inner = OwnedMutexGuard::lock(Arc::clone(&session_store), &cx)
                    .await
                    .expect("seed second failed tail");
                inner.append_message(pi::session::SessionMessage::Assistant {
                    message: AssistantMessage {
                        content: Vec::new(),
                        api: "openai-completions".to_string(),
                        provider: "openai".to_string(),
                        model: "primary-model".to_string(),
                        usage: pi::model::Usage::default(),
                        stop_reason: StopReason::Error,
                        stop_details: None,
                        error_message: Some("server error".to_string()),
                        timestamp: 0,
                    },
                });
                inner.save().await.expect("persist second failed tail");
                agent_session
                    .agent
                    .replace_messages(inner.to_messages_for_current_path());
            }
            failover_state.set_chain_position(0);
            assert!(
                try_print_failover(
                    &mut agent_session,
                    &config,
                    failover_ctx,
                    &mut failover_state,
                    Some("server error"),
                    None,
                    &RecoveryEventStream::new(|_| {}),
                    true,
                    None,
                    0,
                )
                .await
                .expect("durable print failover")
                .is_some()
            );
            assert_eq!(agent_session.agent.provider().name(), "anthropic");
            assert_eq!(agent_session.agent.provider().model_id(), "fallback-model");
            assert_eq!(
                agent_session.agent.stream_options().api_key.as_deref(),
                Some("fallback-key")
            );
            assert_eq!(
                agent_session
                    .agent
                    .stream_options()
                    .headers
                    .get("x-fallback")
                    .map(String::as_str),
                Some("true")
            );
            assert_eq!(agent_session.agent.stream_options().max_tokens, Some(2_048));
            assert_eq!(
                agent_session.agent.tool_call_dialect(),
                pi::dialects::Dialect::Xmlish
            );
            assert_eq!(
                agent_session.agent.stream_options().thinking_level,
                Some(pi::model::ThinkingLevel::Off)
            );
            assert!(!agent_session.agent.model_accepts_images());
            assert_eq!(
                agent_session.compaction_settings().context_window_tokens,
                4_096
            );
            {
                let cx = pi::agent_cx::AgentCx::for_request();
                let inner = OwnedMutexGuard::lock(Arc::clone(&session_store), &cx)
                    .await
                    .expect("failover Session lock");
                assert_eq!(
                    serde_json::to_value(agent_session.agent.messages())
                        .expect("serialize failover Agent messages"),
                    serde_json::to_value(inner.to_messages_for_current_path())
                        .expect("serialize failover Session messages"),
                    "failover must install the restored transcript in both stores"
                );
                assert_eq!(inner.header.provider.as_deref(), Some("anthropic"));
                assert_eq!(inner.header.model_id.as_deref(), Some("fallback-model"));
                assert_eq!(inner.header.thinking_level.as_deref(), Some("off"));
            }

            let reopened = Session::open(persisted_path.to_string_lossy().as_ref())
                .await
                .expect("reopen failover Session");
            assert!(
                reopened
                    .entries_for_current_path()
                    .iter()
                    .any(|entry| matches!(
                        entry,
                        pi::session::SessionEntry::ModelChange(change)
                            if change.provider == "anthropic"
                                && change.model_id == "fallback-model"
                                && change.role.as_deref() == Some("failover")
                    ))
            );
            assert_eq!(
                reopened
                    .effective_thinking_level_for_current_path()
                    .as_deref(),
                Some("off")
            );
            assert!(
                reopened
                    .entries_for_current_path()
                    .iter()
                    .all(|entry| !matches!(
                        entry,
                        pi::session::SessionEntry::Message(message)
                            if matches!(
                                &message.message,
                                pi::session::SessionMessage::Assistant { message }
                                    if message.stop_reason == StopReason::Error
                            )
                    ))
            );
        });
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn print_failover_policy_keeps_declared_provider_ownership() {
        let runtime = RuntimeBuilder::current_thread().build().expect("runtime");
        runtime.block_on(async {
            let entry = |provider: &str, model_id: &str| {
                let mut entry =
                    pi::models::ad_hoc_model_entry("openrouter", model_id).expect("fixture model");
                entry.model.provider = provider.to_string();
                entry.model.base_url = format!("https://{provider}.example.test/v1");
                entry.api_key = Some("routing-fixture-key".to_string());
                entry
            };
            for (provider, other_provider) in
                [("openrouter", "open-router"), ("open-router", "openrouter")]
            {
                for reverse in [false, true] {
                    for own_policy in [false, true] {
                        let primary = entry(provider, "vendor/shared");
                        let mut other = entry(other_provider, "vendor/shared");
                        other.api_key = None;
                        let fallback = entry("pi268-rescue", "fallback");
                        let mut catalog = vec![primary.clone(), other, fallback.clone()];
                        if reverse {
                            catalog.reverse();
                        }
                        let mut registry = ModelRegistry::default();
                        registry.merge_extension_entries(catalog).expect("catalog");
                        let available_models = vec![primary.clone(), fallback];
                        let runtime_provider =
                            providers::create_provider(&primary, None).expect("provider");
                        let agent = Agent::new(
                            runtime_provider,
                            ToolRegistry::new(&[], Path::new("."), None),
                            AgentConfig::default(),
                        );
                        let mut stored = Session::in_memory();
                        stored.set_model_header(
                            Some(provider.to_string()),
                            Some("vendor/shared".to_string()),
                            None,
                        );
                        let store = Arc::new(Mutex::new(stored));
                        let mut session = AgentSession::new(
                            agent,
                            Arc::clone(&store),
                            false,
                            ResolvedCompactionSettings::default(),
                        );
                        session.set_model_registry(registry);
                        let policy_provider = if own_policy { provider } else { other_provider };
                        let config = Config {
                            retry: Some(pi::config::RetrySettings {
                                fallback_chains: Some(std::collections::HashMap::from([(
                                    format!(" {policy_provider} / VENDOR/SHARED "),
                                    vec!["pi268-rescue/fallback".to_string()],
                                )])),
                                ..Default::default()
                            }),
                            ..Config::default()
                        };
                        let auth = AuthStorage::empty_at(PathBuf::from("pi268-policy-auth.json"));
                        let mut state = PrintFailoverState::new(&config);
                        let result = try_print_failover(
                            &mut session,
                            &config,
                            Some(FailoverResolution {
                                available_models: &available_models,
                                auth: &auth,
                                cli_api_key: None,
                            }),
                            &mut state,
                            Some("503 service unavailable"),
                            None,
                            &RecoveryEventStream::new(|_| {}),
                            false,
                            None,
                            0,
                        )
                        .await
                        .expect("resolve policy");
                        assert_eq!(result.is_some(), own_policy);
                        let expected = if own_policy { "pi268-rescue" } else { provider };
                        assert_eq!(session.agent.provider().name(), expected);
                        let cx = pi::agent_cx::AgentCx::for_request();
                        let stored = store.lock(cx.cx()).await.expect("stored session");
                        assert_eq!(stored.header.provider.as_deref(), Some(expected));
                        assert_eq!(state.primary().is_some(), own_policy);
                        if !own_policy {
                            assert!(stored.entries.is_empty());
                            assert_eq!(state.chain_position(), 0);
                        }
                    }
                }
            }
        });
    }

    /// bd-oqo03.1: the print chain walk is bounded by the chain, not by the
    /// per-turn cap, and entries that cannot be a swap (the current model, a
    /// duplicate of an earlier entry, an entry without a configured credential)
    /// are skipped without consuming anything. With a cap of one, a chain that
    /// names the current model first, or a keyless entry then a duplicate,
    /// still reaches the valid fallback; a second walk from the advanced cursor
    /// finds nothing more.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn print_failover_walk_skips_current_keyless_and_duplicate_entries() {
        let runtime = RuntimeBuilder::new()
            .blocking_threads(1, 8)
            .build()
            .expect("runtime build");
        let handle = runtime.handle();
        runtime.block_on(async move {
            let model_entry =
                |provider: &str, model_id: &str, api: &str, key: Option<&str>| ModelEntry {
                    model: pi::provider::Model {
                        id: model_id.to_string(),
                        name: model_id.to_string(),
                        api: api.to_string(),
                        provider: provider.to_string(),
                        base_url: if provider == "openai" {
                            "https://api.openai.com/v1".to_string()
                        } else {
                            "https://api.anthropic.com".to_string()
                        },
                        reasoning: false,
                        input: vec![InputType::Text],
                        cost: pi::provider::ModelCost {
                            audio: None,
                            input: 0.0,
                            output: 0.0,
                            cache_read: 0.0,
                            cache_write: 0.0,
                        },
                        context_window: 8_192,
                        max_tokens: 1_024,
                        headers: std::collections::HashMap::new(),
                    },
                    api_key: key.map(str::to_string),
                    headers: std::collections::HashMap::new(),
                    auth_header: true,
                    compat: None,
                    oauth_config: None,
                };
            let primary = model_entry(
                "openai",
                "primary-model",
                "openai-completions",
                Some("primary-key"),
            );
            let keyless = model_entry("anthropic", "keyless-model", "anthropic", None);
            let fallback = model_entry(
                "anthropic",
                "fallback-model",
                "anthropic",
                Some("fallback-key"),
            );

            let build_session = || {
                let provider =
                    providers::create_provider(&primary, None).expect("primary provider");
                let tools = ToolRegistry::new(&[], Path::new("."), None);
                let mut agent = Agent::new(provider, tools, AgentConfig::default());
                agent.stream_options_mut().api_key = Some("primary-key".to_string());
                let session_temp = tempfile::tempdir().expect("session tempdir");
                let stored = Session::create_with_dir(Some(session_temp.path().join("sessions")));
                let agent_session = AgentSession::new(
                    agent,
                    Arc::new(Mutex::new(stored)),
                    true,
                    ResolvedCompactionSettings::default(),
                );
                (agent_session, session_temp)
            };
            let auth_temp = tempfile::tempdir().expect("auth tempdir");
            let auth = AuthStorage::load(auth_temp.path().join("auth.json")).expect("auth load");
            let available_models = vec![primary.clone(), keyless, fallback];
            let failover_ctx = Some(FailoverResolution {
                available_models: &available_models,
                auth: &auth,
                cli_api_key: None,
            });
            let config_with_chain = |entries: &[&str]| {
                let mut config = Config::default();
                config.retry = Some(pi::config::RetrySettings {
                    fallback_chains: Some(std::collections::HashMap::from([(
                        "default".to_string(),
                        entries.iter().map(|entry| (*entry).to_string()).collect(),
                    )])),
                    max_failovers_per_turn: Some(1),
                    ..Default::default()
                });
                config
            };

            // Cap one, current model first: the current entry is skipped, not
            // swapped to itself, and the valid fallback is installed.
            let (mut session, _keep) = build_session();
            let config = config_with_chain(&["openai/primary-model", "anthropic/fallback-model"]);
            let mut failover_state = PrintFailoverState::new(&config);
            let swapped = try_print_failover(
                &mut session,
                &config,
                failover_ctx,
                &mut failover_state,
                Some("server error"),
                None,
                &RecoveryEventStream::new(|_| {}),
                false,
                None,
                0,
            )
            .await
            .expect("walk past the current entry");
            assert_eq!(
                swapped,
                Some(("anthropic".to_string(), "fallback-model".to_string())),
                "the current model must not consume the walk"
            );
            assert_eq!(failover_state.chain_position(), 2);
            // bd-gm481.1: the swap records what to come back to.
            assert_eq!(
                failover_state
                    .primary()
                    .as_ref()
                    .map(|p| (p.provider.as_str(), p.model_id.as_str())),
                Some(("openai", "primary-model")),
                "the model the chain started from is the one to restore"
            );
            assert_eq!(
                failover_state.active().cloned(),
                Some(("anthropic".to_string(), "fallback-model".to_string()))
            );
            assert_eq!(session.agent.provider().name(), "anthropic");
            assert_eq!(session.agent.provider().model_id(), "fallback-model");

            // Keyless entry, then a duplicate of it, then the valid fallback:
            // neither the credential refusal nor the duplicate consumes the
            // walk, and a second walk from the advanced cursor finds nothing.
            let (mut session, _keep) = build_session();
            let config = config_with_chain(&[
                "anthropic/keyless-model",
                "anthropic/keyless-model",
                "anthropic/fallback-model",
                "anthropic/fallback-model",
            ]);
            let mut failover_state = PrintFailoverState::new(&config);
            let swapped = try_print_failover(
                &mut session,
                &config,
                failover_ctx,
                &mut failover_state,
                Some("server error"),
                None,
                &RecoveryEventStream::new(|_| {}),
                false,
                None,
                0,
            )
            .await
            .expect("walk past keyless and duplicate entries");
            assert_eq!(
                swapped,
                Some(("anthropic".to_string(), "fallback-model".to_string()))
            );
            assert_eq!(failover_state.chain_position(), 3);
            let lifecycle_id = failover_state.lifecycle_id().map(str::to_string);
            let again = try_print_failover(
                &mut session,
                &config,
                failover_ctx,
                &mut failover_state,
                Some("server error"),
                None,
                &RecoveryEventStream::new(|_| {}),
                false,
                None,
                0,
            )
            .await
            .expect("second walk");
            assert_eq!(again, None, "the trailing duplicate is not a new swap");
            assert_eq!(failover_state.lifecycle_id(), lifecycle_id.as_deref());
            // bd-gr6fk: an exhausted walk records nothing, so the cursor stays
            // where the last COMMITTED swap left it. This assertion previously
            // read 4 — print advanced the cursor past every rejected entry,
            // which made a transient rejection (a credential that arrives
            // later) permanent for the life of the process. RPC and the SDK
            // never did that; this is print joining them, and the changed
            // number is the behaviour change, not a loosened assertion.
            assert_eq!(
                failover_state.chain_position(),
                3,
                "an exhausted walk must not advance the cursor past entries it \
                 only rejected transiently"
            );

            // bd-gm481.1: the restoration REFUSALS, which the e2e pair cannot
            // reach — it can only observe the two outcomes, restored and not.
            // Each of these leaves the fallback installed, which is the safe
            // direction: a session on a working fallback beats one wrongly
            // moved off it.
            let (mut clean, _keep) = build_session();
            let config = config_with_chain(&["anthropic/fallback-model"]);

            // Nothing installed: there is nothing to come back from.
            let mut empty = PrintFailoverState::new(&config);
            assert!(
                !maybe_restore_print_primary(&mut clean, &mut empty, failover_ctx, false)
                    .await
                    .expect("no restoration needed"),
                "a session that never failed over must not be touched"
            );
            assert_eq!(clean.agent.provider().model_id(), "primary-model");

            // Cooldown still holding: the primary just told us it was unwell.
            let (mut swapped, _keep) = build_session();
            let mut holding = PrintFailoverState::with_cooldown_secs(600);
            assert!(
                try_print_failover(
                    &mut swapped,
                    &config,
                    failover_ctx,
                    &mut holding,
                    Some("server error"),
                    None,
                    &RecoveryEventStream::new(|_| {}),
                    false,
                    None,
                    0,
                )
                .await
                .expect("swap for the cooldown case")
                .is_some()
            );
            let holding_aborted = Arc::new(std::sync::atomic::AtomicBool::new(false));
            swapped.park_pending_compaction_for_test(&handle, Some(Arc::clone(&holding_aborted)));
            assert!(
                swapped.has_pending_background_compaction(),
                "compaction must be in flight before refused restoration"
            );
            assert!(
                !maybe_restore_print_primary(&mut swapped, &mut holding, failover_ctx, false)
                    .await
                    .expect("cooldown refusal"),
                "the cooldown must hold the primary back"
            );
            assert_eq!(swapped.agent.provider().model_id(), "fallback-model");
            assert!(
                holding.active().is_some(),
                "a refused restoration keeps the recorded fallback"
            );
            assert!(
                swapped.has_pending_background_compaction(),
                "a refused restoration must keep the in-flight background compaction active"
            );
            assert!(
                !holding_aborted.load(std::sync::atomic::Ordering::SeqCst),
                "compaction task must not be aborted when restoration is refused"
            );

            // The live model is no longer the fallback we recorded: something
            // else moved it, and undoing that is not ours to do.
            let (mut moved, _keep) = build_session();
            let mut elapsed = PrintFailoverState::with_cooldown_secs(0);
            assert!(
                try_print_failover(
                    &mut moved,
                    &config,
                    failover_ctx,
                    &mut elapsed,
                    Some("server error"),
                    None,
                    &RecoveryEventStream::new(|_| {}),
                    false,
                    None,
                    0,
                )
                .await
                .expect("swap for the drift case")
                .is_some()
            );
            // Drift: the recorded fallback is no longer what is installed.
            let recorded_primary = elapsed
                .primary()
                .cloned()
                .expect("the swap above recorded a primary"); // ubs:ignore test assertion
            elapsed.record_swap(
                recorded_primary,
                ("anthropic".to_string(), "some-other-model".to_string()),
                std::time::Instant::now(),
            );
            assert!(
                !maybe_restore_print_primary(&mut moved, &mut elapsed, failover_ctx, false)
                    .await
                    .expect("stale fallback refusal"),
                "a runtime that does not match the recorded fallback must not be swapped"
            );
            assert_eq!(moved.agent.provider().model_id(), "fallback-model");

            // And the control: cooldown elapsed, everything consistent.
            let (mut restorable, _keep) = build_session();
            let mut ready = PrintFailoverState::with_cooldown_secs(0);
            assert!(
                try_print_failover(
                    &mut restorable,
                    &config,
                    failover_ctx,
                    &mut ready,
                    Some("server error"),
                    None,
                    &RecoveryEventStream::new(|_| {}),
                    false,
                    None,
                    0,
                )
                .await
                .expect("swap for the restore case")
                .is_some()
            );
            assert_eq!(restorable.agent.provider().model_id(), "fallback-model");

            // bd-uyqkk: Park an in-flight background compaction while running on the fallback.
            let compaction_aborted = Arc::new(std::sync::atomic::AtomicBool::new(false));
            restorable
                .park_pending_compaction_for_test(&handle, Some(Arc::clone(&compaction_aborted)));
            assert!(
                restorable.has_pending_background_compaction(),
                "compaction must be in flight before restoration"
            );

            assert!(
                maybe_restore_print_primary(&mut restorable, &mut ready, failover_ctx, false)
                    .await
                    .expect("durable primary restoration"),
                "an elapsed cooldown with consistent state restores"
            );
            assert_eq!(restorable.agent.provider().model_id(), "primary-model");
            assert_eq!(
                restorable.agent.stream_options().api_key.as_deref(),
                Some("primary-key"),
                "restoring installs the primary's credential, not the fallback's"
            );
            assert!(ready.primary().is_none() && ready.active().is_none());
            assert_eq!(
                ready.chain_position(),
                0,
                "back on the primary, the chain starts over"
            );
            assert!(
                !restorable.has_pending_background_compaction(),
                "bd-uyqkk: primary restoration must invalidate the in-flight background compaction"
            );
            asupersync::time::sleep(
                asupersync::time::wall_now(),
                std::time::Duration::from_millis(50),
            )
            .await;
            assert!(
                compaction_aborted.load(std::sync::atomic::Ordering::SeqCst),
                "the in-flight compaction task must be aborted on restoration"
            );
        });
    }

    /// bd-gr6fk: an entry skipped because it had no usable credential must be
    /// reconsidered once one appears.
    ///
    /// Print mode used to record the exhausted walk position, which made that
    /// rejection permanent for the life of the process: configure a chain,
    /// start without a key for one of its entries, and print would walk past it
    /// once and never look again — silently shrinking the chain the user
    /// configured. The cursor number is the mechanism; THIS is the consequence,
    /// so this is what the test asserts.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn print_failover_reconsiders_an_entry_whose_credential_arrives_later() {
        let runtime = RuntimeBuilder::new()
            .blocking_threads(1, 8)
            .build()
            .expect("runtime build");
        runtime.block_on(async move {
            let model_entry = |provider: &str, model_id: &str, key: Option<&str>| ModelEntry {
                model: pi::provider::Model {
                    id: model_id.to_string(),
                    name: model_id.to_string(),
                    api: if provider == "openai" {
                        "openai-completions".to_string()
                    } else {
                        "anthropic".to_string()
                    },
                    provider: provider.to_string(),
                    base_url: if provider == "openai" {
                        "https://api.openai.com/v1".to_string()
                    } else {
                        "https://api.anthropic.com".to_string()
                    },
                    reasoning: false,
                    input: vec![InputType::Text],
                    cost: pi::provider::ModelCost {
                        audio: None,
                        input: 0.0,
                        output: 0.0,
                        cache_read: 0.0,
                        cache_write: 0.0,
                    },
                    context_window: 8_192,
                    max_tokens: 1_024,
                    headers: std::collections::HashMap::new(),
                },
                api_key: key.map(str::to_string),
                headers: std::collections::HashMap::new(),
                auth_header: true,
                compat: None,
                oauth_config: None,
            };
            let primary = model_entry("openai", "primary-model", Some("primary-key"));
            let keyless = model_entry("anthropic", "keyless-model", None);

            let provider = providers::create_provider(&primary, None).expect("primary provider");
            let tools = ToolRegistry::new(&[], Path::new("."), None);
            let mut agent = Agent::new(provider, tools, AgentConfig::default());
            agent.stream_options_mut().api_key = Some("primary-key".to_string());
            let session_temp = tempfile::tempdir().expect("session tempdir");
            let stored = Session::create_with_dir(Some(session_temp.path().join("sessions")));
            let mut session = AgentSession::new(
                agent,
                Arc::new(Mutex::new(stored)),
                true,
                ResolvedCompactionSettings::default(),
            );

            let auth_temp = tempfile::tempdir().expect("auth tempdir");
            let auth = AuthStorage::load(auth_temp.path().join("auth.json")).expect("auth load");
            let available_models = vec![primary, keyless];
            let mut config = Config::default();
            config.retry = Some(pi::config::RetrySettings {
                fallback_chains: Some(std::collections::HashMap::from([(
                    "default".to_string(),
                    vec!["anthropic/keyless-model".to_string()],
                )])),
                max_failovers_per_turn: Some(1),
                ..Default::default()
            });
            let mut failover_state = PrintFailoverState::new(&config);

            // No credential anywhere: the only entry is skipped and the walk
            // finds nothing. Failing over into an auth error would be strictly
            // worse than the error that started this.
            let refused = try_print_failover(
                &mut session,
                &config,
                Some(FailoverResolution {
                    available_models: &available_models,
                    auth: &auth,
                    cli_api_key: None,
                }),
                &mut failover_state,
                Some("server error"),
                None,
                &RecoveryEventStream::new(|_| {}),
                false,
                None,
                0,
            )
            .await
            .expect("first walk");
            assert_eq!(refused, None, "an entry with no credential is not usable");
            assert!(failover_state.lifecycle_id().is_none());
            assert_eq!(
                failover_state.chain_position(),
                0,
                "a transient rejection must not advance the cursor"
            );

            // The credential appears. The SAME state, the SAME chain — and the
            // entry must now be reachable.
            let installed = try_print_failover(
                &mut session,
                &config,
                Some(FailoverResolution {
                    available_models: &available_models,
                    auth: &auth,
                    cli_api_key: Some("late-key"),
                }),
                &mut failover_state,
                Some("server error"),
                None,
                &RecoveryEventStream::new(|_| {}),
                false,
                None,
                0,
            )
            .await
            .expect("second walk");
            assert_eq!(
                installed,
                Some(("anthropic".to_string(), "keyless-model".to_string())),
                "an entry rejected only for a missing credential must be \
                 reconsidered once that credential exists (bd-gr6fk)"
            );
            assert_eq!(session.agent.provider().model_id(), "keyless-model");
        });
    }

    /// bd-jk057 and its unfiled sibling: from the SECOND hop of a chain onwards,
    /// print mode resolved everything from the LIVE model, which by then is
    /// itself a fallback. Two things went wrong at once, and this covers both.
    ///
    /// A user asking for High, on a chain `primary -> non-reasoning -> reasoning`
    /// keyed by an exact `provider/model` spec, used to get: hop two never
    /// running at all (the key names the primary, and the live model is no
    /// longer it), and — with a role-keyed chain where hop two DID run — the
    /// level clamped against what hop one allowed, so it ratcheted to Off and
    /// stayed there for the session.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn print_failover_resolves_the_chain_and_the_thinking_level_from_the_primary() {
        let runtime = RuntimeBuilder::new()
            .blocking_threads(1, 8)
            .build()
            .expect("runtime build");
        runtime.block_on(async move {
            let model_entry = |provider: &str, model_id: &str, reasoning: bool| ModelEntry {
                model: pi::provider::Model {
                    id: model_id.to_string(),
                    name: model_id.to_string(),
                    api: if provider == "openai" {
                        "openai-completions".to_string()
                    } else {
                        "anthropic".to_string()
                    },
                    provider: provider.to_string(),
                    base_url: if provider == "openai" {
                        "https://api.openai.com/v1".to_string()
                    } else {
                        "https://api.anthropic.com".to_string()
                    },
                    reasoning,
                    input: vec![InputType::Text],
                    cost: pi::provider::ModelCost {
                        audio: None,
                        input: 0.0,
                        output: 0.0,
                        cache_read: 0.0,
                        cache_write: 0.0,
                    },
                    context_window: 8_192,
                    max_tokens: 1_024,
                    headers: std::collections::HashMap::new(),
                },
                api_key: Some(format!("{model_id}-key")),
                headers: std::collections::HashMap::new(),
                auth_header: true,
                compat: None,
                oauth_config: None,
            };
            // A thinks; B does NOT, so it clamps any level to Off; C thinks
            // again. B is the "worst model the chain touched".
            let primary = model_entry("openai", "primary-model", true);
            let no_reasoning = model_entry("anthropic", "b-no-reasoning", false);
            let reasoning_again = model_entry("anthropic", "c-reasoning", true);

            let provider = providers::create_provider(&primary, None).expect("primary provider");
            let tools = ToolRegistry::new(&[], Path::new("."), None);
            let mut agent = Agent::new(provider, tools, AgentConfig::default());
            agent.stream_options_mut().api_key = Some("primary-model-key".to_string());
            agent.stream_options_mut().thinking_level = Some(ThinkingLevel::High);
            let session_temp = tempfile::tempdir().expect("session tempdir");
            let stored = Session::create_with_dir(Some(session_temp.path().join("sessions")));
            let mut session = AgentSession::new(
                agent,
                Arc::new(Mutex::new(stored)),
                true,
                ResolvedCompactionSettings::default(),
            );

            let auth_temp = tempfile::tempdir().expect("auth tempdir");
            let auth = AuthStorage::load(auth_temp.path().join("auth.json")).expect("auth load");
            let available_models = vec![
                primary.clone(),
                no_reasoning.clone(),
                reasoning_again.clone(),
            ];
            let failover_ctx = Some(FailoverResolution {
                available_models: &available_models,
                auth: &auth,
                cli_api_key: None,
            });

            // Keyed by the EXACT primary spec, not "default": this is what makes
            // hop two depend on resolving the chain from the primary. A
            // role-keyed chain would hide half the bug.
            let mut config = Config::default();
            config.retry = Some(pi::config::RetrySettings {
                fallback_chains: Some(std::collections::HashMap::from([(
                    "openai/primary-model".to_string(),
                    vec![
                        "anthropic/b-no-reasoning".to_string(),
                        "anthropic/c-reasoning".to_string(),
                    ],
                )])),
                max_failovers_per_turn: Some(2),
                ..Default::default()
            });
            let mut failover_state = PrintFailoverState::new(&config);

            let hop_one = try_print_failover(
                &mut session,
                &config,
                failover_ctx,
                &mut failover_state,
                Some("server error"),
                None,
                &RecoveryEventStream::new(|_| {}),
                false,
                None,
                0,
            )
            .await
            .expect("hop one");
            assert_eq!(
                hop_one,
                Some(("anthropic".to_string(), "b-no-reasoning".to_string())),
                "hop one installs the first chain entry"
            );
            assert_eq!(
                session.agent.stream_options().thinking_level,
                Some(ThinkingLevel::Off),
                "a non-reasoning model clamps the requested level to Off"
            );

            let lifecycle_id = failover_state
                .lifecycle_id()
                .expect("committed first-hop lifecycle")
                .to_string();
            let path = session
                .session
                .try_lock()
                .expect("first-hop Session")
                .path
                .clone()
                .expect("persisted first-hop path");
            let reopened = Session::open(path.to_str().expect("UTF-8 session path"))
                .await
                .expect("reopen first hop");
            assert_eq!(
                reopened
                    .active_failover_provenance_for_current_path()
                    .and_then(|provenance| provenance.lifecycle_id.as_deref()),
                Some(lifecycle_id.as_str()),
                "the live lifecycle must be the one durably committed"
            );
            failover_state = PrintFailoverState::reconstruct_from_session(
                &reopened,
                config.failover_cooldown_secs(),
                chrono::Utc::now(),
            );
            assert_eq!(failover_state.lifecycle_id(), Some(lifecycle_id.as_str()));

            let hop_two = try_print_failover(
                &mut session,
                &config,
                failover_ctx,
                &mut failover_state,
                Some("server error"),
                None,
                &RecoveryEventStream::new(|_| {}),
                false,
                None,
                1,
            )
            .await
            .expect("hop two");
            assert_eq!(
                hop_two,
                Some(("anthropic".to_string(), "c-reasoning".to_string())),
                "the chain is keyed by the PRIMARY, so hop two must still \
                 resolve it after hop one moved the live model off that key"
            );
            assert_eq!(
                session.agent.stream_options().thinking_level,
                Some(ThinkingLevel::High),
                "the clamp respects a MODEL's limit; it must not make hop one's \
                 limit sticky across the rest of the chain (bd-jk057)"
            );
            assert_eq!(
                failover_state
                    .primary()
                    .as_ref()
                    .map(|p| (p.provider.as_str(), p.model_id.as_str())),
                Some(("openai", "primary-model")),
                "two hops in, the identity to restore is still the chain's origin"
            );
            assert_eq!(failover_state.lifecycle_id(), Some(lifecycle_id.as_str()));
            let reopened = Session::open(path.to_str().expect("UTF-8 session path"))
                .await
                .expect("reopen second hop");
            assert_eq!(
                reopened
                    .active_failover_provenance_for_current_path()
                    .and_then(|provenance| provenance.lifecycle_id.as_deref()),
                Some(lifecycle_id.as_str()),
                "the resumed second hop must continue the original lifecycle"
            );
        });
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn print_retry_restore_save_failure_preserves_live_tail() {
        let runtime = RuntimeBuilder::new()
            .blocking_threads(1, 8)
            .build()
            .expect("runtime build");
        runtime.block_on(async move {
            let entry = ModelEntry {
                model: pi::provider::Model {
                    id: "primary-model".to_string(),
                    name: "primary-model".to_string(),
                    api: "openai-completions".to_string(),
                    provider: "openai".to_string(),
                    base_url: "https://api.openai.com/v1".to_string(),
                    reasoning: true,
                    input: vec![InputType::Text, InputType::Image],
                    cost: pi::provider::ModelCost {
                        audio: None,
                        input: 0.0,
                        output: 0.0,
                        cache_read: 0.0,
                        cache_write: 0.0,
                    },
                    context_window: 16_384,
                    max_tokens: 1_536,
                    headers: std::collections::HashMap::new(),
                },
                api_key: Some("primary-key".to_string()),
                headers: std::collections::HashMap::new(),
                auth_header: true,
                compat: None,
                oauth_config: None,
            };
            let provider = providers::create_provider(&entry, None).expect("primary provider");
            let tools = ToolRegistry::new(&[], Path::new("."), None);
            let temp = tempfile::tempdir().expect("tempdir");
            let blocked_path = temp.path().join("blocked.jsonl");
            std::fs::create_dir_all(&blocked_path).expect("create blocking directory");
            let mut stored = Session::in_memory();
            stored.path = Some(blocked_path);
            stored.append_message(pi::session::SessionMessage::User {
                content: pi::model::UserContent::Text("hello".to_string()),
                timestamp: Some(0),
            });
            stored.append_message(pi::session::SessionMessage::Assistant {
                message: AssistantMessage {
                    content: Vec::new(),
                    api: "openai-completions".to_string(),
                    provider: "openai".to_string(),
                    model: "primary-model".to_string(),
                    usage: pi::model::Usage::default(),
                    stop_reason: StopReason::Error,
                    stop_details: None,
                    error_message: Some("server error".to_string()),
                    timestamp: 0,
                },
            });
            let original_messages = stored.to_messages_for_current_path();
            let session_store = Arc::new(Mutex::new(stored));
            let mut agent = Agent::new(provider, tools, AgentConfig::default());
            agent.stream_options_mut().api_key = Some("primary-key".to_string());
            agent.stream_options_mut().max_tokens = Some(entry.model.max_tokens);
            agent.stream_options_mut().thinking_level = Some(pi::model::ThinkingLevel::High);
            agent.set_model_accepts_images(true);
            let mut agent_session = AgentSession::new(
                agent,
                Arc::clone(&session_store),
                true,
                ResolvedCompactionSettings::default(),
            );
            agent_session.set_compaction_context_window(entry.model.context_window);
            agent_session
                .agent
                .replace_messages(original_messages.clone());

            let error = restore_print_retry_tail(&mut agent_session, true)
                .await
                .expect_err("unwritable candidate must fail restoration");
            assert!(error.to_string().contains("SESSION_PERSISTENCE_FAILED"));
            let cx = pi::agent_cx::AgentCx::for_request();
            let inner = OwnedMutexGuard::lock(Arc::clone(&session_store), &cx)
                .await
                .expect("Session lock");
            assert_eq!(
                serde_json::to_value(inner.to_messages_for_current_path())
                    .expect("serialize Session path"),
                serde_json::to_value(&original_messages).expect("serialize original path")
            );
            assert_eq!(
                serde_json::to_value(agent_session.agent.messages())
                    .expect("serialize Agent messages"),
                serde_json::to_value(&original_messages).expect("serialize original messages")
            );
            drop(inner);

            let mut fallback = entry.clone();
            fallback.model.id = "fallback-model".to_string();
            fallback.model.name = "fallback-model".to_string();
            fallback.model.provider = "anthropic".to_string();
            fallback.model.api = "anthropic".to_string();
            fallback.model.base_url = "https://api.anthropic.com".to_string();
            fallback.model.reasoning = false;
            fallback.model.input = vec![InputType::Text];
            fallback.model.context_window = 4_096;
            fallback.model.max_tokens = 2_048;
            fallback.api_key = Some("fallback-key".to_string());
            fallback.headers =
                std::collections::HashMap::from([("x-fallback".to_string(), "true".to_string())]);
            fallback.compat = Some(pi::models::CompatConfig {
                tool_call_dialect: Some(pi::dialects::Dialect::Xmlish),
                ..Default::default()
            });
            let mut config = Config::default();
            config.retry = Some(pi::config::RetrySettings {
                fallback_chains: Some(std::collections::HashMap::from([(
                    "default".to_string(),
                    vec!["anthropic/fallback-model".to_string()],
                )])),
                max_failovers_per_turn: Some(1),
                ..Default::default()
            });
            let auth_temp = tempfile::tempdir().expect("auth tempdir");
            let auth = AuthStorage::load(auth_temp.path().join("auth.json")).expect("auth load");
            let available_models = vec![fallback];
            let failover_ctx = Some(FailoverResolution {
                available_models: &available_models,
                auth: &auth,
                cli_api_key: None,
            });
            let original_dialect = agent_session.agent.tool_call_dialect();
            let mut failover_state = PrintFailoverState::new(&config);
            let failover_error = try_print_failover(
                &mut agent_session,
                &config,
                failover_ctx,
                &mut failover_state,
                Some("server error"),
                None,
                &RecoveryEventStream::new(|_| {}),
                true,
                None,
                0,
            )
            .await
            .expect_err("unwritable candidate must block failover");
            assert!(
                failover_error
                    .to_string()
                    .contains("SESSION_PERSISTENCE_FAILED")
            );
            assert_eq!(
                failover_state.chain_position(),
                0,
                "failed persistence must not consume the fallback"
            );
            // bd-gm481.1: nor may it record anything to restore later — there
            // is no committed swap to come back from.
            assert!(failover_state.primary().is_none());
            assert!(failover_state.active().is_none());
            assert!(failover_state.lifecycle_id().is_none());
            assert_eq!(agent_session.agent.provider().name(), "openai");
            assert_eq!(agent_session.agent.provider().model_id(), "primary-model");
            assert_eq!(
                agent_session.agent.stream_options().api_key.as_deref(),
                Some("primary-key")
            );
            assert_eq!(agent_session.agent.stream_options().max_tokens, Some(1_536));
            assert_eq!(
                agent_session.agent.stream_options().thinking_level,
                Some(pi::model::ThinkingLevel::High)
            );
            assert!(agent_session.agent.model_accepts_images());
            assert_eq!(agent_session.agent.tool_call_dialect(), original_dialect);
            assert_eq!(
                agent_session.compaction_settings().context_window_tokens,
                16_384
            );
            let inner = OwnedMutexGuard::lock(session_store, &cx)
                .await
                .expect("Session lock after blocked failover");
            assert_eq!(
                serde_json::to_value(inner.to_messages_for_current_path())
                    .expect("serialize Session path after blocked failover"),
                serde_json::to_value(&original_messages).expect("serialize original path")
            );
            assert_eq!(
                serde_json::to_value(agent_session.agent.messages())
                    .expect("serialize Agent messages after blocked failover"),
                serde_json::to_value(&original_messages).expect("serialize original messages")
            );
        });
    }

    /// End-to-end (`pi_agent_rust#118`): a transient connection drop must be
    /// re-driven through the REAL retry-decision path. A provider surfaces a
    /// typed `io::Error` mid-stream; it is wrapped at the source by
    /// `Error::sse` (the last place the `io::ErrorKind` is known), then
    /// flattened to `AssistantMessage::error_message` exactly as
    /// `Agent::build_error_message` does, producing a `StopReason::Error`
    /// message. `is_retryable_prompt_result` — the function `main.rs`'s retry
    /// loop actually consults — must classify it retryable, even though the
    /// typed kind is gone by the time the message string is in hand.
    #[test]
    fn transient_connection_drop_retried_end_to_end() {
        use pi::model::{AssistantMessage, Usage};

        let build_error_turn = |flattened: String| AssistantMessage {
            content: vec![],
            api: "test".to_string(),
            provider: "test".to_string(),
            model: "test".to_string(),
            usage: Usage::default(),
            stop_reason: StopReason::Error,
            stop_details: None,
            error_message: Some(flattened),
            timestamp: 0,
        };

        // Every transient io kind a dropped connection can surface, routed
        // through the real source wrapper + flatten, must be retried.
        for kind in [
            std::io::ErrorKind::ConnectionReset,
            std::io::ErrorKind::ConnectionAborted,
            std::io::ErrorKind::BrokenPipe,
            std::io::ErrorKind::UnexpectedEof,
            std::io::ErrorKind::NotConnected,
            std::io::ErrorKind::TimedOut,
        ] {
            let io_err = std::io::Error::new(kind, "opaque transport failure");
            let flattened = pi::error::Error::sse(&io_err).to_string();
            let turn = build_error_turn(flattened.clone());
            assert!(
                is_retryable_prompt_result(&turn),
                "{kind:?} drop should be retried, flattened: {flattened}"
            );
        }

        // The exact rustls close_notify string from the issue (prose fallback).
        let close_notify = build_error_turn(
            "API error: SSE error: tls connection closed without \
                 close_notify"
                .to_string(),
        );
        assert!(is_retryable_prompt_result(&close_notify));

        // A genuinely fatal stream error is NOT retried (no false positives).
        let fatal_io = std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid utf-8");
        let fatal = build_error_turn(pi::error::Error::sse(&fatal_io).to_string());
        assert!(!is_retryable_prompt_result(&fatal));
    }

    /// bd-print-json-panics-on-closed-stdout: a closed stdout reader is the one
    /// write failure that must NOT end the run loudly.
    ///
    /// The exit itself cannot be asserted in-process — `exit_if_stdout_closed`
    /// calls `std::process::exit`, so a test that triggered it would take the
    /// test binary with it. What is checkable here is the classification, which
    /// is the part that was wrong: `BrokenPipe` is the quiet case and everything
    /// else is not. `tests/e2e_cli.rs` drives the real pipeline end to end.
    #[test]
    fn only_a_broken_pipe_is_a_quiet_stdout_ending() {
        assert_eq!(
            EXIT_CODE_STDOUT_CLOSED, 0,
            "a reader that took what it asked for and left is not a failure"
        );
        assert_eq!(
            io::Error::from(io::ErrorKind::BrokenPipe).kind(),
            io::ErrorKind::BrokenPipe,
            "the kind this hinges on"
        );
        for loud in [
            io::ErrorKind::PermissionDenied,
            io::ErrorKind::StorageFull,
            io::ErrorKind::WriteZero,
            io::ErrorKind::Interrupted,
        ] {
            assert_ne!(
                loud,
                io::ErrorKind::BrokenPipe,
                "a full disk or a denied write on `pi -p > out.json` must stay loud"
            );
        }
    }

    #[test]
    fn emit_json_event_serializes_retry_events() {
        let start = AgentEvent::AutoRetryStart {
            attempt: 1,
            max_attempts: 3,
            delay_ms: 2000,
            error_message: "rate limited".to_string(),
        };
        let json = serde_json::to_value(&start).unwrap();
        assert_eq!(json["type"], "auto_retry_start");
        assert_eq!(json["attempt"], 1);
        assert_eq!(json["maxAttempts"], 3);
        assert_eq!(json["delayMs"], 2000);

        let end = AgentEvent::AutoRetryEnd {
            success: true,
            attempt: 1,
            final_error: None,
        };
        let json = serde_json::to_value(&end).unwrap();
        assert_eq!(json["type"], "auto_retry_end");
        assert!(json["success"].as_bool().unwrap());
    }

    #[test]
    fn streamed_text_delta_only_matches_text_delta_updates() {
        let partial = Arc::new(AssistantMessage {
            content: vec![ContentBlock::Text(pi::model::TextContent::new("hello"))],
            api: "test-api".to_string(),
            provider: "test-provider".to_string(),
            model: "test-model".to_string(),
            usage: pi::model::Usage::default(),
            stop_reason: StopReason::Stop,
            stop_details: None,
            error_message: None,
            timestamp: 0,
        });
        let delta_event = AgentEvent::MessageUpdate {
            message: pi::model::Message::Assistant(Arc::clone(&partial)),
            assistant_message_event: pi::model::AssistantMessageEvent::TextDelta {
                content_index: 0,
                delta: " world".to_string(),
                partial,
            },
        };
        assert_eq!(streamed_text_delta(&delta_event), Some(" world"));

        let start_event = AgentEvent::MessageStart {
            message: pi::model::Message::assistant(AssistantMessage {
                content: Vec::new(),
                api: "test-api".to_string(),
                provider: "test-provider".to_string(),
                model: "test-model".to_string(),
                usage: pi::model::Usage::default(),
                stop_reason: StopReason::Stop,
                stop_details: None,
                error_message: None,
                timestamp: 0,
            }),
        };
        assert_eq!(streamed_text_delta(&start_event), None);
    }

    fn accumulated_assistant_message(text: &str) -> Arc<AssistantMessage> {
        Arc::new(AssistantMessage {
            content: vec![ContentBlock::Text(pi::model::TextContent::new(text))],
            api: "test-api".to_string(),
            provider: "test-provider".to_string(),
            model: "test-model".to_string(),
            usage: pi::model::Usage::default(),
            stop_reason: StopReason::Stop,
            stop_details: None,
            error_message: None,
            timestamp: 0,
        })
    }

    /// gh #222: `message_update` JSON records must not carry the accumulated
    /// message (neither as `message` nor as `assistantMessageEvent.partial`).
    #[test]
    fn print_mode_json_record_message_update_is_delta_only() {
        let partial = accumulated_assistant_message(&"x".repeat(10_000));
        let event = AgentEvent::MessageUpdate {
            message: pi::model::Message::Assistant(Arc::clone(&partial)),
            assistant_message_event: pi::model::AssistantMessageEvent::TextDelta {
                content_index: 0,
                delta: "tail".to_string(),
                partial: Arc::clone(&partial),
            },
        };
        let record = print_mode_json_record(&event).expect("serialize record");
        let value: Value = serde_json::from_str(&record).expect("valid json");
        assert_eq!(value["type"], "message_update");
        assert!(value.get("message").is_none(), "record: {record}");
        assert_eq!(value["assistantMessageEvent"]["type"], "text_delta");
        assert_eq!(value["assistantMessageEvent"]["delta"], "tail");
        assert_eq!(value["assistantMessageEvent"]["contentIndex"], 0);
        assert!(
            value["assistantMessageEvent"].get("partial").is_none(),
            "record: {record}"
        );
        assert!(
            record.len() < 200,
            "record must not scale with the partial: {record}"
        );

        // Terminal variants keep their once-per-message payload.
        let done = AgentEvent::MessageUpdate {
            message: pi::model::Message::Assistant(Arc::clone(&partial)),
            assistant_message_event: pi::model::AssistantMessageEvent::Done {
                reason: StopReason::Stop,
                message: Arc::clone(&partial),
            },
        };
        let value: Value = serde_json::from_str(&print_mode_json_record(&done).unwrap()).unwrap();
        assert_eq!(value["assistantMessageEvent"]["type"], "done");
        assert_eq!(value["assistantMessageEvent"]["reason"], "stop");
        assert_eq!(
            value["assistantMessageEvent"]["message"]["stopReason"],
            "stop"
        );
        assert!(value["assistantMessageEvent"]["message"]["content"].is_array());

        // Other events are untouched.
        let end = AgentEvent::MessageEnd {
            message: pi::model::Message::Assistant(partial),
        };
        assert_eq!(
            print_mode_json_record(&end).unwrap(),
            serde_json::to_string(&end).unwrap()
        );
    }

    /// gh #222: total stdout for a streamed response must grow linearly with
    /// the number of deltas. Doubling the delta count must (roughly) double
    /// the emitted bytes; the quadratic form grew ~4x.
    #[test]
    fn print_mode_json_stream_size_is_linear_in_delta_count() {
        fn emitted_bytes(deltas: usize) -> usize {
            let mut text = String::new();
            let mut total = 0;
            for index in 0..deltas {
                let delta = format!("token{index} ");
                text.push_str(&delta);
                let partial = accumulated_assistant_message(&text);
                let event = AgentEvent::MessageUpdate {
                    message: pi::model::Message::Assistant(Arc::clone(&partial)),
                    assistant_message_event: pi::model::AssistantMessageEvent::TextDelta {
                        content_index: 0,
                        delta,
                        partial,
                    },
                };
                total += print_mode_json_record(&event).expect("record").len() + 1;
            }
            total
        }

        let small = emitted_bytes(500);
        let large = emitted_bytes(1000);
        assert!(
            large < small * 5 / 2,
            "stream is super-linear: {small} bytes for 500 deltas, {large} for 1000"
        );
    }

    #[test]
    fn print_text_stream_state_tracks_visibility_newlines_and_retryability() {
        let mut state = PrintTextStreamState::default();
        assert!(state.should_render_final_message());
        assert!(state.can_retry(false));
        assert!(!state.needs_trailing_newline());

        state.observe_delta("");
        assert!(state.should_render_final_message());

        state.observe_delta("hello");
        assert!(!state.should_render_final_message());
        assert!(!state.can_retry(false));
        assert!(state.can_retry(true));
        assert!(state.needs_trailing_newline());

        state.observe_delta(" world\n");
        assert!(!state.needs_trailing_newline());
    }

    #[test]
    fn interim_print_output_blocks_replay_without_hiding_an_unstreamed_final_answer() {
        let mut state = PrintTextStreamState::default();
        state.emitted_interim = true;
        state.ends_with_newline = true;
        assert!(state.should_render_final_message());
        assert!(!state.can_retry(false));
        assert!(state.can_retry(true));
        assert!(!state.needs_trailing_newline());
        state.observe_delta("The final answer");
        assert!(!state.should_render_final_message());
        assert!(state.needs_trailing_newline());
    }

    #[test]
    fn interim_print_output_requires_a_successful_write_terminal_event() {
        let result = pi::tools::ToolOutput {
            content: Vec::new(),
            details: Some(
                serde_json::json!({"schema":"pi.interim_response.v1", "text":"Progress"}),
            ),
            is_error: false,
        };
        for (tool_name, is_error, expected) in [
            ("write", false, Some("Progress")),
            ("write", true, None),
            ("read", false, None),
        ] {
            assert_eq!(
                accepted_interim_text(&AgentEvent::ToolExecutionEnd {
                    tool_call_id: "reply".to_string(),
                    tool_name: tool_name.to_string(),
                    result: result.clone(),
                    is_error,
                }),
                expected
            );
        }
        assert_eq!(
            accepted_interim_text(&AgentEvent::ToolExecutionUpdate {
                tool_call_id: "reply".to_string(),
                tool_name: "write".to_string(),
                args: serde_json::json!({"path":"out://"}),
                partial_result: result,
            }),
            None
        );
    }

    #[test]
    fn model_table_renderer_matches_cached_and_owned_rows() {
        let cached = vec![
            CachedModelRow {
                provider: "anthropic".to_string(),
                model: "claude-sonnet-4-5".to_string(),
                context: "200k".to_string(),
                max_out: "8k".to_string(),
                thinking: "yes".to_string(),
                images: "yes".to_string(),
            },
            CachedModelRow {
                provider: "openai".to_string(),
                model: "gpt-5".to_string(),
                context: "128k".to_string(),
                max_out: "16k".to_string(),
                thinking: "no".to_string(),
                images: "yes".to_string(),
            },
        ];
        let owned = vec![
            (
                "anthropic".to_string(),
                "claude-sonnet-4-5".to_string(),
                "200k".to_string(),
                "8k".to_string(),
                "yes".to_string(),
                "yes".to_string(),
            ),
            (
                "openai".to_string(),
                "gpt-5".to_string(),
                "128k".to_string(),
                "16k".to_string(),
                "no".to_string(),
                "yes".to_string(),
            ),
        ];

        assert_eq!(
            render_model_table_for_test(&cached),
            render_model_table_for_test(&owned)
        );
    }

    #[test]
    fn model_table_renderer_supports_borrowed_cached_rows() {
        let cached = vec![
            CachedModelRow {
                provider: "openai".to_string(),
                model: "gpt-5".to_string(),
                context: "128k".to_string(),
                max_out: "16k".to_string(),
                thinking: "no".to_string(),
                images: "yes".to_string(),
            },
            CachedModelRow {
                provider: "openrouter".to_string(),
                model: "anthropic/claude-3.7-sonnet".to_string(),
                context: "200k".to_string(),
                max_out: "8k".to_string(),
                thinking: "yes".to_string(),
                images: "no".to_string(),
            },
        ];
        let borrowed = cached.iter().collect::<Vec<_>>();

        assert_eq!(
            render_model_table_for_test(&cached),
            render_model_table_for_test(&borrowed)
        );
    }

    #[test]
    fn exit_code_taxonomy_covers_print_exit_codes_1_through_5() {
        assert_eq!(
            exit_code_for_error(&anyhow!("provider stream failed")),
            EXIT_CODE_FAILURE
        );
        let missing_input = print_input_required();
        assert_eq!(exit_code_for_error(&missing_input), EXIT_CODE_USAGE);
        assert_eq!(fatal_error_code(&missing_input), "usage");

        let unsent = anyhow::Error::from(pi::error::Error::validation("No messages were sent"));
        assert_eq!(exit_code_for_error(&unsent), EXIT_CODE_USAGE);
        assert_eq!(fatal_error_code(&unsent), "usage");

        let approval_err = anyhow::Error::new(ApprovalSurfaceUnavailable);
        assert_eq!(
            exit_code_for_error(&approval_err),
            EXIT_CODE_APPROVAL_UNAVAILABLE
        );
        assert_eq!(
            fatal_error_code(&approval_err),
            "approval.surface_unavailable"
        );

        let resource_err = anyhow::Error::new(ConfiguredResourceLoadFailed(
            "Failed to load skill from /missing/SKILL.md".to_string(),
        ));
        assert_eq!(
            exit_code_for_error(&resource_err),
            EXIT_CODE_RESOURCE_LOAD_FAILED
        );
        assert_eq!(fatal_error_code(&resource_err), "resource.load_failed");

        let cost_err = anyhow::Error::new(pi::error::Error::CostCap {
            spent: 0.05,
            cap: 0.01,
        });
        assert_eq!(exit_code_for_error(&cost_err), EXIT_CODE_COST_CAP);
        assert_eq!(fatal_error_code(&cost_err), "cost_cap");
    }

    #[test]
    fn format_providers_list_renders_capabilities_in_text_and_json_modes() {
        let text = format_providers_list(false);
        assert!(text.contains("capabilities"));
        assert!(text.contains("gitlab"));
        assert!(text.contains("cursor"));
        assert!(text.contains("multi_turn, tool_use, streaming, vision"));
        assert!(text.contains("multi_turn, tool_use, streaming"));
        assert!(text.contains("multi_turn, tool_use"));

        let json_raw = format_providers_list(true);
        let parsed: Value = serde_json::from_str(&json_raw).expect("valid providers JSON");
        let providers = parsed["providers"].as_array().expect("providers array");
        let find_provider = |id: &str| {
            providers
                .iter()
                .find(|entry| entry["id"] == id)
                .unwrap_or_else(|| panic!("missing provider {id}"))
        };
        let gitlab = find_provider("gitlab");
        assert_eq!(gitlab["capabilities"]["multi_turn"], true);
        assert_eq!(gitlab["capabilities"]["tool_use"], true);
        assert_eq!(gitlab["capabilities"]["streaming"], false);
        assert_eq!(gitlab["capabilities"]["vision"], false);

        let cursor = find_provider("cursor");
        assert_eq!(cursor["capabilities"]["multi_turn"], true);
        assert_eq!(cursor["capabilities"]["tool_use"], true);
        assert_eq!(cursor["capabilities"]["streaming"], true);
        assert_eq!(cursor["capabilities"]["vision"], false);

        let anthropic = find_provider("anthropic");
        assert_eq!(anthropic["capabilities"]["vision"], true);
    }

    #[test]
    fn render_print_tty_image_honors_show_images_protocol_and_width() {
        use base64::Engine as _;

        // Minimal structurally valid 1x1 PNG (matches terminal_images unit fixtures).
        let mut png = Vec::new();
        png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        png.extend_from_slice(&13_u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&1_u32.to_be_bytes());
        png.extend_from_slice(&1_u32.to_be_bytes());
        png.extend_from_slice(&[8, 2, 0, 0, 0]);
        png.extend_from_slice(&0_u32.to_be_bytes());
        let png_b64 = base64::engine::general_purpose::STANDARD.encode(&png);

        let kitty = render_print_tty_image(
            &png_b64,
            "image/png",
            true,
            120,
            pi::terminal_images::ImageProtocol::Kitty,
        );
        assert!(
            kitty.starts_with("\x1b_Ga=T,f=100,c=120,"),
            "Kitty print TTY must honor dynamic column width, got {kitty:?}"
        );

        let iterm = render_print_tty_image(
            &png_b64,
            "image/png",
            true,
            64,
            pi::terminal_images::ImageProtocol::Iterm2,
        );
        assert!(
            iterm.contains("width=64;inline=1:"),
            "iTerm2 print TTY must honor dynamic column width, got {iterm:?}"
        );

        let clamped = render_print_tty_image(
            &png_b64,
            "image/png",
            true,
            0,
            pi::terminal_images::ImageProtocol::Kitty,
        );
        assert!(
            clamped.contains("c=1,"),
            "zero width must clamp safely to 1 column, got {clamped:?}"
        );

        // Planted-red: when terminal.show_images is false, NEVER emit raw escapes.
        let hidden = render_print_tty_image(
            &png_b64,
            "image/png",
            false,
            120,
            pi::terminal_images::ImageProtocol::Kitty,
        );
        assert!(
            !hidden.contains('\x1b'),
            "show_images=false must suppress terminal graphics escapes, got {hidden:?}"
        );
        assert_eq!(hidden, "[image: image/png, 1x1]");

        let unsupported = render_print_tty_image(
            &png_b64,
            "image/png",
            true,
            120,
            pi::terminal_images::ImageProtocol::Unsupported,
        );
        assert!(!unsupported.contains('\x1b'));
        assert_eq!(unsupported, "[image: image/png, 1x1]");

        // Multimodal assistant replies (text + image) must collect inline images
        // even when text deltas already streamed live, while honoring show_images.
        let multimodal = AssistantMessage {
            content: vec![
                ContentBlock::Text(pi::model::TextContent::new("streamed caption")),
                ContentBlock::Image(pi::model::ImageContent {
                    data: png_b64,
                    mime_type: "image/png".to_string(),
                }),
            ],
            api: "test".to_string(),
            provider: "test".to_string(),
            model: "test-model".to_string(),
            usage: pi::model::Usage::default(),
            stop_reason: StopReason::Stop,
            stop_details: None,
            error_message: None,
            timestamp: 0,
        };
        let shown = collect_print_tty_inline_images(
            &multimodal,
            true,
            90,
            pi::terminal_images::ImageProtocol::Kitty,
        );
        assert_eq!(shown.len(), 1);
        assert!(
            shown
                .first()
                .is_some_and(|s| s.starts_with("\x1b_Ga=T,f=100,c=90,")),
            "expected Kitty escape sequence for streamed multimodal reply, got {shown:?}"
        );

        let suppressed = collect_print_tty_inline_images(
            &multimodal,
            false,
            90,
            pi::terminal_images::ImageProtocol::Kitty,
        );
        assert_eq!(suppressed, vec!["[image: image/png, 1x1]".to_string()]);

        let text_only = AssistantMessage {
            content: vec![ContentBlock::Text(pi::model::TextContent::new("plain"))],
            ..multimodal
        };
        assert!(
            collect_print_tty_inline_images(
                &text_only,
                true,
                90,
                pi::terminal_images::ImageProtocol::Kitty,
            )
            .is_empty()
        );
    }
}

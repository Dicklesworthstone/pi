use super::*;

use crate::models::{
    ExtensionProviderBinding, ModelEntry, ModelRole, extension_provider_bindings, find_model_entry,
    model_requires_configured_credential, normalize_api_key_opt, resolve_model_entry,
};
use crate::provider_metadata::{
    ProviderMetadata, ProviderOnboardingMode, provider_ids_match, provider_metadata,
    split_provider_model_spec,
};

#[cfg(all(feature = "clipboard", not(windows)))]
use arboard::Clipboard as ArboardClipboard;

const BASH_COMPLETION_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Resolve model-role and terminal selectors through one identity parser.
/// Exact catalog identities win before interpreting a named thinking suffix;
/// provider-qualified unknown models remain available for runtime validation.
pub fn resolve_model_selector(
    available: &[String],
    selector: &str,
) -> Result<(String, String, Option<ThinkingLevel>), String> {
    let selector = selector.trim();
    let id_of = |full: &str| {
        full.split_once('/')
            .map_or(full, |(_, id)| id)
            .to_ascii_lowercase()
    };
    let names_available_model = |candidate: &str| {
        let lower = candidate.to_ascii_lowercase();
        available
            .iter()
            .any(|full| full.to_ascii_lowercase() == lower || id_of(full) == lower)
    };
    let (spec, level) = match selector.rsplit_once(':') {
        Some((spec, level))
            if !spec.is_empty()
                && !level.bytes().all(|byte| byte.is_ascii_digit())
                && !names_available_model(selector) =>
        {
            level
                .parse::<ThinkingLevel>()
                .map_or((selector, None), |level| (spec, Some(level)))
        }
        _ => (selector, None),
    };
    let lower = spec.to_ascii_lowercase();
    let mut matches: Vec<&String> = available
        .iter()
        .filter(|full| full.to_ascii_lowercase() == lower || id_of(full) == lower)
        .collect();
    if matches.is_empty() {
        matches = available
            .iter()
            .filter(|full| full.to_ascii_lowercase().contains(&lower))
            .collect();
    }
    let split = |full: &str| {
        full.split_once('/')
            .map(|(provider, id)| (provider.to_string(), id.to_string()))
    };
    match matches.as_slice() {
        [one] => split(one)
            .map(|(provider, id)| (provider, id, level))
            .ok_or_else(|| format!("malformed model entry: {one}")),
        [] => match split(spec) {
            Some((provider, id)) if !provider.is_empty() && !id.is_empty() => {
                Ok((provider, id, level))
            }
            _ => Err(format!("Model not found: {spec}")),
        },
        many => {
            let preview = many
                .iter()
                .take(8)
                .map(|model| format!("  - {model}"))
                .collect::<Vec<_>>()
                .join("\n");
            Err(format!(
                "Ambiguous model \"{spec}\". Matches:\n{preview}\nUse provider/id for an exact match."
            ))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CredentialSyncOutcome {
    Applied,
    Busy,
    Blocked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BashPersistenceOutcome {
    Saved,
    Disabled,
    NotConfirmed {
        pending_mutations: Option<usize>,
        failed_flushes: Option<u64>,
    },
}

impl BashPersistenceOutcome {
    fn warning_text(self) -> Option<String> {
        let Self::NotConfirmed {
            pending_mutations,
            failed_flushes,
        } = self
        else {
            return None;
        };

        let pending =
            pending_mutations.map_or_else(|| "unavailable".to_string(), |count| count.to_string());
        let failed =
            failed_flushes.map_or_else(|| "unavailable".to_string(), |count| count.to_string());
        Some(format!(
            "[Persistence warning]\n\
- Execution ended and may have performed side effects; do not rerun it to repair this save problem.\n\
- Session record: not confirmed saved.\n\
- Pending mutation slots (bounded/coalescing): {pending}\n\
- Total failed save attempts: {failed}"
        ))
    }
}

async fn persist_bash_execution(
    session: Arc<Mutex<Session>>,
    message: SessionMessage,
    save_enabled: bool,
    cx: &Cx,
) -> BashPersistenceOutcome {
    let mut session_guard = match OwnedMutexGuard::lock(session, cx).await {
        Ok(guard) => guard,
        Err(err) => {
            tracing::error!(
                error = %err,
                "completed `!` bash command could not lock its session for recording"
            );
            return BashPersistenceOutcome::NotConfirmed {
                pending_mutations: None,
                failed_flushes: None,
            };
        }
    };

    session_guard.append_message(message);
    if !save_enabled {
        return BashPersistenceOutcome::Disabled;
    }

    if let Err(err) = session_guard.save().await {
        let metrics = session_guard.autosave_metrics();
        tracing::error!(
            error = %err,
            pending_mutations = metrics.pending_mutations,
            failed_flushes = metrics.flush_failed,
            "completed `!` bash command was retained in memory but its session save was not confirmed"
        );
        return BashPersistenceOutcome::NotConfirmed {
            pending_mutations: Some(metrics.pending_mutations),
            failed_flushes: Some(metrics.flush_failed),
        };
    }

    BashPersistenceOutcome::Saved
}

async fn persist_bash_execution_bounded(
    session: Arc<Mutex<Session>>,
    message: SessionMessage,
    save_enabled: bool,
    cx: &Cx,
) -> BashPersistenceOutcome {
    asupersync::time::timeout(
        asupersync::time::wall_now(),
        BASH_COMPLETION_TIMEOUT,
        persist_bash_execution(session, message, save_enabled, cx),
    )
    .await
    .unwrap_or_else(|_| {
        tracing::error!("completed `!` bash command exceeded its persistence cleanup budget");
        BashPersistenceOutcome::NotConfirmed {
            pending_mutations: None,
            failed_flushes: None,
        }
    })
}

async fn deliver_bash_result(
    event_tx: &asupersync::channel::mpsc::Sender<PiMsg>,
    cx: &Cx,
    message: PiMsg,
) {
    if !crate::interactive::enqueue_pi_event(event_tx, cx, message).await {
        tracing::error!("terminal bash result was not delivered before runtime shutdown");
    }
}

fn spawn_bash_completion(
    runtime_handle: &asupersync::runtime::RuntimeHandle,
    event_tx: asupersync::channel::mpsc::Sender<PiMsg>,
    persistence: Option<(Arc<Mutex<Session>>, SessionMessage, bool)>,
    mut display: String,
) {
    if let Err(err) = runtime_handle.try_spawn_with_cx(move |completion_cx| async move {
        if let Some((session, message, save_enabled)) = persistence {
            let persistence =
                persist_bash_execution_bounded(session, message, save_enabled, &completion_cx)
                    .await;
            if let Some(warning) = persistence.warning_text() {
                display.push_str("\n\n");
                display.push_str(&warning);
            }
        }
        deliver_bash_result(&event_tx, &completion_cx, PiMsg::BashResult { display }).await;
    }) {
        tracing::error!(
            error = %err,
            "terminal bash completion could not be admitted by the runtime"
        );
    }
}

/// Commands handled by classic, including guidance for FrankenTUI-only features.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlashCommand {
    Help,
    Login,
    Logout,
    Clear,
    Model,
    Thinking,
    Fast,
    ScopedModels,
    Exit,
    History,
    Export,
    Session,
    Settings,
    Theme,
    Resume,
    New,
    Copy,
    Name,
    Hotkeys,
    Changelog,
    Tree,
    Fork,
    Compact,
    Reload,
    Template,
    Share,
    Mcp,
    Plan,
    Goal,
    Prewalk,
    Advisor,
    Checkpoint,
    Rewind,
    Fresh,
    Retry,
    Undo,
    Redo,
    Usage,
    Approval,
    Handoff,
    Rules,
    Omfg,
    Commit,
    Review,
    AddDir,
    RemoveDir,
    Crash,
    Btw,
    Tan,
    Web,
}

impl SlashCommand {
    /// The spelling this command is written as in the help text and the
    /// completion menu — the first alternative [`Self::parse`] accepts.
    ///
    /// Exhaustive on purpose. A new variant will not compile until it is named
    /// here, and the tests below then force it into `/help` and the completion
    /// menu. Four commands had reached users without either (`/checkpoint`,
    /// `/rewind`, `/fresh`, `/retry`) and three more without a completion
    /// (`/add-dir`, `/remove-dir`, `/crash`), because nothing connected the
    /// parser to the two lists that advertise it.
    ///
    /// Adding a variant means adding it here AND to [`Self::ALL`].
    #[must_use]
    pub const fn canonical(self) -> &'static str {
        match self {
            Self::Help => "/help",
            Self::Login => "/login",
            Self::Logout => "/logout",
            Self::Clear => "/clear",
            Self::Model => "/model",
            Self::Thinking => "/thinking",
            Self::Fast => "/fast",
            Self::ScopedModels => "/scoped-models",
            Self::Exit => "/exit",
            Self::History => "/history",
            Self::Export => "/export",
            Self::Session => "/session",
            Self::Settings => "/settings",
            Self::Theme => "/theme",
            Self::Resume => "/resume",
            Self::New => "/new",
            Self::Copy => "/copy",
            Self::Name => "/name",
            Self::Hotkeys => "/hotkeys",
            Self::Changelog => "/changelog",
            Self::Tree => "/tree",
            Self::Fork => "/fork",
            Self::Compact => "/compact",
            Self::Reload => "/reload",
            Self::Template => "/template",
            Self::Share => "/share",
            Self::Mcp => "/mcp",
            Self::Plan => "/plan",
            Self::Goal => "/goal",
            Self::Prewalk => "/prewalk",
            Self::Advisor => "/advisor",
            Self::Checkpoint => "/checkpoint",
            Self::Rewind => "/rewind",
            Self::Fresh => "/fresh",
            Self::Retry => "/retry",
            Self::Undo => "/undo",
            Self::Redo => "/redo",
            Self::Usage => "/usage",
            Self::Approval => "/approval",
            Self::Handoff => "/handoff",
            Self::Review => "/review",
            Self::Rules => "/rules",
            Self::AddDir => "/add-dir",
            Self::RemoveDir => "/remove-dir",
            Self::Btw => "/btw",
            Self::Tan => "/tan",
            Self::Crash => "/crash",
            Self::Omfg => "/omfg",
            Self::Commit => "/commit",
            Self::Web => "/web",
        }
    }

    /// Every slash command, so the help text and the completion menu can be
    /// checked against the parser rather than against each other.
    ///
    /// Hand-kept, unavoidably: Rust cannot enumerate a plain enum. The
    /// mitigation is that [`Self::canonical`] is exhaustive, so a new variant
    /// stops the build at a doc comment that says to add it here too; and
    /// `every_listed_command_parses_back_to_itself` catches a wrong entry.
    /// A forgotten entry is the one mistake that still slips.
    pub const ALL: &'static [Self] = &[
        Self::Help,
        Self::Login,
        Self::Logout,
        Self::Clear,
        Self::Model,
        Self::Thinking,
        Self::Fast,
        Self::ScopedModels,
        Self::Exit,
        Self::History,
        Self::Export,
        Self::Session,
        Self::Settings,
        Self::Theme,
        Self::Resume,
        Self::New,
        Self::Copy,
        Self::Name,
        Self::Hotkeys,
        Self::Changelog,
        Self::Tree,
        Self::Fork,
        Self::Compact,
        Self::Reload,
        Self::Template,
        Self::Share,
        Self::Mcp,
        Self::Plan,
        Self::Goal,
        Self::Prewalk,
        Self::Advisor,
        Self::Checkpoint,
        Self::Rewind,
        Self::Fresh,
        Self::Retry,
        Self::Undo,
        Self::Redo,
        Self::Usage,
        Self::Approval,
        Self::Handoff,
        Self::Review,
        Self::Rules,
        Self::AddDir,
        Self::RemoveDir,
        Self::Btw,
        Self::Tan,
        Self::Crash,
        Self::Omfg,
        Self::Commit,
        Self::Web,
    ];

    /// Parse a slash command from input.
    pub fn parse(input: &str) -> Option<(Self, &str)> {
        let input = input.trim();
        if !input.starts_with('/') {
            return None;
        }

        let (cmd, args) = input.split_once(char::is_whitespace).unwrap_or((input, ""));

        let command = match cmd.to_lowercase().as_str() {
            "/help" | "/h" | "/?" => Self::Help,
            "/login" => Self::Login,
            "/logout" => Self::Logout,
            "/clear" | "/cls" => Self::Clear,
            // `/models` and `/effort` are OMP's spellings.
            "/model" | "/m" | "/models" => Self::Model,
            "/thinking" | "/think" | "/t" | "/effort" => Self::Thinking,
            "/fast" => Self::Fast,
            "/scoped-models" | "/scoped" => Self::ScopedModels,
            "/exit" | "/quit" | "/q" => Self::Exit,
            "/history" | "/hist" => Self::History,
            "/export" => Self::Export,
            "/session" | "/info" => Self::Session,
            "/settings" => Self::Settings,
            "/theme" => Self::Theme,
            "/resume" | "/r" => Self::Resume,
            "/new" => Self::New,
            "/copy" | "/cp" => Self::Copy,
            "/name" => Self::Name,
            "/hotkeys" | "/keys" | "/keybindings" => Self::Hotkeys,
            "/changelog" => Self::Changelog,
            "/tree" => Self::Tree,
            "/fork" => Self::Fork,
            "/compact" => Self::Compact,
            "/reload" => Self::Reload,
            "/template" => Self::Template,
            "/share" => Self::Share,
            "/mcp" => Self::Mcp,
            "/plan" => Self::Plan,
            "/goal" => Self::Goal,
            "/prewalk" => Self::Prewalk,
            "/advisor" => Self::Advisor,
            "/checkpoint" | "/cp2" => Self::Checkpoint,
            "/rewind" => Self::Rewind,
            "/fresh" => Self::Fresh,
            "/retry" => Self::Retry,
            "/undo" => Self::Undo,
            "/redo" => Self::Redo,
            "/usage" => Self::Usage,
            "/approval" => Self::Approval,
            "/handoff" => Self::Handoff,
            "/review" => Self::Review,
            "/rules" => Self::Rules,
            "/add-dir" => Self::AddDir,
            "/remove-dir" => Self::RemoveDir,
            "/btw" => Self::Btw,
            "/tan" => Self::Tan,
            "/crash" => Self::Crash,
            "/omfg" => Self::Omfg,
            "/commit" => Self::Commit,
            "/web" => Self::Web,
            _ => return None,
        };

        Some((command, args.trim()))
    }

    /// Get help text for all commands.
    pub const fn help_text() -> &'static str {
        r"Available commands:
  /help, /h, /?      - Show this help message
  /login [provider]  - Login/setup credentials; without provider shows status table
  /logout [provider] - Remove stored credentials
  /clear, /cls       - Clear conversation history
  /model, /m [id|provider/id] - Open model selector or switch directly
  /thinking, /t [level] - Set thinking level (off/minimal/low/medium/high/xhigh/max)
  /fast [on|off|status|default|flex|scale|priority|ultrafast] - Select a supported serving tier
  /scoped-models [patterns|clear] - Show or set scoped models for cycling
  /history, /hist    - Show input history
  /export [path]     - Export conversation to HTML
  /session, /info    - Show session info (path, tokens, cost)
  /settings          - Open settings selector
  /theme [name]      - List or switch themes (dark/light/auto/custom)
  /resume, /r        - Pick and resume a previous session
  /new               - Start a new session
  /copy, /cp         - Copy last assistant message to clipboard
  /name <name>       - Set session display name
  /hotkeys, /keys    - Show keyboard shortcuts
  /changelog         - Show changelog entries
  /tree              - Show session branch tree summary
  /fork [id|index]   - Fork from a user message (default: last on current path)
  /compact [shake|aggressive] [notes] - Compact older context (shake: instant no-LLM tool-result dropping)
  /reload            - Reload skills/prompts from disk
  /template <name> [args] - Expand a prompt template by name
  /share             - Upload current branch to an unlisted gist (not private; inspect sensitive context)
  /mcp               - Manage MCP servers: list, add, remove, test, trust, reauth, unauth
  /plan [enter|status|review|approve <id>|reject <id>|off|save|restore] - Review plans
  /goal              - Review goals, manage budgets, and run bounded goal work
  /prewalk [into]    - Arm a model handoff; restart [from] [into], status, off
  /approval [always-ask|write|yolo|status] - Set or show tool approval mode
  /handoff [focus]   - Compact context into a continuation brief in this session
  /handoff --report [to] [path] - Generate or deliver a local session report
  /rules [list|remove|toggle] - Manage time-traveling stream rules (TTSR)
  /add-dir <dir>     - Grant access to an additional workspace root
  /remove-dir <dir>  - Revoke an additional workspace root immediately
  /crash [show|delete] - Inspect or clear redacted crash bundles
  /btw <question>    - Ephemeral side question on the smol role (never persisted)
  /tan <work>        - Run tangential work in a background task-role child
  /omfg <complaint>  - Record user grievance and draft a candidate stream rule
  /commit [dry-run|all|bead] - Create dependency-ordered atomic commits from changes
  /review [target]   - Run prioritized code review on changes with ship verdict card
  /advisor [status|pause|resume] - Manage the turn-review advisor model
  /checkpoint, /cp2 [name] [note] - Mark a restore point on the current branch
  /rewind [name]     - Collapse everything since a checkpoint into a summary
  /fresh             - Reset provider stream state; the transcript is untouched
  /retry             - Re-send the last user turn as a sibling branch
  /undo [n] [force]  - Roll back the last n agent file edits (force: skip external-change guard)
  /redo [n] [force]  - Re-apply previously undone file edits
  /usage [refresh]   - Show provider usage/quota state
  /web               - Browser companion (requires FrankenTUI; run without --classic)
  /exit, /quit, /q   - Exit Pi

  Tips:
    • Use ↑/↓ arrows to navigate input history
    • Use Ctrl+L to open model selector
    • Use Ctrl+P to cycle scoped models
    • Use Shift+Enter (Ctrl+Enter on Windows) to insert a newline
    • Use PageUp/PageDown to scroll conversation history
    • Use Escape to cancel current input
    • Use /skill:name or /template to expand resources"
    }
}

pub(super) fn parse_extension_command(input: &str) -> Option<(String, &str)> {
    let input = input.trim();
    let input = input.strip_prefix('/')?;
    let (cmd, rest) = input.split_once(char::is_whitespace).unwrap_or((input, ""));
    if cmd.is_empty() {
        return None;
    }
    Some((cmd.to_string(), rest.trim()))
}

pub(super) fn parse_bash_command(input: &str) -> Option<(String, bool)> {
    let trimmed = input.trim_start();
    let (rest, force) = trimmed
        .strip_prefix("!!")
        .map(|r| (r, true))
        .or_else(|| trimmed.strip_prefix('!').map(|r| (r, false)))?;
    let command = rest.trim();
    if command.is_empty() {
        return None;
    }
    Some((command.to_string(), force))
}

pub(super) fn normalize_api_key_input(raw: &str) -> std::result::Result<String, String> {
    let key = raw.trim();
    if key.is_empty() {
        return Err("API key cannot be empty".to_string());
    }
    if key.chars().any(char::is_whitespace) {
        return Err("API key must not contain whitespace".to_string());
    }
    Ok(key.to_string())
}

pub(super) fn normalize_auth_provider_input(raw: &str) -> String {
    let provider = raw.trim().to_ascii_lowercase();
    crate::provider_metadata::canonical_provider_id(&provider)
        .unwrap_or(provider.as_str())
        .to_string()
}

fn provider_has_dedicated_login_flow(provider: &str) -> bool {
    BUILTIN_LOGIN_PROVIDERS
        .iter()
        .any(|(builtin, _)| provider_ids_match(builtin, provider))
}

/// Choose the GitHub Copilot device flow over the browser flow when the
/// current process cannot rely on a localhost OAuth redirect — i.e. the
/// session is running headless / over SSH and the user's browser cannot reach
/// the callback server bound on this host. `PI_COPILOT_FORCE_DEVICE_FLOW=1`
/// opts in unconditionally.
///
/// When `GITHUB_COPILOT_CLIENT_ID` is unset we fall back to the well-known
/// public Copilot client id (`crate::auth::DEFAULT_COPILOT_CLIENT_ID`), so both
/// flows now succeed out of the box (#97). We still prefer the device flow when
/// no client id is explicitly configured, since that path is the most robust on
/// headless/SSH sessions where a localhost OAuth redirect can't be reached.
pub(super) fn should_use_copilot_device_flow() -> bool {
    if std::env::var("PI_COPILOT_FORCE_DEVICE_FLOW")
        .is_ok_and(|v| matches!(v.as_str(), "1" | "true" | "yes"))
    {
        return true;
    }
    if std::env::var("GITHUB_COPILOT_CLIENT_ID").map_or(true, |v| v.trim().is_empty()) {
        return true;
    }
    std::env::var_os("SSH_CONNECTION").is_some() || std::env::var_os("SSH_TTY").is_some()
}

fn provider_supports_interactive_api_key_login(metadata: &ProviderMetadata) -> bool {
    if metadata.auth_env_keys.is_empty() || provider_has_dedicated_login_flow(metadata.canonical_id)
    {
        return false;
    }

    match metadata.onboarding {
        ProviderOnboardingMode::OpenAICompatiblePreset => metadata.routing_defaults.is_some(),
        ProviderOnboardingMode::BuiltInNative => metadata
            .routing_defaults
            .is_some_and(|defaults| !defaults.base_url.is_empty()),
        ProviderOnboardingMode::NativeAdapterRequired => false,
    }
}

fn generic_api_key_login_prompt(metadata: &ProviderMetadata) -> String {
    let provider = metadata.canonical_id;
    let label = metadata.display_name.unwrap_or(provider);
    let mut prompt = format!(
        "API key login: {provider}\n\n\
Paste your {label} API key to save it in auth.json under {provider}.\n"
    );

    if let Some(defaults) = metadata.routing_defaults
        && !defaults.base_url.is_empty()
    {
        let _ = writeln!(prompt, "Default base URL: {}", defaults.base_url);
    }

    if !metadata.auth_env_keys.is_empty() {
        let _ = writeln!(
            prompt,
            "Accepted env vars: {}",
            metadata.auth_env_keys.join(", ")
        );
    }

    prompt
        .push_str("\nYour input will be treated as sensitive and is not added to message history.");
    prompt
}

pub(super) fn api_key_login_prompt(provider: &str) -> Option<String> {
    match provider {
        "openai" => Some(String::from(
            "API key login: openai\n\n\
Paste your OpenAI API key to save it in auth.json.\n\
Get a key from platform.openai.com/api-keys.\n\
Rotate/revoke keys from that dashboard if compromised.\n\n\
Your input will be treated as sensitive and is not added to message history.",
        )),
        "google" => Some(String::from(
            "API key login: google/gemini\n\n\
Paste your Google Gemini API key to save it in auth.json under google.\n\
Get a key from ai.google.dev/gemini-api/docs/api-key.\n\
Rotate/revoke keys from Google AI Studio if compromised.\n\n\
Your input will be treated as sensitive and is not added to message history.",
        )),
        _ => provider_metadata(provider)
            .filter(|metadata| provider_supports_interactive_api_key_login(metadata))
            .map(generic_api_key_login_prompt),
    }
}

pub(super) fn save_provider_credential(
    auth: &mut crate::auth::AuthStorage,
    provider: &str,
    credential: crate::auth::AuthCredential,
) {
    let requested = provider.trim().to_ascii_lowercase();
    let canonical = normalize_auth_provider_input(&requested);
    let _ = auth.remove_provider_aliases(&requested);
    if requested != canonical {
        let _ = auth.remove_provider_aliases(&canonical);
    }
    auth.set(canonical.clone(), credential);
}

/// Recheck the source session and cancellation after the network exchange.
/// Keep the session guard in the blocking transaction so a newer login or
/// session replacement cannot overtake a save that has already been admitted.
async fn persist_login_credential(
    session: Arc<Mutex<Session>>,
    session_id: String,
    auth_path: PathBuf,
    provider: String,
    credential: crate::auth::AuthCredential,
    control: LoginAttemptControl,
    cx: &Cx,
) -> crate::error::Result<bool> {
    let signal = control.signal();
    let session_guard = match futures::future::select(
        Box::pin(signal.wait()),
        Box::pin(OwnedMutexGuard::lock(session, cx)),
    )
    .await
    {
        futures::future::Either::Left(_) => return Ok(false),
        futures::future::Either::Right((result, _)) => result?,
    };
    asupersync::runtime::spawn_blocking(move || {
        if session_guard.header.id != session_id || signal.is_aborted() {
            return Ok(false);
        }
        // Read the latest store here, never before awaiting the provider.
        let mut auth = crate::auth::AuthStorage::load(auth_path)?;
        if !control.admit_save() {
            return Ok(false);
        }
        save_provider_credential(&mut auth, &provider, credential);
        let result = auth.save().map(|()| true);
        drop(session_guard);
        result
    })
    .await
}

pub(super) fn remove_provider_credentials(
    auth: &mut crate::auth::AuthStorage,
    requested_provider: &str,
) -> bool {
    let requested = requested_provider.trim().to_ascii_lowercase();
    let canonical = normalize_auth_provider_input(&requested);

    let mut removed = auth.remove_provider_aliases(&canonical);
    if requested != canonical {
        removed |= auth.remove_provider_aliases(&requested);
    }
    removed
}

const BUILTIN_LOGIN_PROVIDERS: [(&str, &str); 7] = [
    ("anthropic", "OAuth"),
    ("openai-codex", "OAuth"),
    ("google-gemini-cli", "OAuth"),
    ("google-antigravity", "OAuth"),
    ("kimi-for-coding", "OAuth"),
    ("github-copilot", "OAuth"),
    ("gitlab", "OAuth"),
];

const STARTUP_PRIORITY_OAUTH_PROVIDERS: [(&str, &str); 3] = [
    ("anthropic", "Claude Code"),
    ("openai-codex", "Codex"),
    ("google-gemini-cli", "Gemini CLI"),
];

fn format_compact_duration(ms: i64) -> String {
    let seconds = (ms.max(0) / 1000).max(1);
    if seconds < 60 {
        format!("{seconds}s")
    } else if seconds < 60 * 60 {
        format!("{}m", seconds / 60)
    } else if seconds < 24 * 60 * 60 {
        format!("{}h", seconds / (60 * 60))
    } else {
        format!("{}d", seconds / (24 * 60 * 60))
    }
}

fn format_credential_status(status: &crate::auth::CredentialStatus) -> String {
    match status {
        crate::auth::CredentialStatus::Missing => "Not authenticated".to_string(),
        crate::auth::CredentialStatus::ApiKey
        | crate::auth::CredentialStatus::BearerToken
        | crate::auth::CredentialStatus::AwsCredentials
        | crate::auth::CredentialStatus::ServiceKey => "Authenticated".to_string(),
        crate::auth::CredentialStatus::OAuthValid { expires_in_ms } => {
            format!(
                "Authenticated (expires in {})",
                format_compact_duration(*expires_in_ms)
            )
        }
        crate::auth::CredentialStatus::OAuthExpired { expired_by_ms } => {
            format!(
                "Authenticated (expired {} ago)",
                format_compact_duration(*expired_by_ms)
            )
        }
    }
}

fn format_provider_status(auth: &crate::auth::AuthStorage, provider: &str) -> String {
    if let Some(source) = auth.external_setup_source(provider)
        && !auth.has_stored_credential(provider)
    {
        return format!("Auto-detected from {source}");
    }

    let status = auth.credential_status(provider);
    format_credential_status(&status)
}

fn collect_extension_oauth_providers(
    available_models: &[ModelEntry],
    registered_extension_bindings: &[ExtensionProviderBinding],
) -> Vec<String> {
    let mut providers = registered_extension_bindings
        .iter()
        .filter(|binding| binding.oauth_config.is_some())
        .map(|binding| {
            let provider = binding.provider.as_str();
            crate::provider_metadata::canonical_provider_id(provider)
                .unwrap_or(provider)
                .to_string()
        })
        .collect::<Vec<_>>();
    providers.extend(
        available_models
            .iter()
            .filter(|entry| entry.oauth_config.is_some())
            .map(|entry| {
                let provider = entry.model.provider.as_str();
                crate::provider_metadata::canonical_provider_id(provider)
                    .unwrap_or(provider)
                    .to_string()
            }),
    );

    providers.retain(|provider| {
        !BUILTIN_LOGIN_PROVIDERS
            .iter()
            .any(|(builtin, _)| provider == builtin)
    });
    providers.sort_unstable();
    providers.dedup();
    providers
}

pub(super) fn extension_oauth_config_for_provider(
    available_models: &[ModelEntry],
    registered_extension_bindings: &[ExtensionProviderBinding],
    provider: &str,
) -> Option<crate::models::OAuthConfig> {
    registered_extension_bindings
        .iter()
        .find_map(|binding| {
            let registered_provider = binding.provider.as_str();
            let canonical = crate::provider_metadata::canonical_provider_id(registered_provider)
                .unwrap_or(registered_provider);
            if canonical.eq_ignore_ascii_case(provider) {
                binding.oauth_config.clone()
            } else {
                None
            }
        })
        .or_else(|| {
            available_models.iter().find_map(|entry| {
                let model_provider = entry.model.provider.as_str();
                let canonical = crate::provider_metadata::canonical_provider_id(model_provider)
                    .unwrap_or(model_provider);
                if canonical.eq_ignore_ascii_case(provider) {
                    entry.oauth_config.clone()
                } else {
                    None
                }
            })
        })
}

pub(super) fn registered_extension_provider_bindings(
    extensions: Option<&ExtensionManager>,
) -> crate::error::Result<Vec<ExtensionProviderBinding>> {
    extensions.map_or_else(
        || Ok(Vec::new()),
        |manager| extension_provider_bindings(&manager.extension_providers()),
    )
}

fn append_provider_rows(output: &mut String, heading: &str, rows: &[(String, String, String)]) {
    let provider_width = rows
        .iter()
        .map(|(provider, _, _)| provider.len())
        .max()
        .unwrap_or("provider".len())
        .max("provider".len());
    let method_width = rows
        .iter()
        .map(|(_, method, _)| method.len())
        .max()
        .unwrap_or("method".len())
        .max("method".len());

    let _ = writeln!(output, "{heading}:");
    let _ = writeln!(
        output,
        "  {:<provider_width$}  {:<method_width$}  status",
        "provider", "method"
    );
    for (provider, method, status) in rows {
        let _ = writeln!(
            output,
            "  {provider:<provider_width$}  {method:<method_width$}  {status}"
        );
    }
}

pub(super) fn format_login_provider_listing(
    auth: &crate::auth::AuthStorage,
    available_models: &[ModelEntry],
    registered_extension_bindings: &[ExtensionProviderBinding],
) -> String {
    let mut output = String::from("Available login providers:\n\n");

    let mut built_in_rows: Vec<(String, String, String)> = BUILTIN_LOGIN_PROVIDERS
        .iter()
        .map(|(provider, method)| {
            (
                (*provider).to_string(),
                (*method).to_string(),
                format_provider_status(auth, provider),
            )
        })
        .collect();
    let mut api_key_rows: Vec<(String, String, String)> =
        crate::provider_metadata::PROVIDER_METADATA
            .iter()
            .filter(|meta| provider_supports_interactive_api_key_login(meta))
            .map(|meta| {
                let provider = meta.canonical_id.to_string();
                (
                    provider.clone(),
                    "API key".to_string(),
                    format_provider_status(auth, &provider),
                )
            })
            .collect();
    api_key_rows.sort_by(|left, right| left.0.cmp(&right.0));
    built_in_rows.extend(api_key_rows);
    append_provider_rows(&mut output, "Built-in", &built_in_rows);

    let extension_providers =
        collect_extension_oauth_providers(available_models, registered_extension_bindings);
    if !extension_providers.is_empty() {
        let extension_rows: Vec<(String, String, String)> = extension_providers
            .iter()
            .map(|provider| {
                (
                    provider.clone(),
                    "OAuth".to_string(),
                    format_provider_status(auth, provider),
                )
            })
            .collect();
        output.push('\n');
        append_provider_rows(&mut output, "Extension providers", &extension_rows);
    }

    output.push_str("\nUsage: /login <provider>");
    output
}

pub(super) fn format_startup_oauth_hint(auth: &crate::auth::AuthStorage) -> String {
    let mut output = String::new();
    output.push_str("  No provider credentials were detected.\n");
    output.push_str("  Connect one of these providers:\n");
    for (provider, label) in STARTUP_PRIORITY_OAUTH_PROVIDERS {
        let status = format_provider_status(auth, provider);
        let _ = writeln!(output, "  - {provider} ({label}): {status}");
    }
    output.push_str("  Use /login <provider> to connect or refresh credentials.\n");
    output.push_str("  Use /login to see all providers and auth methods.");
    output
}

pub(super) fn should_show_startup_oauth_hint(auth: &crate::auth::AuthStorage) -> bool {
    let has_any_credential = crate::provider_metadata::PROVIDER_METADATA
        .iter()
        .map(|meta| meta.canonical_id)
        .any(|provider| {
            auth.has_stored_credential(provider)
                || auth.external_setup_source(provider).is_some()
                || auth.resolve_api_key(provider, None).is_some()
        });
    if has_any_credential {
        return false;
    }

    STARTUP_PRIORITY_OAUTH_PROVIDERS
        .iter()
        .all(|(provider, _)| {
            auth.resolve_api_key(provider, None).is_none()
                && !auth.has_stored_credential(provider)
                && auth.external_setup_source(provider).is_none()
        })
}

pub fn strip_thinking_level_suffix(pattern: &str) -> &str {
    let Some((prefix, suffix)) = pattern.rsplit_once(':') else {
        return pattern;
    };
    match suffix.to_ascii_lowercase().as_str() {
        "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max" => prefix,
        _ => pattern,
    }
}

/// Put `text` on the system clipboard, falling back to a private temp file,
/// and return the sentence describing what happened.
///
/// Free rather than a `PiApp` method because the ftui stack runs the same
/// `/copy` (bd-cv653): the feature gating, the 0600 fallback file and the
/// exact wording of each outcome must not exist twice. The wording is the
/// charmed stack's, unchanged, so the two stacks report a copy identically.
pub fn copy_text_to_clipboard(text: &str) -> String {
    fn write_fallback(text: &str) -> std::io::Result<std::path::PathBuf> {
        use std::io::Write;
        let dir = std::env::temp_dir();
        let filename = format!("pi_copy_{}.txt", Utc::now().timestamp_millis());
        // ubs:ignore filename is a literal plus a timestamp, never external input
        let path = dir.join(filename);

        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }

        let mut file = options.open(&path)?;
        file.write_all(text.as_bytes())?;

        Ok(path)
    }

    match set_system_clipboard_text(text) {
        Ok(()) => String::from("Copied to clipboard"),
        Err(error) => match write_fallback(text) {
            Ok(path) => format!(
                "Clipboard support is disabled or unavailable ({error}). Wrote to {}",
                path.display()
            ),
            Err(io_error) => format!(
                "Clipboard support is disabled or unavailable ({error}); also failed to write fallback file: {io_error}"
            ),
        },
    }
}

/// Copy without creating a fallback file. Sharing a gist uses this path so a
/// clipboard failure doesn't leave an extra copy of its secret URL on disk.
pub(super) fn set_system_clipboard_text(text: &str) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        // CF_UNICODETEXT is NUL-terminated. Preserve the whole selection in
        // the caller's fallback rather than reporting a partial copy.
        if text.contains('\0') {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Windows clipboard text contains an embedded NUL",
            ));
        }
        clipboard_win::set_clipboard_string(text)
            .map_err(|error| std::io::Error::other(error.to_string()))
    }

    #[cfg(not(windows))]
    {
        if running_under_wsl() && copy_via_clip_exe(text).is_ok() {
            return Ok(());
        }
        #[cfg(feature = "clipboard")]
        {
            ArboardClipboard::new()
                .and_then(|mut clipboard| clipboard.set_text(text))
                .map_err(std::io::Error::other)
        }
        #[cfg(not(feature = "clipboard"))]
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "no system clipboard backend available",
        ))
    }
}

/// Native full builds use arboard directly. WSL and native Windows TUI builds
/// without the optional image backend can read images via Windows PowerShell.
pub fn windows_clipboard_images_use_powershell() -> bool {
    if cfg!(windows) {
        return !cfg!(all(feature = "clipboard", feature = "image-resize"));
    }
    running_under_wsl()
}

fn running_under_wsl() -> bool {
    wsl_detected(
        std::env::var_os("WSL_DISTRO_NAME").is_some() || std::env::var_os("WSL_INTEROP").is_some(),
        std::fs::read_to_string("/proc/sys/kernel/osrelease")
            .ok()
            .as_deref(),
    )
}

fn wsl_detected(wsl_env: bool, kernel_release: Option<&str>) -> bool {
    wsl_env
        || kernel_release.is_some_and(|release| release.to_ascii_lowercase().contains("microsoft"))
}

/// What `clip.exe` is fed: UTF-16LE with a byte-order mark. Plain UTF-8 is
/// read in the console code page and garbles anything non-ASCII.
#[cfg(any(not(windows), test))]
fn clip_exe_payload(text: &str) -> Vec<u8> {
    let mut bytes = vec![0xFF, 0xFE];
    for unit in text.encode_utf16() {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    bytes
}

/// Put `text` on the Windows clipboard from inside WSL.
#[cfg(not(windows))]
fn copy_via_clip_exe(text: &str) -> std::io::Result<()> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut command = Command::new("clip.exe");
    command
        .env_remove("OSC7577_TOKEN")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let mut child = crate::tools::guard_process_spawn(|| command.spawn())?;
    let write_result = child
        .stdin
        .take()
        .map_or(Ok(()), |mut stdin| stdin.write_all(&clip_exe_payload(text)));
    let status = child.wait()?;
    write_result?;
    if status.success() {
        Ok(())
    } else {
        Err(std::io::Error::other(format!(
            "clip.exe exited with {status}"
        )))
    }
}

pub fn parse_scoped_model_patterns(args: &str) -> Vec<String> {
    args.split(|c: char| c == ',' || c.is_whitespace())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect()
}

pub fn model_entry_matches(left: &ModelEntry, right: &ModelEntry) -> bool {
    // Entries already carry their resolved provider identity. Canonicalizing
    // them here hides separately declared providers from switching/cycling.
    left.model
        .provider
        .trim()
        .eq_ignore_ascii_case(right.model.provider.trim())
        && left.model.id.eq_ignore_ascii_case(&right.model.id)
}

pub(super) fn resolve_model_key_with_auth(
    auth: &crate::auth::AuthStorage,
    entry: &ModelEntry,
) -> Option<String> {
    normalize_api_key_opt(auth.resolve_api_key(&entry.model.provider, None))
        .or_else(|| normalize_api_key_opt(entry.api_key.clone()))
}

pub(super) fn load_runtime_auth(
    cwd: &std::path::Path,
) -> crate::error::Result<crate::auth::AuthStorage> {
    let auth_path = crate::config::Config::auth_path();
    let mut auth = crate::auth::AuthStorage::load(auth_path)?;
    auth.set_command_working_directory(cwd)?;
    Ok(auth)
}

pub(super) fn create_runtime_provider(
    entry: &ModelEntry,
    extensions: Option<&crate::extensions::ExtensionManager>,
    cwd: &std::path::Path,
) -> crate::error::Result<std::sync::Arc<dyn crate::provider::Provider>> {
    // Match load_runtime_auth's file identity without requiring a successful
    // read now. A provider-owned reload must retain the workspace even if the
    // file was unavailable during model selection and becomes readable later.
    let mut auth = crate::auth::AuthStorage::empty_at(crate::config::Config::auth_path());
    auth.set_command_working_directory(cwd)?;
    providers::create_provider_with_auth(entry, extensions, Some(&auth))
}

pub(super) fn resolve_model_key_from_default_auth(
    entry: &ModelEntry,
    cwd: &std::path::Path,
) -> Option<String> {
    load_runtime_auth(cwd)
        .ok()
        .and_then(|auth| resolve_model_key_with_auth(&auth, entry))
        .or_else(|| normalize_api_key_opt(entry.api_key.clone()))
}

fn session_thinking_level(
    session: &crate::session::Session,
) -> Option<crate::model::ThinkingLevel> {
    session
        .effective_thinking_level_for_current_path()
        .as_deref()
        .and_then(|value| value.parse::<crate::model::ThinkingLevel>().ok())
}

fn model_entry_event_payload(entry: &ModelEntry) -> Value {
    json!({
        "id": entry.model.id.clone(),
        "name": entry.model.name.clone(),
        "provider": entry.model.provider.clone(),
        "api": entry.model.api.clone(),
        "baseUrl": entry.model.base_url.clone(),
        "contextWindow": entry.model.context_window,
        "maxTokens": entry.model.max_tokens,
        "input": &entry.model.input,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SessionThinkingSyncPlan {
    effective: crate::model::ThinkingLevel,
    thinking_changed: bool,
    persist_needed: bool,
}

fn plan_session_thinking_sync(
    session_thinking: Option<&str>,
    current_thinking: crate::model::ThinkingLevel,
    target_entry: &ModelEntry,
) -> SessionThinkingSyncPlan {
    let parsed_session_thinking = session_thinking.and_then(|raw| {
        raw.parse::<crate::model::ThinkingLevel>().map_or_else(
            |_| {
                tracing::warn!("Ignoring invalid session thinking level: {raw}");
                None
            },
            Some,
        )
    });
    let requested_thinking = parsed_session_thinking.unwrap_or(current_thinking);
    let effective = target_entry.clamp_thinking_level(requested_thinking);
    let thinking_changed = effective != current_thinking;
    let persist_needed = if session_thinking.is_some() {
        parsed_session_thinking != Some(effective)
    } else {
        thinking_changed
    };

    SessionThinkingSyncPlan {
        effective,
        thinking_changed,
        persist_needed,
    }
}

pub fn resolve_scoped_model_entries(
    patterns: &[String],
    available_models: &[ModelEntry],
) -> Result<Vec<ModelEntry>, String> {
    let mut resolved: Vec<ModelEntry> = Vec::new();

    for pattern in patterns {
        let raw_pattern = strip_thinking_level_suffix(pattern);
        let is_glob =
            raw_pattern.contains('*') || raw_pattern.contains('?') || raw_pattern.contains('[');

        if is_glob {
            let glob = Pattern::new(&raw_pattern.to_lowercase())
                .map_err(|err| format!("Invalid model pattern \"{pattern}\": {err}"))?;

            for entry in available_models {
                let full_id = format!("{}/{}", entry.model.provider, entry.model.id);
                let full_id_lower = full_id.to_lowercase();
                let id_lower = entry.model.id.to_lowercase();

                if (glob.matches(&full_id_lower) || glob.matches(&id_lower))
                    && !resolved
                        .iter()
                        .any(|existing| model_entry_matches(existing, entry))
                {
                    resolved.push(entry.clone());
                }
            }
            continue;
        }

        for entry in available_models {
            let full_id = format!("{}/{}", entry.model.provider, entry.model.id);
            if raw_pattern.eq_ignore_ascii_case(&full_id)
                || raw_pattern.eq_ignore_ascii_case(&entry.model.id)
            {
                if !resolved
                    .iter()
                    .any(|existing| model_entry_matches(existing, entry))
                {
                    resolved.push(entry.clone());
                }
                break;
            }
        }
    }

    resolved.sort_by(|a, b| {
        let left = format!("{}/{}", a.model.provider, a.model.id);
        let right = format!("{}/{}", b.model.provider, b.model.id);
        left.cmp(&right)
    });

    Ok(resolved)
}

pub(super) const fn kind_rank(kind: &DiagnosticKind) -> u8 {
    match kind {
        DiagnosticKind::Warning => 0,
        DiagnosticKind::Collision => 1,
    }
}

pub(super) fn format_resource_diagnostics(
    label: &str,
    diagnostics: &[ResourceDiagnostic],
) -> (String, usize) {
    let mut ordered: Vec<&ResourceDiagnostic> = diagnostics.iter().collect();
    ordered.sort_by(|a, b| {
        a.path
            .cmp(&b.path)
            .then_with(|| kind_rank(&a.kind).cmp(&kind_rank(&b.kind)))
            .then_with(|| a.message.cmp(&b.message))
    });

    let mut out = String::new();
    let _ = writeln!(out, "{label}:");
    for diag in ordered {
        let kind = match diag.kind {
            DiagnosticKind::Warning => "warning",
            DiagnosticKind::Collision => "collision",
        };
        let _ = write!(out, "- {kind}: {} ({})", diag.message, diag.path.display());
        if let Some(collision) = &diag.collision {
            let _ = write!(
                out,
                " [winner: {} loser: {}]",
                collision.winner_path.display(),
                collision.loser_path.display()
            );
        }
        out.push('\n');
    }
    (out, diagnostics.len())
}

fn build_reload_diagnostics(
    models_error: Option<String>,
    resources: &ResourceLoader,
) -> (Option<String>, usize) {
    let mut sections = Vec::new();
    let mut count = 0usize;

    if let Some(err) = models_error {
        count = count.saturating_add(1);
        sections.push(format!("models.json:\n{err}"));
    }

    let mut resource_sections = Vec::new();
    let (skills_text, skills_count) =
        format_resource_diagnostics("Skills", resources.skill_diagnostics());
    if skills_count > 0 {
        resource_sections.push(skills_text);
        count = count.saturating_add(skills_count);
    }

    let (prompts_text, prompts_count) =
        format_resource_diagnostics("Prompts", resources.prompt_diagnostics());
    if prompts_count > 0 {
        resource_sections.push(prompts_text);
        count = count.saturating_add(prompts_count);
    }

    let (themes_text, themes_count) =
        format_resource_diagnostics("Themes", resources.theme_diagnostics());
    if themes_count > 0 {
        resource_sections.push(themes_text);
        count = count.saturating_add(themes_count);
    }

    if !resource_sections.is_empty() {
        sections.push(format!(
            "Resource diagnostics:\n{}",
            resource_sections.join("\n")
        ));
    }

    if sections.is_empty() {
        (None, 0)
    } else {
        (
            Some(format!("Reload diagnostics:\n\n{}", sections.join("\n\n"))),
            count,
        )
    }
}

/// Expand a leading `~`/`~/` to `$HOME` for /add-dir and /remove-dir.
/// `Path::join` on an absolute component replaces the base, so the slash
/// must be stripped before joining.
fn expand_home_path(raw: &str) -> std::path::PathBuf {
    let Ok(home) = std::env::var("HOME") else {
        return std::path::PathBuf::from(raw);
    };
    if raw == "~" {
        return std::path::PathBuf::from(home);
    }
    raw.strip_prefix("~/").map_or_else(
        || std::path::PathBuf::from(raw),
        |rest| std::path::PathBuf::from(home).join(rest),
    )
}

impl PiApp {
    /// Thinking level for a session started with `/new`: the configured
    /// default clamped to the current model, exactly as launch resolution
    /// does (issue #197 — this used to be hard-coded to `Off`, so a
    /// `defaultThinkingLevel: max` setup showed "[thinking: off]" after
    /// every `/new` even though thinking still ran).
    pub(super) fn new_session_thinking_level(&self) -> ThinkingLevel {
        let configured = self
            .config
            .default_thinking_level
            .as_deref()
            .and_then(|level| level.parse::<ThinkingLevel>().ok());
        self.model_entry
            .clamp_thinking_level(configured.unwrap_or(ThinkingLevel::XHigh))
    }

    pub(super) fn schedule_credential_sync(
        &mut self,
        provider: String,
        auth_path: PathBuf,
        status_prefix: String,
    ) -> Option<Cmd> {
        let request_id = uuid::Uuid::new_v4().to_string();
        self.pending_credential_sync = Some(PendingCredentialSync {
            id: request_id.clone(),
            provider,
            auth_path,
            origin: self.session_action_admission.capture_origin(),
            status_prefix,
        });
        self.handle_pi_message(PiMsg::CredentialUpdated { request_id })
    }

    /// Retain admission until the latest auth file reaches the SDK. Exhausting
    /// UI retries must never make a revoked cached key usable by the next turn.
    pub(super) fn sync_active_provider_credentials(
        &mut self,
        recover_model: bool,
    ) -> CredentialSyncOutcome {
        let Some(request) = self.pending_credential_sync.clone() else {
            return CredentialSyncOutcome::Applied;
        };
        if self.agent_state != AgentState::Idle || self.model_selection.is_some() {
            return CredentialSyncOutcome::Busy;
        }
        let Ok(mut agent) = self.agent.try_lock() else {
            return CredentialSyncOutcome::Busy;
        };
        // Reload strictly after acquiring the owner: an older deferred logout
        // must not publish credentials from before a more recent login or
        // removal, and a malformed auth file must fail closed instead of being
        // silently replaced with an empty credential store.
        let auth = crate::auth::AuthStorage::load_strict(request.auth_path.clone()).and_then(
            |mut auth| {
                auth.set_command_working_directory(&self.cwd)?;
                Ok(auth)
            },
        );
        let auth = match auth {
            Ok(auth) => auth,
            Err(error) => {
                drop(agent);
                if self
                    .session_action_admission
                    .origin_source()
                    .accepts(&request.origin)
                {
                    self.status_message = Some(format!(
                        "{} Could not refresh credentials: {error}. Input is retained until credentials can be refreshed.",
                        request.status_prefix
                    ));
                }
                return CredentialSyncOutcome::Blocked;
            }
        };
        // The SDK distinguishes stored credentials from inline/CLI keys. Its
        // registry cannot offer a logged-out provider using a stale picker key.
        agent.handle.adopt_auth_storage(auth);
        let resolved_key = agent.stream_options().api_key.clone();
        let active = agent
            .handle
            .session()
            .current_model_entry()
            .unwrap_or_else(|| self.model_entry.clone());
        let registry = agent.handle.session().model_registry_snapshot();
        drop(agent);
        if !self
            .session_action_admission
            .origin_source()
            .accepts(&request.origin)
        {
            // Auth is global, but an old action cannot select a new session's
            // model or claim its draft, queue, status, or foreground owner.
            self.pending_credential_sync = None;
            return CredentialSyncOutcome::Applied;
        }
        if model_entry_matches(&active, &self.model_entry) {
            self.model_entry.api_key.clone_from(&resolved_key);
            if let Ok(mut shared) = self.model_entry_shared.lock() {
                shared.api_key.clone_from(&resolved_key);
            }
        }
        if normalize_api_key_opt(resolved_key).is_some()
            || !model_requires_configured_credential(&active)
        {
            self.pending_credential_sync = None;
            self.status_message = Some(request.status_prefix);
            return CredentialSyncOutcome::Applied;
        }
        if !recover_model {
            // Picker/role resolution needs fresh credentials, but inspecting
            // choices is not a replacement. Keep turn admission until a ready
            // model is installed or a durable selection takes ownership.
            return CredentialSyncOutcome::Applied;
        }
        let candidates = registry
            .map_err(|error| error.to_string())
            .and_then(|registry| {
                registry
                    .ok_or_else(|| "Model catalog unavailable; try again".to_string())
                    .map(|registry| self.auth_recovery_model_choices(&registry))
            });
        let started = match candidates {
            Ok(candidates) => {
                self.auto_switch_to_authenticated_model(&candidates, &request.provider)
            }
            Err(error) => {
                self.status_message = Some(format!("Automatic model recovery failed: {error}"));
                false
            }
        };
        if let Some(status) = self.status_message.take() {
            self.status_message = Some(format!("{} {status}", request.status_prefix));
        }
        if started {
            self.pending_credential_sync = None;
            if let Some(selection) = self.model_selection.as_mut() {
                let recovery = selection.status_prefix.take().unwrap_or_default();
                selection.status_prefix = Some(format!("{} {recovery}", request.status_prefix));
            }
            CredentialSyncOutcome::Applied
        } else {
            CredentialSyncOutcome::Blocked
        }
    }

    pub(super) fn ensure_pending_credentials_ready(&mut self) -> bool {
        if self.pending_credential_sync.is_none() {
            return true;
        }
        match self.sync_active_provider_credentials(true) {
            CredentialSyncOutcome::Applied => self.model_selection.is_none(),
            CredentialSyncOutcome::Busy => {
                self.status_message = Some(
                    "Credentials are waiting for the current operation; your input is retained"
                        .to_string(),
                );
                false
            }
            CredentialSyncOutcome::Blocked => false,
        }
    }

    fn auth_recovery_model_choices(
        &self,
        registry: &crate::models::ModelRegistry,
    ) -> Vec<ModelEntry> {
        // The launcher retains effective CLI/workspace/global patterns here,
        // including an explicit empty override. Embedders without this setting
        // can still supply an already admitted scope.
        let patterns = self.config.enabled_models.as_deref().unwrap_or_default();
        let candidates = if !patterns.is_empty() {
            crate::app::resolve_model_scope(patterns, registry, true)
                .into_iter()
                .map(|scoped| scoped.model)
                .collect()
        } else if self.config.enabled_models.is_none() && !self.model_scope.is_empty() {
            registry
                .refresh_model_choices(&self.model_scope, false)
                .into_iter()
                .cloned()
                .collect()
        } else {
            registry
                .refresh_model_choices(&self.available_models, true)
                .into_iter()
                .cloned()
                .collect()
        };
        crate::app::model_choices_for_workspace(candidates, &self.config, &self.cwd)
            .into_iter()
            .filter(crate::models::model_entry_is_ready)
            .collect()
    }

    /// Recovery transfers ownership to the durable /model transaction. Keep
    /// the old provider until the replacement saves, including local models
    /// and providers that resolve their credentials when making a request.
    fn auto_switch_to_authenticated_model(
        &mut self,
        candidates: &[ModelEntry],
        preferred_provider: &str,
    ) -> bool {
        let preferred = normalize_auth_provider_input(preferred_provider);
        let next = candidates
            .iter()
            .find(|entry| {
                normalize_auth_provider_input(&entry.model.provider) == preferred
                    && !model_entry_matches(entry, &self.model_entry)
            })
            .or_else(|| {
                candidates
                    .iter()
                    .find(|entry| !model_entry_matches(entry, &self.model_entry))
            })
            .cloned();
        let Some(next) = next else {
            self.status_message = Some(format!(
                "Active model {}/{} is no longer authenticated. No ready model is allowed by the current scope and provider settings. Run /login <provider> or /model <provider/model>; input is retained.",
                self.model_entry.model.provider, self.model_entry.model.id
            ));
            return false;
        };
        let previous_id = format!(
            "{}/{}",
            self.model_entry.model.provider, self.model_entry.model.id
        );
        if let Err(error) = self.request_manual_model_selection(&next, "auth-sync") {
            self.status_message = Some(format!(
                "Auto-switch from {previous_id} aborted: {error}. Use /model <provider/model> to pick one manually."
            ));
            return false;
        }
        if let Some(request) = self.model_selection.as_mut() {
            request.status_prefix = Some(format!(
                "{previous_id} can no longer authenticate; selected an available replacement."
            ));
        }
        self.status_message = Some(format!(
            "{previous_id} can no longer authenticate; saving replacement {}...",
            next.model.display_label()
        ));
        true
    }

    /// Admit one explicit selection without replacing live state before its
    /// save commits. Keep the editor draft and other foreground owners intact.
    pub(super) fn request_manual_model_selection(
        &mut self,
        next: &ModelEntry,
        source: &str,
    ) -> Result<(), String> {
        if source != "auth-sync"
            && self.pending_credential_sync.is_some()
            && self.sync_active_provider_credentials(false) != CredentialSyncOutcome::Applied
        {
            return Err(self
                .status_message
                .clone()
                .unwrap_or_else(|| "Credentials are still waiting to refresh".to_string()));
        }
        let result = self.request_manual_selection(Some(next), None, source);
        if result.is_ok() {
            self.pending_credential_sync = None;
        }
        result
    }

    pub(super) fn request_manual_thinking_selection(
        &mut self,
        level: ThinkingLevel,
    ) -> Result<(), String> {
        self.request_manual_selection(None, Some(level), "thinking")
    }

    fn request_manual_selection(
        &mut self,
        next: Option<&ModelEntry>,
        thinking_only: Option<ThinkingLevel>,
        source: &str,
    ) -> Result<(), String> {
        if self.agent_state != AgentState::Idle || self.model_selection.is_some() {
            return Err("Cannot switch models while another request is active".to_string());
        }
        let cx = Cx::current().unwrap_or_else(Cx::for_request);
        if cx.is_cancel_requested() {
            return Err("Cancelled: no model selection was started".to_string());
        }
        let mut agent = OwnedMutexGuard::try_lock(Arc::clone(&self.agent))
            .map_err(|_| "Agent busy; try again".to_string())?;
        agent
            .handle
            .session()
            .ensure_provider_reentry_allowed()
            .map_err(|error| error.to_string())?;
        let previous = agent
            .handle
            .session()
            .current_model_entry()
            .unwrap_or_else(|| self.model_entry.clone());
        if thinking_only.is_some() && previous.has_fixed_reasoning() {
            return Err(
                "This model uses fixed reasoning (always on); its effort cannot be changed"
                    .to_string(),
            );
        }
        let next = next.cloned().unwrap_or_else(|| previous.clone());
        if thinking_only.is_none() {
            agent
                .handle
                .session()
                .ensure_manual_model_credentials(&next)?;
        }
        let owner_session_id = self
            .session
            .try_lock()
            .map_err(|_| "Session busy; try again".to_string())?
            .header
            .id
            .clone();
        if self.displayed_session_id.as_deref() != Some(owner_session_id.as_str()) {
            return Err("Session display is catching up; try again".to_string());
        }
        let request = ManualModelSelection {
            id: uuid::Uuid::new_v4().to_string(),
            owner_session_id,
            origin: self.session_action_admission.capture_origin(),
            previous,
            selected: next.clone(),
            thinking_only,
            source: source.to_string(),
            status_prefix: None,
        };
        let request_id = request.id.clone();
        let origin = request.origin.clone();
        let provider = next.model.provider.clone();
        let model = next.model.id.clone();
        let event_tx = self.event_tx.clone();
        self.model_selection = Some(request);
        if let Err(error) = self
            .runtime_handle
            .try_spawn_with_cx(move |_task_cx| async move {
                let result = if let Some(level) = thinking_only {
                    agent
                        .handle
                        .session_mut()
                        .set_thinking_level_from_origin(level, &origin)
                        .await
                } else {
                    agent
                        .handle
                        .set_model_from_origin(&provider, &model, &origin)
                        .await
                };
                let error = result.err().map(|error| error.to_string());
                if error.is_none() {
                    // Retire restoration only after the durable choice commits.
                    if thinking_only.is_none() {
                        agent.plan_state().take_previous_model();
                    }
                    agent.plans.forget_model_restore();
                }
                drop(agent);
                enqueue_pi_event(
                    &event_tx,
                    &Cx::for_request(),
                    PiMsg::ModelSelectionFinished { request_id, error },
                )
                .await;
            })
        {
            self.model_selection = None;
            return Err(format!("Could not start model selection: {error}"));
        }
        self.status_message = Some(thinking_only.map_or_else(
            || format!("Switching model to {}...", next.model.display_label()),
            |level| format!("Setting thinking level to {level}..."),
        ));
        Ok(())
    }

    #[cfg(test)]
    pub(super) async fn settle_model_selection_for_test(
        &mut self,
        events: &mut mpsc::Receiver<PiMsg>,
    ) -> Option<String> {
        let cx = Cx::for_testing();
        let event = asupersync::time::timeout(
            asupersync::time::wall_now(),
            std::time::Duration::from_secs(10),
            events.recv(&cx),
        )
        .await
        .expect("model selection completes")
        .expect("model selection event channel stays open");
        let PiMsg::ModelSelectionFinished { error, .. } = &event else {
            panic!("unexpected event while selecting a model: {event:?}");
        };
        let error = error.clone();
        assert!(self.handle_pi_message(event).is_none());
        assert!(self.model_selection.is_none());
        error
    }

    #[cfg(test)]
    pub(super) fn switch_active_model(
        &mut self,
        next: &ModelEntry,
        provider_impl: std::sync::Arc<dyn crate::provider::Provider>,
        resolved_key_opt: Option<&str>,
        source: &str,
    ) -> Result<(), String> {
        let previous_entry = self.model_entry.clone();
        let Ok(mut agent_guard) = self.agent.try_lock() else {
            return Err("Agent busy; try again".to_string());
        };
        agent_guard
            .handle
            .session()
            .ensure_provider_reentry_allowed()
            .map_err(|error| error.to_string())?;
        let Ok(mut session_guard) = self.session.try_lock() else {
            return Err("Session busy; try again".to_string());
        };
        let resolved_key_opt = resolved_key_opt.map(str::to_string);

        let current_thinking = agent_guard
            .stream_options()
            .thinking_level
            .unwrap_or_default();
        let next_thinking = next.clamp_thinking_level(current_thinking);
        let previous_thinking = session_thinking_level(&session_guard);

        agent_guard
            .handle
            .session_mut()
            .invalidate_background_compaction();
        agent_guard.set_provider(provider_impl);
        agent_guard.set_tool_call_dialect(next.tool_call_dialect());
        agent_guard.set_keyword_model(next);
        agent_guard.set_model_accepts_images(
            next.model
                .input
                .contains(&crate::provider::InputType::Image),
        );
        let stream_options = agent_guard.stream_options_mut();
        stream_options.api_key.clone_from(&resolved_key_opt);
        stream_options.headers.clone_from(&next.headers);
        // Pick up the new model's configured output cap so an interactive
        // model switch honors its registry `maxTokens` instead of carrying
        // over the previous model's limit.
        stream_options.max_tokens = Some(next.model.max_tokens);
        stream_options.thinking_level = Some(next_thinking);
        if next.model.context_window > 0 {
            agent_guard
                .handle
                .session_mut()
                .set_compaction_context_window(next.model.context_window);
        }
        agent_guard
            .handle
            .session()
            .refresh_extension_completion_host_state();

        session_guard.header.provider = Some(next.model.provider.clone());
        session_guard.header.model_id = Some(next.model.id.clone());
        session_guard.append_model_change(next.model.provider.clone(), next.model.id.clone());
        session_guard.header.thinking_level = Some(next_thinking.to_string());
        if previous_thinking != Some(next_thinking) {
            session_guard.append_thinking_level_change(next_thinking.to_string());
        }

        drop(session_guard);
        drop(agent_guard);
        self.spawn_save_session();

        self.model_entry = next.clone();
        if let Ok(mut guard) = self.model_entry_shared.lock() {
            *guard = next.clone();
        }
        self.model = format!("{}/{}", next.model.provider, next.model.id);
        self.dispatch_model_select_event(next, Some(&previous_entry), source);
        Ok(())
    }

    pub(super) fn dispatch_model_select_event(
        &self,
        next: &ModelEntry,
        previous: Option<&ModelEntry>,
        source: &str,
    ) {
        let Some(manager) = self.extensions.clone() else {
            return;
        };
        // gh #167: bump the ctx generation before dispatching so the
        // model_select handler (and every later event) sees the fresh
        // ctx.model instead of a payload cached for the previous model.
        manager.set_current_model(
            Some(next.model.provider.clone()),
            Some(next.model.id.clone()),
        );
        let runtime_handle = self.runtime_handle.clone();
        let source = match source {
            "selector" | "command" => "set",
            other => other,
        };
        let payload = json!({
            "model": model_entry_event_payload(next),
            "previousModel": previous.map(model_entry_event_payload),
            "source": source,
        });

        runtime_handle.spawn(async move {
            let _ = manager
                .dispatch_event(ExtensionEventName::ModelSelect, Some(payload))
                .await;
        });
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn sync_runtime_selection_from_session_header(&mut self) -> Result<(), String> {
        if !self.ensure_pending_credentials_ready() {
            return Err(self
                .status_message
                .clone()
                .unwrap_or_else(|| "Credentials are still waiting to refresh".to_string()));
        }
        let previous_entry = self.model_entry.clone();
        let Ok(mut agent_guard) = self.agent.try_lock() else {
            return Err("Agent busy; try again".to_string());
        };
        agent_guard
            .handle
            .session()
            .ensure_provider_reentry_allowed()
            .map_err(|error| error.to_string())?;
        let Ok(mut session_guard) = self.session.try_lock() else {
            return Err("Session busy; try again".to_string());
        };

        let session_model = session_guard.effective_model_for_current_path();
        let session_thinking = session_guard.effective_thinking_level_for_current_path();
        let registry = agent_guard
            .handle
            .session()
            .model_registry_snapshot()
            .map_err(|error| error.to_string())?;
        let find_entry = |provider: &str, model_id: &str| {
            registry.as_ref().map_or_else(
                || find_model_entry(&self.available_models, provider, model_id).cloned(),
                |registry| registry.find(provider, model_id),
            )
        };

        let (provider_id, model_id) = session_model.as_ref().map_or(
            (
                self.model_entry.model.provider.as_str(),
                self.model_entry.model.id.as_str(),
            ),
            |(provider, model)| (provider.as_str(), model.as_str()),
        );
        let target_entry = match find_entry(provider_id, model_id) {
            Some(entry) => entry,
            None if self
                .model_entry
                .model
                .provider
                .trim()
                .eq_ignore_ascii_case(provider_id.trim())
                && self.model_entry.model.id.eq_ignore_ascii_case(model_id) =>
            {
                // Native embedders may own a current model outside the
                // registry. The live snapshot distinguishes that case from
                // an extension model whose registration has been retired.
                agent_guard
                    .handle
                    .session()
                    .extension_model_catalog()
                    .snapshot()
                    .and_then(|catalog| catalog.resolve_selection(provider_id, model_id))
                    .map_err(|error| error.to_string())?;
                self.model_entry.clone()
            }
            None => {
                return Err(format!(
                    "Unable to switch provider/model to {provider_id}/{model_id}"
                ));
            }
        };

        let current_thinking = agent_guard
            .stream_options()
            .thinking_level
            .unwrap_or_default();
        let thinking_sync = plan_session_thinking_sync(
            session_thinking.as_deref(),
            current_thinking,
            &target_entry,
        );

        let provider = agent_guard.provider();
        let runtime_matches_target = find_entry(provider.name(), provider.model_id())
            .as_ref()
            .map_or_else(
                || {
                    provider
                        .name()
                        .trim()
                        .eq_ignore_ascii_case(target_entry.model.provider.trim())
                        && provider
                            .model_id()
                            .eq_ignore_ascii_case(&target_entry.model.id)
                },
                |entry| model_entry_matches(entry, &target_entry),
            );
        if !runtime_matches_target {
            let resolved_key_opt = target_entry
                .api_key
                .clone()
                .or_else(|| resolve_model_key_from_default_auth(&target_entry, &self.cwd));
            if model_requires_configured_credential(&target_entry) && resolved_key_opt.is_none() {
                return Err(format!(
                    "Missing credentials for provider {}. Run /login {}.",
                    target_entry.model.provider, target_entry.model.provider
                ));
            }

            let provider_impl =
                create_runtime_provider(&target_entry, self.extensions.as_ref(), &self.cwd)
                    .map_err(|err| err.to_string())?;
            agent_guard
                .handle
                .session_mut()
                .invalidate_background_compaction();
            agent_guard.set_provider(provider_impl);
            agent_guard
                .stream_options_mut()
                .api_key
                .clone_from(&resolved_key_opt);
        }
        // A registration can replace metadata without changing the identity.
        // Native admission owns transport revision checks and rebinding; this
        // synchronous UI refresh must not reinstall the old declared limits.
        let stream_options = agent_guard.stream_options_mut();
        stream_options.headers.clone_from(&target_entry.headers);
        stream_options.max_tokens = Some(target_entry.model.max_tokens);
        agent_guard.set_keyword_model(&target_entry);
        agent_guard.set_tool_call_dialect(target_entry.tool_call_dialect());
        agent_guard.set_model_accepts_images(
            target_entry
                .model
                .input
                .contains(&crate::provider::InputType::Image),
        );
        agent_guard.stream_options_mut().thinking_level = Some(thinking_sync.effective);
        if target_entry.model.context_window > 0 {
            agent_guard
                .handle
                .session_mut()
                .set_compaction_context_window(target_entry.model.context_window);
        } else {
            // A catalog refresh can retain the same provider/model identity
            // while withdrawing its window metadata, without set_provider.
            agent_guard.set_context_window_tokens(None);
        }
        agent_guard
            .handle
            .session()
            .refresh_extension_completion_host_state();
        drop(agent_guard);

        let persist_needed = if thinking_sync.persist_needed {
            let previous_thinking = session_thinking_level(&session_guard);
            session_guard.header.thinking_level = Some(thinking_sync.effective.to_string());
            if thinking_sync.thinking_changed && previous_thinking != Some(thinking_sync.effective)
            {
                session_guard.append_thinking_level_change(thinking_sync.effective.to_string());
            }
            true
        } else {
            false
        };
        drop(session_guard);

        let model_changed =
            session_model.is_some() && !model_entry_matches(&self.model_entry, &target_entry);
        self.model_entry = target_entry.clone();
        if let Ok(mut guard) = self.model_entry_shared.lock() {
            *guard = target_entry.clone();
        }
        self.model = format!("{}/{}", target_entry.model.provider, target_entry.model.id);

        if persist_needed {
            self.spawn_save_session();
        }

        if model_changed {
            self.dispatch_model_select_event(&target_entry, Some(&previous_entry), "restore");
        }

        Ok(())
    }

    /// Retiring the UI owner cancels network work and drops the callback
    /// server. Workers cannot prolong the listener's lifetime.
    pub(super) fn retire_login(&mut self) -> bool {
        let attempt = self.login_attempt.take();
        let pending = self.pending_oauth.take();
        let retired = attempt.is_some() || pending.is_some();
        drop(attempt);
        if retired {
            self.input.reset();
            self.input_mode = InputMode::SingleLine;
            self.set_input_height(3);
            self.agent_state = AgentState::Idle;
            self.input.focus();
        }
        retired
    }

    pub(super) fn begin_login_attempt(&mut self, auth_path: &Path) -> Option<String> {
        self.park_fork_draft();
        self.retire_login();
        let session_id = if let Ok(session) = self.session.try_lock() {
            session.header.id.clone()
        } else {
            self.status_message = Some("Session busy; try login again".to_string());
            return None;
        };
        let attempt = LoginAttempt::new(session_id, auth_path.to_path_buf());
        let id = attempt.id.clone();
        self.login_attempt = Some(attempt);
        Some(id)
    }

    pub(super) fn login_callback_poll_cmd(attempt_id: String) -> Cmd {
        Cmd::blocking(move || {
            std::thread::sleep(std::time::Duration::from_millis(25));
            Message::new(PiMsg::OAuthCallbackPoll { attempt_id })
        })
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn submit_oauth_code(
        &mut self,
        code_input: &str,
        pending: PendingOAuth,
    ) -> Option<Cmd> {
        let Some(attempt) = self.login_attempt.as_mut() else {
            return None;
        };
        if attempt.submitting {
            self.status_message = Some("Login is still running; Escape cancels it".to_string());
            return None;
        }
        let current_session = self
            .session
            .try_lock()
            .ok()
            .map(|session| session.header.id == attempt.session_id);
        match current_session {
            Some(true) => {}
            Some(false) => {
                self.retire_login();
                return None;
            }
            None => {
                self.status_message = Some("Session busy; submit login again".to_string());
                return None;
            }
        }
        attempt.submitting = true;
        // A manual code and a browser redirect must never race a second exchange.
        attempt.callback = None;
        let attempt_id = attempt.id.clone();
        let session_id = attempt.session_id.clone();
        let auth_path = attempt.auth_path.clone();
        let control = attempt.control.clone();
        let session = Arc::clone(&self.session);
        // Do not store OAuth codes in history or session.
        self.input.reset();
        self.input_mode = InputMode::SingleLine;
        self.set_input_height(3);

        self.agent_state = AgentState::Processing;
        self.scroll_to_bottom();

        let event_tx = self.event_tx.clone();
        let code_input = code_input.to_string();

        let runtime_handle = self.runtime_handle.clone();
        let task_cx = Cx::current().unwrap_or_else(Cx::for_request);
        runtime_handle.spawn(async move {
            let provider = pending.provider.clone();
            let signal = control.signal();
            let credential = match futures::future::select(
                Box::pin(signal.wait()),
                Box::pin(super::login_flow::obtain_credential(&pending, &code_input)),
            )
            .await
            {
                futures::future::Either::Left(_) => return,
                futures::future::Either::Right((result, _)) => result,
            };
            let credential = match credential {
                Ok(c) => c,
                Err((retry, error)) => {
                    let _ = crate::interactive::enqueue_pi_event(
                        &event_tx,
                        &task_cx,
                        PiMsg::LoginFinished {
                            attempt_id,
                            error: Some(error.to_string()),
                            retry,
                        },
                    )
                    .await;
                    return;
                }
            };

            let error = match persist_login_credential(
                session, session_id, auth_path, provider, credential, control, &task_cx,
            )
            .await
            {
                Ok(true) => None,
                Ok(false) => return,
                Err(error) => Some(error.to_string()),
            };
            let _ = crate::interactive::enqueue_pi_event(
                &event_tx,
                &task_cx,
                PiMsg::LoginFinished {
                    attempt_id,
                    error,
                    retry: false,
                },
            )
            .await;
        });

        None
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn submit_bash_command(
        &mut self,
        raw_message: &str,
        command: String,
        exclude_from_context: bool,
    ) -> Option<Cmd> {
        if self.bash_running {
            self.status_message = Some("A bash command is already running.".to_string());
            return None;
        }

        self.bash_running = true;
        self.agent_state = AgentState::ToolRunning;
        self.current_tool = Some("bash".to_string());
        let (abort_handle, abort_signal) = AbortHandle::new();
        // Escape can arrive before the worker is first polled. Publish the
        // same latched signal that will guard hook admission and shell spawn.
        self.abort_handle = Some(abort_handle);
        self.history.push(raw_message.to_string());

        self.input.reset();
        self.input_mode = InputMode::SingleLine;
        self.set_input_height(3);

        let event_tx = self.event_tx.clone();
        let session = Arc::clone(&self.session);
        let save_enabled = self.save_enabled;
        let cwd = self.cwd.clone();
        let shell_path = self.config.shell_path.clone();
        let command_prefix = self.config.shell_command_prefix.clone();
        let extensions = self.extensions.clone();
        let runtime_handle = self.runtime_handle.clone();
        let completion_runtime_handle = runtime_handle.clone();

        runtime_handle.spawn_with_cx(move |_command_cx| async move {
            let override_result = if abort_signal.is_aborted() {
                Err(crate::error::Error::Aborted)
            } else {
                match extensions {
                    Some(manager) => {
                        manager
                            .dispatch_user_bash(&command, exclude_from_context, &cwd)
                            .await
                    }
                    None => Ok(None),
                }
            };

            let result = match override_result {
                Ok(Some(result)) => Ok(result),
                Ok(None) => {
                    let mut abort_requested = || abort_signal.is_aborted();
                    crate::tools::run_bash_command_with_control_timeout(
                        &cwd,
                        shell_path.as_deref(),
                        command_prefix.as_deref(),
                        &command,
                        None,
                        crate::tools::BashRunControl {
                            abort_requested: &mut abort_requested,
                            drain_timeout: std::time::Duration::from_secs(5),
                        },
                    )
                    .await
                }
                Err(err) => Err(err),
            };
            match result {
                Ok(result) => {
                    let mut display = bash_execution_to_text(
                        &command,
                        &result.output,
                        result.exit_code,
                        result.cancelled,
                        result.truncated,
                        result.full_output_path.as_deref(),
                    );

                    // OMP's bash runner records the run and starts no turn:
                    // `!` output reaches the model with the next prompt, and
                    // `!!` output is kept in the session but never sent.
                    let mut extra = HashMap::new();
                    if let Some(capture) = &result.capture {
                        extra.insert("capture".to_string(), serde_json::json!(capture));
                    }
                    if exclude_from_context {
                        extra.insert("excludeFromContext".to_string(), Value::Bool(true));
                        display.push_str("\n\n[Output excluded from model context]");
                    }
                    let bash_message = SessionMessage::BashExecution {
                        command: command.clone(),
                        output: result.output,
                        exit_code: result.exit_code,
                        cancelled: Some(result.cancelled),
                        truncated: Some(result.truncated),
                        full_output_path: result.full_output_path,
                        timestamp: Some(Utc::now().timestamp_millis()),
                        extra,
                    };
                    spawn_bash_completion(
                        &completion_runtime_handle,
                        event_tx.clone(),
                        Some((Arc::clone(&session), bash_message, save_enabled)),
                        display,
                    );
                }
                Err(err) => {
                    let display = if matches!(err, crate::error::Error::Aborted) {
                        "Bash command cancelled".to_string()
                    } else {
                        format!("Bash command failed: {err}")
                    };
                    spawn_bash_completion(&completion_runtime_handle, event_tx, None, display);
                }
            }
        });

        None
    }

    pub(super) fn format_themes_list(&self) -> String {
        let mut names = Vec::new();
        names.push("dark".to_string());
        names.push("light".to_string());
        names.push("solarized".to_string());

        for path in Theme::discover_themes(&self.cwd) {
            if let Ok(theme) = Theme::load(&path) {
                names.push(theme.name);
            }
        }

        names.sort_by_key(|a| a.to_ascii_lowercase());
        names.dedup_by(|a, b| a.eq_ignore_ascii_case(b));

        let mut output = String::from("Available themes:\n");
        for name in names {
            let marker = if name.eq_ignore_ascii_case(&self.theme.name) {
                "* "
            } else {
                "  "
            };
            let _ = writeln!(output, "{marker}{name}");
        }
        output.push_str(
            "\nUse /theme <name> to switch, or /theme auto to match the terminal background",
        );
        output
    }

    pub(super) fn format_scoped_models_status(&self) -> String {
        let patterns = self.config.enabled_models.as_deref().unwrap_or(&[]);
        let scope_configured = !patterns.is_empty();

        let mut output = String::new();
        let current = format!(
            "{}/{}",
            self.model_entry.model.provider, self.model_entry.model.id
        );
        let _ = writeln!(output, "Current model: {current}");
        let _ = writeln!(output);

        if !scope_configured {
            let _ = writeln!(output, "Scoped models: (all models)");
            let _ = writeln!(output);
            output.push_str("Use /scoped-models <patterns> to scope Ctrl+P cycling.\n");
            output.push_str("Use /scoped-models clear to clear scope.\n");
            return output;
        }

        output.push_str("Scoped model patterns:\n");
        for pattern in patterns {
            let _ = writeln!(output, "  - {pattern}");
        }
        let _ = writeln!(output);

        output.push_str("Scoped models (matched):\n");
        if self.model_scope.is_empty() {
            output.push_str("  (none)\n");
        } else {
            let mut models = self
                .model_scope
                .iter()
                .map(|entry| format!("{}/{}", entry.model.provider, entry.model.id))
                .collect::<Vec<_>>();
            models.sort_by_key(|value| value.to_ascii_lowercase());
            models.dedup_by(|a, b| a.eq_ignore_ascii_case(b));
            for model in models {
                let _ = writeln!(output, "  - {model}");
            }
        }
        let _ = writeln!(output);

        output.push_str("Use /scoped-models clear to cycle all models.\n");
        output
    }

    pub(super) fn format_input_history(&self) -> String {
        let entries = self.history.entries();
        if entries.is_empty() {
            return "No input history yet.".to_string();
        }

        let mut output = String::from("Input history (most recent first):\n");
        for (idx, entry) in entries.iter().rev().take(50).enumerate() {
            let trimmed = entry.value.trim();
            if trimmed.is_empty() {
                continue;
            }
            let preview = trimmed.replace('\n', "\\n");
            let preview = preview.chars().take(120).collect::<String>();
            let _ = writeln!(output, "  {}. {preview}", idx + 1);
        }
        output
    }

    pub(super) fn format_session_info(&self, session: &Session) -> String {
        let file = session.path.as_ref().map_or_else(
            || "(not saved yet)".to_string(),
            |p| p.display().to_string(),
        );
        let name = session.get_name().unwrap_or_else(|| "-".to_string());
        let thinking = if self.model_entry.has_fixed_reasoning() {
            "fixed (always on)".to_string()
        } else {
            session
                .header
                .thinking_level
                .as_deref()
                .unwrap_or("off")
                .to_string()
        };

        let message_count = session
            .entries_for_current_path()
            .iter()
            .filter(|entry| matches!(entry, SessionEntry::Message(_)))
            .count();

        let total_tokens = self.total_usage.total_tokens;
        let total_cost = self.total_usage.cost.total;
        let cost_str = if total_cost > 0.0 {
            format!("${total_cost:.4}")
        } else {
            "$0.0000".to_string()
        };

        let mut info = format!(
            "Session info:\n  file: {file}\n  id: {id}\n  name: {name}\n  model: {model}\n  thinking: {thinking}\n  messageCount: {message_count}\n  tokens: {total_tokens}\n  cost: {cost_str}",
            id = session.header.id,
            model = session_model_line(&self.model_entry),
        );
        info.push_str("\n\n");
        info.push_str(&self.frame_timing.summary());
        info.push_str("\n\n");
        info.push_str(&self.memory_monitor.summary());
        info
    }

    /// Handle a slash command.
    #[allow(clippy::too_many_lines)]
    pub(super) fn handle_slash_command(&mut self, cmd: SlashCommand, args: &str) -> Option<Cmd> {
        if matches!(
            cmd,
            SlashCommand::Compact
                | SlashCommand::Plan
                | SlashCommand::Goal
                | SlashCommand::Prewalk
                | SlashCommand::Advisor
                | SlashCommand::Handoff
                | SlashCommand::Btw
                | SlashCommand::Tan
                | SlashCommand::Omfg
                | SlashCommand::Commit
                | SlashCommand::Review
                | SlashCommand::Rewind
                | SlashCommand::Retry
                | SlashCommand::Usage
        ) && !self.ensure_pending_credentials_ready()
        {
            return None;
        }
        if self.goal_invocation.is_some() && cmd != SlashCommand::Exit {
            self.status_message = Some(
                "Goal work is active; Escape pauses it. Your draft has been retained".to_string(),
            );
            return None;
        }
        self.retire_login();
        if cmd == SlashCommand::Thinking {
            return self.handle_slash_thinking(args);
        }
        // Clear input
        self.input.reset();

        match cmd {
            SlashCommand::Help => {
                self.messages.push(ConversationMessage {
                    role: MessageRole::System,
                    content: SlashCommand::help_text().to_string(),
                    thinking: None,
                    collapsed: false,
                });
                self.scroll_to_last_match("Available commands:");
                None
            }
            SlashCommand::Goal => self.handle_slash_goal(args),
            SlashCommand::Login => self.handle_slash_login(args),
            SlashCommand::Logout => self.handle_slash_logout(args),
            SlashCommand::Clear => {
                self.messages.clear();
                self.current_response.clear();
                self.current_thinking.clear();
                self.current_tool = None;
                self.pending_tool_output = None;
                self.abort_handle = None;
                self.autocomplete.close();
                self.message_render_cache.clear();
                self.status_message = Some("Conversation cleared".to_string());
                self.scroll_to_bottom();
                None
            }
            SlashCommand::Model => self.handle_slash_model(args),
            SlashCommand::Thinking => self.handle_slash_thinking(args),
            SlashCommand::Fast => self.handle_slash_fast(args),
            SlashCommand::ScopedModels => self.handle_slash_scoped_models(args),
            SlashCommand::Web => {
                let msg = "Browser companion (/web) requires FrankenTUI; restart without --classic (`pi web`)"
                    .to_string();
                self.status_message = Some(msg.clone());
                self.messages.push(ConversationMessage {
                    role: MessageRole::System,
                    content: msg,
                    thinking: None,
                    collapsed: false,
                });
                self.scroll_to_bottom();
                None
            }
            SlashCommand::Exit => Some(self.quit_cmd()),
            SlashCommand::History => {
                self.messages.push(ConversationMessage {
                    role: MessageRole::System,
                    content: self.format_input_history(),
                    thinking: None,
                    collapsed: false,
                });
                self.scroll_to_last_match("Input history");
                None
            }
            SlashCommand::Export => {
                if self.agent_state != AgentState::Idle {
                    self.status_message = Some("Cannot export while processing".to_string());
                    return None;
                }

                let (output_path, snapshot) = {
                    let Ok(session_guard) = self.session.try_lock() else {
                        self.status_message = Some("Session busy; try again".to_string());
                        return None;
                    };
                    let output_path = if args.trim().is_empty() {
                        self.default_export_path(&session_guard)
                    } else {
                        self.resolve_output_path(args)
                    };
                    match session_guard.export_snapshot() {
                        Ok(snapshot) => (output_path, snapshot),
                        Err(error) => {
                            self.status_message =
                                Some(format!("Failed to export session: {error}"));
                            return None;
                        }
                    }
                };
                let html = snapshot.to_html();

                if let Some(parent) = output_path.parent()
                    && !parent.as_os_str().is_empty()
                    && let Err(err) = std::fs::create_dir_all(parent)
                {
                    self.status_message = Some(format!("Failed to create dir: {err}"));
                    return None;
                }
                if let Err(err) = std::fs::write(&output_path, html) {
                    self.status_message = Some(format!("Failed to write export: {err}"));
                    return None;
                }

                self.messages.push(ConversationMessage {
                    role: MessageRole::System,
                    content: format!("Exported HTML: {}", output_path.display()),
                    thinking: None,
                    collapsed: false,
                });
                self.scroll_to_bottom();
                self.status_message = Some(format!("Exported: {}", output_path.display()));
                None
            }
            SlashCommand::Session => {
                let Ok(session_guard) = self.session.try_lock() else {
                    self.status_message = Some("Session busy; try again".to_string());
                    return None;
                };
                let info = self.format_session_info(&session_guard);
                drop(session_guard);
                self.messages.push(ConversationMessage {
                    role: MessageRole::System,
                    content: info,
                    thinking: None,
                    collapsed: false,
                });
                self.scroll_to_bottom();
                None
            }
            SlashCommand::Settings => {
                if self.agent_state != AgentState::Idle {
                    self.status_message = Some("Cannot open settings while processing".to_string());
                    return None;
                }

                let mut settings = SettingsUiState::new();
                settings.max_visible = super::overlay_max_visible(self.term_height);
                self.settings_ui = Some(settings);
                self.session_picker = None;
                self.autocomplete.close();
                None
            }
            SlashCommand::Theme => {
                let name = args.trim();
                if name.is_empty() {
                    self.messages.push(ConversationMessage {
                        role: MessageRole::System,
                        content: self.format_themes_list(),
                        thinking: None,
                        collapsed: false,
                    });
                    self.scroll_to_last_match("Available themes:");
                    return None;
                }

                let is_auto_spec = name.eq_ignore_ascii_case("light/dark")
                    || name.eq_ignore_ascii_case("auto")
                    || name.eq_ignore_ascii_case("system");
                let theme = if name.eq_ignore_ascii_case("dark") {
                    Theme::dark()
                } else if name.eq_ignore_ascii_case("light") {
                    Theme::light()
                } else if name.eq_ignore_ascii_case("solarized") {
                    Theme::solarized()
                } else if is_auto_spec {
                    Theme::detected()
                } else {
                    match Theme::load_by_name(name, &self.cwd) {
                        Ok(theme) => theme,
                        Err(err) => {
                            self.status_message = Some(err.to_string());
                            return None;
                        }
                    }
                };

                let theme_name = theme.name.clone();
                self.apply_theme(theme);
                // Persist auto specs as typed so future sessions keep
                // re-detecting instead of pinning today's detected theme.
                let persisted_spec = if is_auto_spec {
                    name.to_ascii_lowercase()
                } else {
                    theme_name.clone()
                };
                self.config.theme = Some(persisted_spec.clone());
                let display_name = if is_auto_spec {
                    format!("{persisted_spec} (detected: {theme_name})")
                } else {
                    theme_name
                };

                if let Err(err) = self.persist_project_theme(&persisted_spec) {
                    tracing::warn!("Failed to persist theme preference: {err}");
                    self.status_message = Some(format!(
                        "Switched to theme: {display_name} (not saved: {err})"
                    ));
                } else {
                    self.status_message = Some(format!("Switched to theme: {display_name}"));
                }

                None
            }
            SlashCommand::Resume => {
                if let Some(reason) = self.session_transition_blocker() {
                    self.status_message = Some(reason.to_string());
                    return None;
                }

                let override_dir = self
                    .session
                    .try_lock()
                    .ok()
                    .and_then(|guard| guard.session_dir.clone());
                let base_dir = override_dir.clone().unwrap_or_else(Config::sessions_dir);
                let sessions = crate::session_picker::list_sessions_for_project(
                    &self.cwd,
                    override_dir.as_deref(),
                );
                if sessions.is_empty() {
                    self.status_message = Some("No sessions found for this project".to_string());
                    return None;
                }

                let mut picker = SessionPickerOverlay::new_with_root(sessions, Some(base_dir));
                picker.max_visible = super::overlay_max_visible(self.term_height);
                self.session_picker = Some(picker);
                self.autocomplete.close();
                None
            }
            SlashCommand::New => {
                if let Some(reason) = self.session_transition_blocker() {
                    self.status_message = Some(reason.to_string());
                    return None;
                }

                let extensions = self.extensions.clone();
                let requires_cost_save = self
                    .agent
                    .try_lock()
                    .map_or(true, |agent| agent.cost_budget().is_some());
                if extensions.is_none() && !requires_cost_save {
                    let Ok(mut agent_guard) = self.agent.try_lock() else {
                        self.status_message = Some("Session busy; try again".to_string());
                        return None;
                    };
                    let Ok(mut session_guard) = self.session.try_lock() else {
                        self.status_message = Some("Session busy; try again".to_string());
                        return None;
                    };
                    let replacement_prompt = match crate::plan::replacement_system_prompt(
                        &agent_guard,
                        &self.session,
                        &session_guard,
                    ) {
                        Ok(prompt) => prompt,
                        Err(error) => {
                            self.status_message = Some(format!(
                                "Plan context cleanup failed; session change was not applied: {error}"
                            ));
                            return None;
                        }
                    };
                    let reset_thinking = self.new_session_thinking_level();
                    let departing_services =
                        agent_guard.service_owner(session_guard.header.id.clone());
                    let session_dir = session_guard.session_dir.clone();
                    *session_guard = Session::create_with_dir(session_dir);
                    session_guard.header.cwd = self.cwd.display().to_string();
                    session_guard.header.provider = Some(self.model_entry.model.provider.clone());
                    session_guard.header.model_id = Some(self.model_entry.model.id.clone());
                    session_guard.header.thinking_level = Some(reset_thinking.to_string());
                    let new_session_id = session_guard.header.id.clone();
                    agent_guard.replace_messages(Vec::new());
                    agent_guard.stream_options_mut().thinking_level = Some(reset_thinking);
                    agent_guard.session_was_replaced(crate::plan::PlanMode::Off);
                    agent_guard.set_system_prompt(replacement_prompt);
                    self.session_action_admission.advance_generation();
                    let shutdown = crate::hub::begin_session_shutdown(&departing_services);
                    drop(session_guard);
                    drop(agent_guard);

                    self.messages.clear();
                    self.message_render_cache.clear();
                    self.total_usage = Usage::default();
                    self.current_response.clear();
                    self.current_thinking.clear();
                    self.current_tool = None;
                    self.current_tool_id = None;
                    self.current_tool_summary.clear();
                    self.todo_summary = None;
                    self.pending_tool_output = None;
                    self.abort_handle = None;
                    self.retire_login();
                    self.model_selection = None;
                    self.plan_request = None;
                    self.pending_inputs_paused_by_model_selection = false;
                    self.pending_inputs_paused_by_plan_control = false;
                    self.title_cancellation = None;
                    self.title_requested = false;
                    self.role_model_overrides.clear();
                    self.program_resume.clear_session();
                    self.displayed_session_id = Some(new_session_id.clone());
                    self.session_picker = None;
                    self.tree_ui = None;
                    self.drain_capability_prompts_for_session_reset();
                    self.autocomplete.close();
                    self.message_render_cache.clear();

                    let thinking_label = if self.model_entry.has_fixed_reasoning() {
                        "fixed (always on)".to_string()
                    } else {
                        reset_thinking.to_string()
                    };
                    self.status_message = Some(format!(
                        "Started new session\nModel set to {}\nThinking level: {thinking_label}",
                        self.model
                    ));
                    self.scroll_to_bottom();
                    self.input.focus();
                    let event_tx = self.event_tx.clone();
                    if let Err(error) =
                        self.runtime_handle.try_spawn_with_cx(move |cx| async move {
                            if let Some(message) = Self::finish_departing_services(shutdown).await {
                                let _ = crate::interactive::enqueue_pi_event(
                                    &event_tx,
                                    &cx,
                                    PiMsg::SessionSystemNote {
                                        owner_session_id: new_session_id,
                                        message,
                                    },
                                )
                                .await;
                            }
                        })
                    {
                        tracing::warn!(%error, "could not await previous session service cleanup");
                        self.messages.push(ConversationMessage {
                            role: MessageRole::System,
                            content: format!(
                                "Session changed, but completion of previous session service cleanup could not be awaited: {error}"
                            ),
                            thinking: None,
                            collapsed: false,
                        });
                        self.scroll_to_bottom();
                    }
                    return None;
                }

                let model_provider = self.model_entry.model.provider.clone();
                let runtime_cwd = self.cwd.clone();
                let model_id = self.model_entry.model.id.clone();
                let model_label = self.model.clone();
                let reset_thinking = self.new_session_thinking_level();
                let thinking_label = if self.model_entry.has_fixed_reasoning() {
                    "fixed (always on)".to_string()
                } else {
                    reset_thinking.to_string()
                };
                let event_tx = self.event_tx.clone();
                let session = Arc::clone(&self.session);
                let agent = Arc::clone(&self.agent);
                let admission = self.session_action_admission.clone();
                let runtime_handle = self.runtime_handle.clone();

                let (session_dir, previous_session_file) = {
                    let Ok(guard) = self.session.try_lock() else {
                        self.status_message = Some("Session busy; try again".to_string());
                        return None;
                    };
                    (
                        guard.session_dir.clone(),
                        guard.path.as_ref().map(|p| p.display().to_string()),
                    )
                };

                self.agent_state = AgentState::Processing;
                self.status_message = Some("Starting new session...".to_string());

                let task_cx = Cx::current().unwrap_or_else(Cx::for_request);
                runtime_handle.spawn(async move {
                    let cancelled = if let Some(extensions) = &extensions {
                        extensions
                            .dispatch_cancellable_event(
                                ExtensionEventName::SessionBeforeSwitch,
                                Some(json!({ "reason": "new" })),
                                EXTENSION_EVENT_TIMEOUT_MS,
                            )
                            .await
                            .unwrap_or(false)
                    } else {
                        false
                    };
                    if cancelled {
                        let _ = crate::interactive::enqueue_pi_event(
                            &event_tx,
                            &task_cx,
                            PiMsg::System("Session switch cancelled by extension".to_string()),
                        )
                        .await;
                        return;
                    }

                    let mut new_session = Session::create_with_dir(session_dir);
                    new_session.header.cwd = runtime_cwd.display().to_string();
                    new_session.header.provider = Some(model_provider);
                    new_session.header.model_id = Some(model_id);
                    new_session.header.thinking_level = Some(reset_thinking.to_string());
                    let new_session_id = new_session.header.id.clone();
                    let service_warning = match Self::try_install_session(
                        &session,
                        &agent,
                        &admission,
                        new_session,
                        Vec::new(),
                        Some(reset_thinking),
                        false,
                    )
                    .await
                    {
                        Ok(warning) => warning,
                        Err(err) => {
                            let _ = crate::interactive::enqueue_pi_event(
                                &event_tx,
                                &task_cx,
                                PiMsg::AgentError(err.to_string()),
                            )
                            .await;
                            return;
                        }
                    };

                    let _ = crate::interactive::enqueue_pi_event(
                        &event_tx,
                        &task_cx,
                        PiMsg::ConversationReset {
                            session_id: new_session_id.clone(),
                            messages: Vec::new(),
                            usage: Usage::default(),
                            status: Some(format!(
                                "Started new session\nModel set to {model_label}\nThinking level: {thinking_label}"
                            )),
                        },
                    )
                    .await;

                    if let Some(message) = service_warning {
                        let _ = crate::interactive::enqueue_pi_event(
                            &event_tx,
                            &task_cx,
                            PiMsg::SessionSystemNote {
                                owner_session_id: new_session_id.clone(),
                                message,
                            },
                        )
                        .await;
                    }

                    if let Some(extensions) = extensions {
                        let _ = extensions
                            .dispatch_event(
                                ExtensionEventName::SessionSwitch,
                                Some(json!({
                                    "reason": "new",
                                    "previousSessionFile": previous_session_file,
                                    "sessionId": new_session_id,
                                })),
                            )
                            .await;
                    }
                });

                None
            }
            SlashCommand::Copy => {
                if self.agent_state != AgentState::Idle {
                    self.status_message = Some("Cannot copy while processing".to_string());
                    return None;
                }

                let text = self
                    .messages
                    .iter()
                    .rev()
                    .find(|m| m.role == MessageRole::Assistant && !m.content.trim().is_empty())
                    .map(|m| m.content.clone());

                let Some(text) = text else {
                    self.status_message = Some("No agent messages to copy yet.".to_string());
                    return None;
                };

                self.status_message = Some(copy_text_to_clipboard(&text));

                None
            }
            SlashCommand::Name => {
                let name = args.trim();
                if name.is_empty() {
                    self.status_message = Some("Usage: /name <name>".to_string());
                    return None;
                }

                let Ok(mut session_guard) = self.session.try_lock() else {
                    self.status_message = Some("Session busy; try again".to_string());
                    return None;
                };
                session_guard.append_session_info(Some(name.to_string()));
                drop(session_guard);
                self.spawn_save_session();

                self.status_message = Some(format!("Session name: {name}"));
                None
            }
            SlashCommand::Hotkeys => {
                self.messages.push(ConversationMessage {
                    role: MessageRole::System,
                    content: self.format_hotkeys(),
                    thinking: None,
                    collapsed: false,
                });
                self.scroll_to_bottom();
                None
            }
            SlashCommand::Changelog => {
                let content = crate::embedded_assets::changelog().to_string();
                self.messages.push(ConversationMessage {
                    role: MessageRole::System,
                    content,
                    thinking: None,
                    collapsed: false,
                });
                self.scroll_to_last_match("# ");
                None
            }
            SlashCommand::Tree => {
                if self.agent_state != AgentState::Idle {
                    self.status_message = Some("Cannot open tree while processing".to_string());
                    return None;
                }

                if let Some(extensions) = self.extensions.clone() {
                    let owner_session_id = if let Ok(session) = self.session.try_lock() {
                        session.header.id.clone()
                    } else {
                        self.status_message = Some("Session busy; try again".to_string());
                        return None;
                    };
                    let session = Arc::clone(&self.session);
                    let event_tx = self.event_tx.clone();
                    let runtime_handle = self.runtime_handle.clone();
                    let args = args.to_string();
                    let task_cx = Cx::current().unwrap_or_else(Cx::for_request);

                    runtime_handle.spawn(async move {
                        let cx = Cx::current().unwrap_or_else(Cx::for_request);
                        let (initial_selected_id, branch_count, entry_count) =
                            match OwnedMutexGuard::lock(Arc::clone(&session), &cx).await {
                                Ok(session_guard) => {
                                    if session_guard.header.id.as_str() != owner_session_id.as_str()
                                    {
                                        return;
                                    }
                                    let initial_selected_id =
                                        resolve_tree_selector_initial_id(&session_guard, &args);
                                    let branch_count = session_guard.list_leaves().len();
                                    let entry_count = session_guard.entries.len();
                                    (initial_selected_id, branch_count, entry_count)
                                }
                                Err(err) => {
                                    let _ = crate::interactive::enqueue_pi_event(
                                        &event_tx,
                                        &task_cx,
                                        PiMsg::SessionSystemNote {
                                            owner_session_id: owner_session_id.clone(),
                                            message: format!("Failed to lock session: {err}"),
                                        },
                                    )
                                    .await;
                                    return;
                                }
                            };

                        let response = extensions
                            .dispatch_event_with_response(
                                ExtensionEventName::SessionBeforeTree,
                                Some(json!({
                                    "sessionId": owner_session_id.clone(),
                                    "preparation": {
                                        "branchCount": branch_count,
                                        "entryCount": entry_count,
                                    }
                                })),
                                EXTENSION_EVENT_TIMEOUT_MS,
                            )
                            .await
                            .unwrap_or(None);

                        let mut label = None;
                        let mut cancelled = false;
                        if let Some(value) = response {
                            if value.as_bool() == Some(false) {
                                cancelled = true;
                            }
                            if let Some(obj) = value.as_object() {
                                if obj.get("cancel").and_then(Value::as_bool).unwrap_or(false)
                                    || obj
                                        .get("cancelled")
                                        .and_then(Value::as_bool)
                                        .unwrap_or(false)
                                {
                                    cancelled = true;
                                }
                                if let Some(custom_label) = obj.get("label").and_then(Value::as_str)
                                {
                                    label = Some(custom_label.to_string());
                                }
                            }
                        }

                        if cancelled {
                            let _ = crate::interactive::enqueue_pi_event(
                                &event_tx,
                                &task_cx,
                                PiMsg::SessionSystemNote {
                                    owner_session_id,
                                    message: "Session tree cancelled by extension".to_string(),
                                },
                            )
                            .await;
                            return;
                        }

                        let _ = crate::interactive::enqueue_pi_event(
                            &event_tx,
                            &task_cx,
                            PiMsg::OpenTree {
                                owner_session_id,
                                initial_selected_id,
                                label,
                            },
                        )
                        .await;
                    });

                    self.status_message = Some("Preparing tree...".to_string());
                    return None;
                }

                let Ok(session_guard) = self.session.try_lock() else {
                    self.status_message = Some("Session busy; try again".to_string());
                    return None;
                };
                let initial_selected_id = resolve_tree_selector_initial_id(&session_guard, args);
                let selector = TreeSelectorState::new(
                    &session_guard,
                    self.term_height,
                    initial_selected_id.as_deref(),
                    None,
                );
                drop(session_guard);
                self.tree_ui = Some(TreeUiState::Selector(selector));
                None
            }
            SlashCommand::Fork => self.handle_slash_fork(args),
            SlashCommand::Compact => self.handle_slash_compact(args),
            SlashCommand::Reload => self.handle_slash_reload(),
            SlashCommand::Template => self.handle_slash_template(args),
            SlashCommand::Share => self.handle_slash_share(args),
            SlashCommand::Mcp => self.handle_slash_mcp(args),
            SlashCommand::Plan => self.handle_slash_plan(args),
            SlashCommand::Prewalk => self.handle_slash_prewalk(args),
            SlashCommand::Advisor => self.handle_slash_advisor(args),
            SlashCommand::Checkpoint => self.handle_slash_checkpoint(args),
            SlashCommand::Rewind => self.handle_slash_rewind(args),
            SlashCommand::Fresh => self.handle_slash_fresh(),
            SlashCommand::Retry => self.handle_slash_retry(),
            SlashCommand::Undo => self.handle_slash_undo(args),
            SlashCommand::Redo => self.handle_slash_redo(args),
            SlashCommand::Usage => self.handle_slash_usage(args),
            SlashCommand::Approval => self.handle_slash_approval(args),
            SlashCommand::Handoff => self.handle_slash_handoff(args),
            SlashCommand::Rules => self.handle_slash_rules(args),
            SlashCommand::AddDir => self.handle_slash_add_dir(args),
            SlashCommand::RemoveDir => self.handle_slash_remove_dir(args),
            SlashCommand::Crash => self.handle_slash_crash(args),
            SlashCommand::Btw => self.handle_slash_btw(args),
            SlashCommand::Tan => self.handle_slash_tan(args),
            SlashCommand::Omfg => self.handle_slash_omfg(args),
            SlashCommand::Commit => self.handle_slash_commit(args),
            SlashCommand::Review => self.handle_slash_review(args),
        }
    }

    pub(super) fn handle_slash_login(&mut self, args: &str) -> Option<Cmd> {
        let auth_path = crate::config::Config::auth_path();
        self.handle_slash_login_with_auth_path(args, &auth_path)
    }

    #[allow(clippy::too_many_lines)]
    fn handle_slash_login_with_auth_path(
        &mut self,
        args: &str,
        auth_path: &std::path::Path,
    ) -> Option<Cmd> {
        self.retire_login();
        if self.agent_state != AgentState::Idle || self.model_selection.is_some() {
            self.status_message = Some("Cannot login while processing".to_string());
            return None;
        }
        if let Err(error) = self.refresh_runtime_model_choices() {
            self.status_message = Some(error);
            return None;
        }

        let args = args.trim();
        if args.is_empty() {
            match crate::auth::AuthStorage::load(auth_path.to_path_buf()) {
                Ok(auth) => {
                    let registered_extension_bindings =
                        match registered_extension_provider_bindings(self.extensions.as_ref()) {
                            Ok(bindings) => bindings,
                            Err(err) => {
                                self.status_message = Some(format!(
                                    "Unable to load extension login providers: {err}"
                                ));
                                return None;
                            }
                        };
                    let listing = format_login_provider_listing(
                        &auth,
                        &self.available_models,
                        &registered_extension_bindings,
                    );
                    self.messages.push(ConversationMessage {
                        role: MessageRole::System,
                        content: listing,
                        thinking: None,
                        collapsed: false,
                    });
                    self.scroll_to_last_match("Available login providers:");
                }
                Err(err) => {
                    self.status_message = Some(format!("Unable to load auth status: {err}"));
                }
            }
            return None;
        }

        let requested_provider = args.split_whitespace().next().unwrap_or(args).to_string();
        let provider = normalize_auth_provider_input(&requested_provider);
        let attempt_id = self.begin_login_attempt(auth_path)?;
        let signal = self.login_attempt.as_ref()?.control.signal();

        if provider == "kimi-for-coding" {
            self.status_message = Some("Starting Kimi Code login...".to_string());
            self.agent_state = AgentState::Processing;
            let event_tx = self.event_tx.clone();
            let provider_clone = provider;
            let runtime_handle = self.runtime_handle.clone();
            let cx = asupersync::Cx::current().unwrap_or_else(asupersync::Cx::for_request);

            runtime_handle.spawn(async move {
                let result = match futures::future::select(
                    Box::pin(signal.wait()),
                    Box::pin(crate::auth::start_kimi_code_device_flow()),
                )
                .await
                {
                    futures::future::Either::Left(_) => return,
                    futures::future::Either::Right((result, _)) => result,
                };
                match result {
                    Ok(device) => {
                        let _ = crate::interactive::enqueue_pi_event(
                            &event_tx,
                            &cx,
                            PiMsg::OAuthDeviceFlowStarted {
                                attempt_id,
                                provider: provider_clone,
                                device_code: device.device_code,
                                user_code: device.user_code,
                                verification_uri: device
                                    .verification_uri_complete
                                    .unwrap_or(device.verification_uri),
                                expires_in: device.expires_in,
                            },
                        )
                        .await;
                    }
                    Err(err) => {
                        let _ = crate::interactive::enqueue_pi_event(
                            &event_tx,
                            &cx,
                            PiMsg::LoginFinished {
                                attempt_id,
                                error: Some(format!("OAuth login failed: {err}")),
                                retry: false,
                            },
                        )
                        .await;
                    }
                }
            });
            return None;
        }

        if (provider == "github-copilot" || provider == "copilot")
            && should_use_copilot_device_flow()
        {
            self.status_message = Some("Starting GitHub Copilot device flow login...".to_string());
            self.agent_state = AgentState::Processing;
            let event_tx = self.event_tx.clone();
            let provider_clone = provider;
            let runtime_handle = self.runtime_handle.clone();
            let cx = asupersync::Cx::current().unwrap_or_else(asupersync::Cx::for_request);
            let client_id = crate::auth::resolved_copilot_client_id();
            let copilot_config = crate::auth::CopilotOAuthConfig {
                client_id,
                ..crate::auth::CopilotOAuthConfig::default()
            };

            runtime_handle.spawn(async move {
                let result = match futures::future::select(
                    Box::pin(signal.wait()),
                    Box::pin(crate::auth::start_copilot_device_flow(&copilot_config)),
                )
                .await
                {
                    futures::future::Either::Left(_) => return,
                    futures::future::Either::Right((result, _)) => result,
                };
                match result {
                    Ok(device) => {
                        let _ = crate::interactive::enqueue_pi_event(
                            &event_tx,
                            &cx,
                            PiMsg::OAuthDeviceFlowStarted {
                                attempt_id,
                                provider: provider_clone,
                                device_code: device.device_code,
                                user_code: device.user_code,
                                verification_uri: device
                                    .verification_uri_complete
                                    .unwrap_or(device.verification_uri),
                                expires_in: device.expires_in,
                            },
                        )
                        .await;
                    }
                    Err(err) => {
                        let _ = crate::interactive::enqueue_pi_event(
                            &event_tx,
                            &cx,
                            PiMsg::LoginFinished {
                                attempt_id,
                                error: Some(format!("OAuth login failed: {err}")),
                                retry: false,
                            },
                        )
                        .await;
                    }
                }
            });
            return None;
        }

        if let Some(prompt) = api_key_login_prompt(&provider) {
            self.messages.push(ConversationMessage {
                role: MessageRole::System,
                content: prompt,
                thinking: None,
                collapsed: false,
            });
            self.scroll_to_bottom();
            self.pending_oauth = Some(PendingOAuth {
                provider,
                kind: PendingLoginKind::ApiKey,
                verifier: String::new(),
                oauth_config: None,
                device_code: None,
                redirect_uri: None,
            });
            self.input_mode = InputMode::SingleLine;
            self.set_input_height(3);
            self.input.focus();
            return None;
        }

        // Look up OAuth config: built-in providers or extension-registered OAuth config.
        let oauth_result = if provider == "anthropic" {
            crate::auth::start_anthropic_oauth().map(|info| (info, None))
        } else if provider == "openai-codex" {
            crate::auth::start_openai_codex_oauth().map(|info| (info, None))
        } else if provider == "google-gemini-cli" {
            crate::auth::start_google_gemini_cli_oauth().map(|info| (info, None))
        } else if provider == "google-antigravity" {
            crate::auth::start_google_antigravity_oauth().map(|info| (info, None))
        } else if provider == "github-copilot" || provider == "copilot" {
            let client_id = crate::auth::resolved_copilot_client_id();
            let copilot_config = crate::auth::CopilotOAuthConfig {
                client_id,
                ..crate::auth::CopilotOAuthConfig::default()
            };
            crate::auth::start_copilot_browser_oauth(&copilot_config).map(|info| (info, None))
        } else if provider == "gitlab" || provider == "gitlab-duo" {
            let client_id = std::env::var("GITLAB_CLIENT_ID").unwrap_or_default();
            let base_url = std::env::var("GITLAB_BASE_URL")
                .unwrap_or_else(|_| "https://gitlab.com".to_string());
            let gitlab_config = crate::auth::GitLabOAuthConfig {
                client_id,
                base_url,
                ..crate::auth::GitLabOAuthConfig::default()
            };
            crate::auth::start_gitlab_oauth(&gitlab_config).map(|info| (info, None))
        } else {
            // Check extension providers for OAuth config.
            let registered_extension_bindings =
                match registered_extension_provider_bindings(self.extensions.as_ref()) {
                    Ok(bindings) => bindings,
                    Err(err) => {
                        self.retire_login();
                        self.status_message =
                            Some(format!("Unable to load extension login providers: {err}"));
                        return None;
                    }
                };
            let ext_oauth = extension_oauth_config_for_provider(
                &self.available_models,
                &registered_extension_bindings,
                &provider,
            );
            if let Some(config) = ext_oauth {
                crate::auth::start_extension_oauth(&provider, &config)
                    .map(|info| (info, Some(config)))
            } else {
                self.retire_login();
                self.status_message = Some(format!(
                    "Login not supported for {provider} (no built-in flow or OAuth config)"
                ));
                return None;
            }
        };

        match oauth_result {
            Ok((info, ext_config)) => {
                // Use the pre-bound callback server when the provider already
                // created one (e.g. Copilot/GitLab with random port).  Otherwise
                // start a new one for localhost redirect URIs (issue #22).
                let callback_server = info.callback_server.or_else(|| {
                    info.redirect_uri
                        .as_deref()
                        .filter(|uri| crate::auth::redirect_uri_needs_callback_server(uri))
                        .and_then(|uri| crate::auth::start_oauth_callback_server(uri).ok())
                });

                let mut message = format!(
                    "OAuth login: {}\n\nOpen this URL:\n{}\n",
                    info.provider, info.url
                );
                if info.provider == "anthropic" {
                    message.push_str(
                        "\nWARNING: Anthropic OAuth (Claude Code consumer account) is no longer recommended.\n\
Using consumer OAuth tokens outside the official client may violate Anthropic's consumer Terms of Service and can\n\
result in account suspension/ban. Prefer using an Anthropic API key (ANTHROPIC_API_KEY) instead.\n",
                    );
                }
                if callback_server.is_some() {
                    message.push_str(
                        "\nListening for callback — complete authorization in your browser.\n\
                         Pi will continue automatically, or you can paste the code manually.",
                    );
                } else if let Some(instructions) = info.instructions {
                    message.push('\n');
                    message.push_str(&instructions);
                    message.push('\n');
                    message.push_str(
                        "\nPaste the callback URL or authorization code into Pi to continue.",
                    );
                } else {
                    message.push_str(
                        "\nPaste the callback URL or authorization code into Pi to continue.",
                    );
                }

                let poll = callback_server
                    .as_ref()
                    .map(|_| Self::login_callback_poll_cmd(attempt_id));
                if let Some(attempt) = self.login_attempt.as_mut() {
                    attempt.callback = callback_server;
                }

                self.messages.push(ConversationMessage {
                    role: MessageRole::System,
                    content: message,
                    thinking: None,
                    collapsed: false,
                });
                self.scroll_to_bottom();
                self.pending_oauth = Some(PendingOAuth {
                    provider: info.provider,
                    kind: PendingLoginKind::OAuth,
                    verifier: info.verifier,
                    oauth_config: ext_config,
                    device_code: None,
                    redirect_uri: info.redirect_uri,
                });
                self.input_mode = InputMode::SingleLine;
                self.set_input_height(3);
                self.input.focus();
                poll
            }
            Err(err) => {
                self.retire_login();
                self.status_message = Some(format!("OAuth login failed: {err}"));
                None
            }
        }
    }

    pub(super) fn handle_slash_logout(&mut self, args: &str) -> Option<Cmd> {
        self.handle_slash_logout_with_auth_path(args, &crate::config::Config::auth_path())
    }

    fn handle_slash_logout_with_auth_path(
        &mut self,
        args: &str,
        auth_path: &std::path::Path,
    ) -> Option<Cmd> {
        self.retire_login();
        if self.agent_state != AgentState::Idle || self.model_selection.is_some() {
            self.status_message = Some("Cannot logout while processing".to_string());
            return None;
        }
        let requested = args
            .split_whitespace()
            .next()
            .unwrap_or(&self.model_entry.model.provider)
            .trim()
            .to_ascii_lowercase();
        let provider = normalize_auth_provider_input(&requested);
        match crate::auth::AuthStorage::load(auth_path.to_path_buf()) {
            Ok(mut auth) => {
                let removed = remove_provider_credentials(&mut auth, &requested);
                if let Err(error) = auth.save() {
                    self.status_message = Some(error.to_string());
                    return None;
                }
                let status = if removed {
                    format!("Removed stored credentials for {provider}.")
                } else {
                    format!("No stored credentials for {provider}.")
                };
                self.schedule_credential_sync(provider, auth_path.to_path_buf(), status)
            }
            Err(error) => {
                self.status_message = Some(error.to_string());
                None
            }
        }
    }

    /// Resolve explicit commands against the complete runtime catalog. The
    /// picker list may omit unready providers, but their names remain owned.
    fn requested_model_entry(
        &self,
        provider: &str,
        model_id: &str,
        allow_unlisted_native_model: bool,
    ) -> Result<Option<ModelEntry>, String> {
        let agent = self
            .agent
            .try_lock()
            .map_err(|_| "Agent busy; try again".to_string())?;
        let registry = agent
            .handle
            .session()
            .model_registry_snapshot()
            .map_err(|error| error.to_string())?;
        if let Some(registry) = registry {
            return Ok(if allow_unlisted_native_model {
                registry.resolve(provider, model_id)
            } else {
                registry.find(provider, model_id)
            });
        }
        let catalog = self.available_models.as_slice();
        Ok(if allow_unlisted_native_model {
            resolve_model_entry(catalog, provider, model_id)
        } else {
            find_model_entry(catalog, provider, model_id).cloned()
        })
    }

    /// Refresh selector identities and routes together. Explicit cycling scopes
    /// retain their order and never grow when an extension registers a model.
    pub(super) fn refresh_runtime_model_choices(&mut self) -> Result<(), String> {
        if self.pending_credential_sync.is_some()
            && self.sync_active_provider_credentials(false) != CredentialSyncOutcome::Applied
        {
            return Err(self
                .status_message
                .clone()
                .unwrap_or_else(|| "Credentials are still waiting to refresh".to_string()));
        }
        let registry = self
            .agent
            .try_lock()
            .map_err(|_| "Agent busy; try again".to_string())?
            .handle
            .session()
            .model_registry_snapshot()
            .map_err(|error| error.to_string())?;
        let Some(registry) = registry else {
            return Ok(());
        };
        if self
            .synthetic_empty_model_registry
            .as_ref()
            .is_some_and(|synthetic| Arc::ptr_eq(synthetic, &registry))
        {
            return Ok(());
        }
        self.available_models = crate::app::model_choices_for_workspace(
            registry
                .refresh_model_choices(&self.available_models, true)
                .into_iter()
                .cloned()
                .collect(),
            &self.config,
            &self.cwd,
        );
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn handle_slash_model(&mut self, args: &str) -> Option<Cmd> {
        if self.agent_state == AgentState::Idle
            && let Err(error) = self.refresh_runtime_model_choices()
        {
            self.status_message = Some(error);
            return None;
        }
        // Role targeting (bd-cv653.3.1): `/model <role>` shows the role's
        // assignment; `/model <role> <pattern>` assigns a model to the role
        // for this session. Non-role first tokens fall through to the classic
        // selector flow below.
        {
            let trimmed = args.trim();
            let mut parts = trimmed.splitn(2, char::is_whitespace);
            let first = parts.next().unwrap_or("");
            let rest = parts.next().unwrap_or("").trim();
            if !first.is_empty()
                && let Some(role) = ModelRole::from_name(first)
            {
                if rest.is_empty() {
                    let current = self
                        .role_model_overrides
                        .get(&role)
                        .map(|(p, m)| format!("{p}/{m}"))
                        .or_else(|| {
                            self.config
                                .model_roles
                                .as_ref()
                                .and_then(|roles| crate::app::role_spec_from_settings(roles, role))
                                .map(str::to_string)
                        })
                        .unwrap_or_else(|| "(inherits default)".to_string());
                    self.status_message = Some(format!("Role {role}: {current}"));
                    return None;
                }
                if self.agent_state != AgentState::Idle {
                    self.status_message = Some("Cannot switch models while processing".to_string());
                    return None;
                }
                return self.assign_model_to_role(role, rest);
            }
        }

        if args.trim().is_empty() {
            self.open_model_selector_configured_only();
            return None;
        }

        if self.agent_state != AgentState::Idle {
            self.status_message = Some("Cannot switch models while processing".to_string());
            return None;
        }

        let pattern = args.trim();
        let pattern_lower = pattern.to_ascii_lowercase();
        let provider_scoped_pattern = split_provider_model_spec(pattern);

        let qualified = match provider_scoped_pattern {
            Some((provider, model_id)) => {
                match self.requested_model_entry(provider, model_id, false) {
                    Ok(entry) => entry,
                    Err(error) => {
                        self.status_message = Some(error);
                        return None;
                    }
                }
            }
            None => None,
        };
        let mut exact_matches: Vec<_> = qualified.into_iter().collect();
        if exact_matches.is_empty() {
            exact_matches.extend(
                self.available_models
                    .iter()
                    .filter(|entry| entry.model.id.eq_ignore_ascii_case(pattern))
                    .cloned(),
            );
        }

        let mut matches = if exact_matches.is_empty() && provider_scoped_pattern.is_none() {
            let mut fuzzy = Vec::new();
            for entry in &self.available_models {
                let full = format!("{}/{}", entry.model.provider, entry.model.id);
                let full_lower = full.to_ascii_lowercase();
                if full_lower.contains(&pattern_lower)
                    || entry.model.id.to_ascii_lowercase().contains(&pattern_lower)
                {
                    fuzzy.push(entry.clone());
                }
            }
            fuzzy
        } else {
            exact_matches
        };

        matches.sort_by(|a, b| {
            let left = format!("{}/{}", a.model.provider, a.model.id);
            let right = format!("{}/{}", b.model.provider, b.model.id);
            left.to_ascii_lowercase().cmp(&right.to_ascii_lowercase())
        });
        matches.dedup_by(|a, b| model_entry_matches(a, b));

        if matches.is_empty()
            && let Some((provider, model_id)) = provider_scoped_pattern
        {
            match self.requested_model_entry(provider, model_id, true) {
                Ok(entry) => matches.extend(entry),
                Err(error) => {
                    self.status_message = Some(error);
                    return None;
                }
            }
        }

        if matches.is_empty() {
            self.status_message = Some(format!(
                "Model not found: {pattern}. Use /model to inspect registered provider/model pairs."
            ));
            return None;
        }
        if matches.len() > 1 {
            let preview = matches
                .iter()
                .take(8)
                .map(|m| format!("  - {}/{}", m.model.provider, m.model.id))
                .collect::<Vec<_>>()
                .join("\n");
            self.messages.push(ConversationMessage {
                role: MessageRole::System,
                content: format!(
                    "Ambiguous model pattern \"{pattern}\". Matches:\n{preview}\n\nUse /model provider/id for an exact match."
                ),
                thinking: None,
                collapsed: false,
            });
            self.scroll_to_bottom();
            return None;
        }

        let next = matches.pop().expect("matches is exactly length 1 here");

        if let Err(message) = self.request_manual_model_selection(&next, "command") {
            self.status_message = Some(message);
        }
        None
    }

    /// Assign a model to a role for this session (`/model <role> <pattern>`,
    /// bd-cv653.3.1). Records the override in app state and appends a
    /// role-tagged `ModelChange` entry so the assignment replays.
    fn assign_model_to_role(&mut self, role: ModelRole, pattern: &str) -> Option<Cmd> {
        let qualified = match split_provider_model_spec(pattern) {
            Some((provider, model_id)) => {
                match self.requested_model_entry(provider, model_id, false) {
                    Ok(entry) => entry,
                    Err(error) => {
                        self.status_message = Some(error);
                        return None;
                    }
                }
            }
            None => None,
        };
        let mut found = qualified.or_else(|| {
            self.available_models
                .iter()
                .find(|entry| entry.model.id.eq_ignore_ascii_case(pattern))
                .cloned()
        });
        if found.is_none()
            && let Some((provider, model_id)) = split_provider_model_spec(pattern)
        {
            match self.requested_model_entry(provider, model_id, true) {
                Ok(entry) => found = entry,
                Err(error) => {
                    self.status_message = Some(error);
                    return None;
                }
            }
        }
        let Some(entry) = found else {
            self.status_message = Some(format!("Model not found: {pattern}"));
            return None;
        };
        // Borrow for the /btw rebinding decision BEFORE `entry.model.id`
        // moves out below (E0382, bd-9jgrt).
        let btw_rebinding = self.rebuild_btw_client(&entry);
        let provider = entry.model.provider.clone();
        let model_id = entry.model.id;
        self.role_model_overrides
            .insert(role, (provider.clone(), model_id.clone()));
        if let Ok(mut session_guard) = self.session.try_lock() {
            session_guard.append_model_change_with_role(
                provider.clone(),
                model_id.clone(),
                Some(role.as_str().to_string()),
            );
        }
        // Rebind the /btw smol-role client when the role changes (bd-9jgrt).
        // Without the factory (non-startup surfaces) disclose the stale bind
        // instead of silently serving questions through the old provider.
        self.status_message = Some(if role == ModelRole::Smol {
            match btw_rebinding {
                Some(true) => {
                    format!("Role {role} set to {provider}/{model_id} (/btw rebound)")
                }
                Some(false) => format!(
                    "Role {role} set to {provider}/{model_id} (/btw rebinding failed; \
                     keeping previous binding)"
                ),
                None => format!(
                    "Role {role} set to {provider}/{model_id} (/btw keeps its \
                     startup binding until restart)"
                ),
            }
        } else {
            format!("Role {role} set to {provider}/{model_id}")
        });
        None
    }

    fn handle_slash_prewalk(&mut self, args: &str) -> Option<Cmd> {
        if self.agent_state != AgentState::Idle {
            self.status_message =
                Some("Wait for the current turn before changing prewalk".to_string());
            return None;
        }
        if let Err(usage) = crate::prewalk::PrewalkCommand::parse(args) {
            self.status_message = Some(usage.to_string());
            return None;
        }
        let Ok(agent) = self.agent.try_lock() else {
            self.status_message = Some("Agent busy; try again".to_string());
            return None;
        };
        let owner = self.displayed_session_id.clone();
        drop(agent);
        let command = args.to_string();
        let restarting = matches!(
            crate::prewalk::PrewalkCommand::parse(args),
            Ok(crate::prewalk::PrewalkCommand::Restart { .. })
        );
        let config = self.config.clone();
        let cwd = self.cwd.clone();
        let roles = self.role_model_overrides.clone();
        let agent = Arc::clone(&self.agent);
        let event_tx = self.event_tx.clone();
        self.runtime_handle.spawn(async move {
            let cx = Cx::for_request();
            let message = match OwnedMutexGuard::lock(agent, &cx).await {
                Ok(mut agent) => {
                    let Ok(current) = agent
                        .handle
                        .with_session(|session| session.header.id.clone())
                        .await
                    else {
                        return;
                    };
                    if Some(&current) != owner.as_ref() {
                        return;
                    }
                    match crate::app::run_prewalk_command(
                        &mut agent.handle,
                        &command,
                        &config,
                        &cwd,
                        |role| {
                            roles
                                .get(&role)
                                .map(|(provider, model)| format!("{provider}/{model}"))
                        },
                    )
                    .await
                    {
                        Ok(note) if restarting => {
                            agent.plan_state().take_previous_model();
                            agent.plans.forget_model_restore();
                            PiMsg::SessionModelChanged {
                                owner_session_id: current,
                                message: note,
                            }
                        }
                        Ok(note) => PiMsg::SessionSystemNote {
                            owner_session_id: current,
                            message: note,
                        },
                        Err(error) => PiMsg::SessionSystemNote {
                            owner_session_id: current,
                            message: format!("Prewalk: {error}"),
                        },
                    }
                }
                Err(error) => PiMsg::SystemNote(format!("Prewalk: {error}")),
            };
            let _ = enqueue_pi_event(&event_tx, &cx, message).await;
        });
        self.status_message = Some("Updating prewalk...".to_string());
        None
    }

    fn handle_slash_plan(&mut self, args: &str) -> Option<Cmd> {
        if let Err(error) = plan_commands::parse(args) {
            self.status_message = Some(error.to_string());
            return None;
        }
        if self.plan_request.is_some() {
            self.status_message = Some("Plan control is still settling; try again".to_string());
            return None;
        }
        // Reviewing a plan may retain queued input. Only an active foreground
        // owner blocks admission; the queue stays paused after the decision.
        if self.agent_state != AgentState::Idle
            || self.model_selection.is_some()
            || self.goal_invocation.is_some()
            || self.handoff_request_id.is_some()
            || self.mcp_auth_request_id.is_some()
            || self.bash_running
            || self.login_attempt.is_some()
            || self.fork_draft.is_some()
        {
            self.status_message =
                Some("Finish the current operation before using /plan".to_string());
            return None;
        }
        let cx = Cx::current().unwrap_or_else(Cx::for_request);
        if cx.is_cancel_requested() {
            self.status_message = Some("Cancelled: no plan operation was started".to_string());
            return None;
        }
        // Retain the actual SDK owner before scheduling. A delayed command
        // cannot acquire a replacement session and approve its proposal.
        let Ok(mut agent) = OwnedMutexGuard::try_lock(Arc::clone(&self.agent)) else {
            self.status_message = Some("Agent busy; try again".to_string());
            return None;
        };
        let owner_session_id = if let Ok(session) = self.session.try_lock() {
            session.header.id.clone()
        } else {
            self.status_message = Some("Session busy; try again".to_string());
            return None;
        };
        if self.displayed_session_id.as_deref() != Some(owner_session_id.as_str()) {
            self.status_message = Some("Session display is catching up; try again".to_string());
            return None;
        }
        let model_spec = self
            .role_model_overrides
            .get(&ModelRole::Plan)
            .map(|(provider, model)| format!("{provider}/{model}"))
            .or_else(|| {
                self.config
                    .model_roles
                    .as_ref()
                    .and_then(|roles| crate::app::role_spec_from_settings(roles, ModelRole::Plan))
                    .map(str::to_string)
            });
        agent.plans.set_model_spec(model_spec);
        let origin = self.session_action_admission.capture_origin();
        let request_id = uuid::Uuid::new_v4().to_string();
        self.plan_request = Some(PlanCommandRequest {
            id: request_id.clone(),
            owner_session_id: owner_session_id.clone(),
            origin: origin.clone(),
        });
        let previous_queue_pause = self.pending_inputs_paused_by_plan_control;
        self.pending_inputs_paused_by_plan_control = true;
        self.agent_state = AgentState::Processing;
        self.status_message = Some("Updating plan control...".to_string());
        let args = args.to_string();
        let event_tx = self.event_tx.clone();
        if let Err(error) = self
            .runtime_handle
            .try_spawn_with_cx(move |_task_cx| async move {
                let message = if agent
                    .handle
                    .session()
                    .session_action_admission_gate()
                    .origin_source()
                    .accepts(&origin)
                {
                    agent
                        .execute_plan_command(&args)
                        .await
                        .unwrap_or_else(|error| format!("Plan: {error}"))
                } else {
                    "Plan request belongs to an earlier session; nothing was changed".to_string()
                };
                drop(agent);
                // Once a decision has begun saving, drain it to its reported
                // outcome. Cancelling the display must not replay the decision.
                enqueue_pi_event(
                    &event_tx,
                    &Cx::for_request(),
                    PiMsg::PlanCommandFinished {
                        owner_session_id,
                        request_id,
                        message,
                    },
                )
                .await;
            })
        {
            self.plan_request = None;
            self.agent_state = AgentState::Idle;
            self.pending_inputs_paused_by_plan_control = previous_queue_pause;
            self.status_message = Some(format!("Could not start plan control: {error}"));
        }
        self.scroll_to_bottom();
        None
    }

    fn handle_slash_approval(&mut self, args: &str) -> Option<Cmd> {
        let approval_state = {
            let Ok(agent_guard) = self.agent.try_lock() else {
                self.status_message = Some("Agent is busy".to_string());
                return None;
            };
            agent_guard.approval_state()
        };

        let Some(state) = approval_state else {
            self.status_message = Some("Tool approval state not configured".to_string());
            return None;
        };

        let (report, changed) = super::workspace_reports::approval(&state, args);
        if let Some(mode) = changed {
            self.program_resume.set_approval_mode(Some(mode));
            Self::log_approval_transition(&self.session, mode);
        }
        self.show_workspace_report(report);
        None
    }

    fn log_approval_transition(
        session: &Arc<Mutex<crate::session::Session>>,
        mode: crate::approval::ApprovalMode,
    ) {
        if let Ok(mut guard) = session.try_lock() {
            guard.append_custom_entry(
                "approval_mode".to_string(),
                Some(serde_json::json!({"mode": mode.as_str()})),
            );
        }
    }

    pub(super) fn handle_slash_handoff(&mut self, args: &str) -> Option<Cmd> {
        use super::workspace_reports::HandoffMode;
        let focus = match super::workspace_reports::handoff_mode(args) {
            Ok(HandoffMode::InPlace(focus)) => focus.to_string(),
            Ok(HandoffMode::Report(args)) => {
                let report = {
                    let Ok(session_guard) = self.session.try_lock() else {
                        self.status_message = Some("Session busy; try again".to_string());
                        return None;
                    };
                    super::workspace_reports::handoff(&session_guard, args)
                };
                self.show_workspace_report(report);
                return None;
            }
            Ok(HandoffMode::ModelPreview(_)) => {
                self.status_message = Some(
                    "Model preview/export is available in the default terminal; use /handoff [focus] here to compact this session".to_string(),
                );
                return None;
            }
            Ok(HandoffMode::Import(_)) => {
                self.status_message = Some(
                    "Handoff bundle import is available in the default terminal with /handoff --import".to_string(),
                );
                return None;
            }
            Err(error) => {
                self.status_message = Some(error.to_string());
                return None;
            }
        };
        if self.agent_state != AgentState::Idle
            || self.bash_running
            || self.agent.try_lock().is_err()
        {
            self.status_message =
                Some("Handoff is available after the current request finishes".to_string());
            return None;
        }
        let Some(owner_session_id) = self
            .session
            .try_lock()
            .ok()
            .map(|session| session.header.id.clone())
        else {
            self.status_message = Some("Handoff unavailable: session is busy".to_string());
            return None;
        };
        let request_id = uuid::Uuid::new_v4().to_string();
        let (abort_handle, abort_signal) = AbortHandle::new();
        self.handoff_request_id = Some(request_id.clone());
        self.abort_handle = Some(abort_handle);
        self.agent_state = AgentState::Processing;
        self.extension_compacting.store(true, Ordering::SeqCst);
        self.status_message = Some("Preparing in-place handoff (Esc to cancel)...".to_string());
        let owner = Arc::clone(&self.agent);
        let event_tx = self.event_tx.clone();
        self.runtime_handle.spawn(async move {
            let cx = Cx::for_request();
            let event = match OwnedMutexGuard::lock(owner, &cx).await {
                Ok(mut owner) => {
                    match owner
                        .handle
                        .with_session(|session| session.header.id.clone())
                        .await
                    {
                        Ok(current) if current == owner_session_id => {
                            super::workspace_reports::run_in_place_handoff(
                                &mut owner.handle,
                                &focus,
                                &abort_signal,
                            )
                            .await
                        }
                        Ok(_) => PiMsg::AgentError(
                            "Handoff cancelled: the session changed before it started".to_string(),
                        ),
                        Err(error) => PiMsg::AgentError(format!("Handoff unavailable: {error}")),
                    }
                }
                Err(error) => PiMsg::AgentError(format!("Handoff unavailable: {error}")),
            };
            // Drop the Agent owner before the UI applies its terminal reset.
            // Delivery uses a fresh context even after owner cancellation.
            let _ = enqueue_pi_event(
                &event_tx,
                &Cx::for_request(),
                PiMsg::HandoffFinished {
                    request_id,
                    event: Box::new(event),
                },
            )
            .await;
        });
        self.scroll_to_bottom();
        None
    }

    pub(super) fn handle_slash_rules(&mut self, args: &str) -> Option<Cmd> {
        let report = super::workspace_reports::rules(&self.cwd, args);
        self.show_workspace_report(report);
        None
    }

    /// Show a shared workspace command's result: its card (if any) in the
    /// transcript, its status line in the footer.
    fn show_workspace_report(&mut self, report: super::workspace_reports::Report) {
        if let Some(card) = report.card {
            self.messages.push(ConversationMessage {
                role: MessageRole::System,
                content: card,
                thinking: None,
                collapsed: false,
            });
            self.scroll_to_bottom();
        }
        self.status_message = Some(report.status);
    }

    /// /add-dir <dir> — grant access to an additional workspace root
    /// (bd-cv653.3.12). Validated, canonicalized, added to the shared handle
    /// every tool consults, and persisted into the session header.
    pub(super) fn handle_slash_add_dir(&mut self, args: &str) -> Option<Cmd> {
        let raw = args.trim();
        if raw.is_empty() {
            self.status_message = Some("Usage: /add-dir <directory>".to_string());
            self.scroll_to_bottom();
            return None;
        }
        let expanded = expand_home_path(raw);
        let canonical = match crate::workspace::validate_new_root(&expanded) {
            Ok(canonical) => canonical,
            Err(err) => {
                self.status_message = Some(err.to_string());
                self.scroll_to_bottom();
                return None;
            }
        };
        let already = self
            .workspace
            .snapshot_or(&self.cwd)
            .contains_canonical(&canonical);
        if !already {
            self.workspace.add_root(&canonical);
        }
        // Persist exactly the live root set: persisting a path the handle
        // rejected as "already covered" would silently promote it to a real
        // root on session resume.
        let roots = self.workspace.additional_roots();
        let persisted = self.session.try_lock().is_ok_and(|mut guard| {
            guard.set_additional_roots(&roots);
            true
        });
        let display = canonical.display().to_string();
        self.status_message = Some(if already {
            format!("Already a workspace root: {display}")
        } else if persisted {
            format!("Workspace root added: {display}")
        } else {
            format!("Workspace root added (not persisted; session busy): {display}")
        });
        self.scroll_to_bottom();
        None
    }

    /// /remove-dir <dir> — revoke an additional workspace root immediately
    /// (bd-cv653.3.12). Tools snapshot the shared set at execution time, so
    /// the next read/edit/search in that root fails closed. The primary cwd
    /// can never be removed.
    pub(super) fn handle_slash_remove_dir(&mut self, args: &str) -> Option<Cmd> {
        let raw = args.trim();
        if raw.is_empty() {
            self.status_message = Some("Usage: /remove-dir <directory>".to_string());
            self.scroll_to_bottom();
            return None;
        }
        let canonical = crate::extensions::safe_canonicalize(&expand_home_path(raw));
        if self.workspace.snapshot_or(&self.cwd).primary() == canonical.as_path() {
            self.status_message = Some("Cannot remove the primary working directory".to_string());
            self.scroll_to_bottom();
            return None;
        }
        let removed = self.workspace.remove_root(&canonical);
        if removed {
            let remaining: Vec<std::path::PathBuf> = self
                .workspace
                .additional_roots()
                .into_iter()
                .filter(|root| root != &canonical)
                .collect();
            if let Ok(mut guard) = self.session.try_lock() {
                guard.set_additional_roots(&remaining);
            }
            self.status_message = Some(format!("Workspace root removed: {}", canonical.display()));
        } else {
            self.status_message = Some(format!("Not a workspace root: {}", canonical.display()));
        }
        self.scroll_to_bottom();
        None
    }

    /// /crash [show|delete] — inspect or clear redacted crash bundles
    /// (bd-cv653.7.12). Bare `/crash` lists bundles; `send` is intentionally
    /// absent from auto-transmission — use the bundle path with your own
    /// transport after reviewing the preview.
    /// `/btw <question>` — ephemeral side question on the smol role
    /// (bd-cv653.3.16). The answer renders as a system card and is never
    /// written to the session JSONL: the call builds a throwaway message
    /// list that shares nothing with the session writer.
    pub(super) fn handle_slash_btw(&mut self, args: &str) -> Option<Cmd> {
        if self.start_side_question(args, None) {
            self.history.push(format!("/btw {}", args.trim()));
            self.clear_side_question_input();
        }
        None
    }

    /// A file command with `side: true` never enters the main input queues,
    /// even when its side client is unavailable or its expansion is empty.
    pub(super) fn submit_side_template(&mut self, input: &str) -> bool {
        let invocation = match SlashCommand::parse(input) {
            Some((SlashCommand::Template, args)) => {
                let args = args.trim();
                let (name, rest) = args.split_once(char::is_whitespace).unwrap_or((args, ""));
                let name = name.trim_start_matches('/');
                if name.is_empty() {
                    return false;
                }
                Some(format!("/{name} {rest}"))
            }
            Some(_) => return false,
            None => None,
        };
        let command = invocation.as_deref().unwrap_or(input);
        let name = command
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_start_matches('/');
        if self
            .extensions
            .as_ref()
            .is_some_and(|manager| manager.has_command(name))
        {
            return false;
        }
        let Some(question) = self.resources.expand_side_prompt(command) else {
            return false;
        };
        if self.start_side_question(&question, Some(input)) {
            self.history.push(input.to_string());
            self.clear_side_question_input();
        }
        true
    }

    fn clear_side_question_input(&mut self) {
        self.input.reset();
        self.input_mode = InputMode::SingleLine;
        self.set_input_height(3);
        self.input.focus();
    }

    /// Returns whether a side request was admitted, so refusals retain the
    /// editor draft. Its title is display-only; the provider sees the expanded
    /// question and screened context, never another authored main-agent turn.
    fn start_side_question(&mut self, args: &str, title: Option<&str>) -> bool {
        let label = title.unwrap_or("/btw").to_string();
        let Some(client) = self.btw_client.clone() else {
            self.status_message = Some(format!(
                "{label} unavailable: no smol role model configured (set --smol or model_roles.smol)"
            ));
            self.scroll_to_bottom();
            return false;
        };
        let question = args.trim().to_string();
        if question.is_empty() {
            self.status_message = Some(title.map_or_else(
                || "Usage: /btw <question>".to_string(),
                |title| format!("{title}: template expansion produced empty output"),
            ));
            self.scroll_to_bottom();
            return false;
        }
        if question
            .len()
            .saturating_add(pi::btw::BTW_SYSTEM_PROMPT.len())
            > pi::text_completion::MAX_INPUT_BYTES
        {
            self.status_message = Some(format!(
                "{label} refused: PI_AUXILIARY_INPUT_LIMIT: side question exceeds the privacy scan budget"
            ));
            self.scroll_to_bottom();
            return false;
        }
        // Screen complete source fields and the question before clipping;
        // a busy agent defers preparation until its remembered credentials
        // are available. Only bounded protected text reaches the provider.
        let prepared = self
            .agent
            .try_lock()
            .ok()
            .map(|agent| client.prepare_with_agent(&agent, &question));
        let agent_busy = prepared.is_none();
        let request = match prepared {
            Some(Ok(request)) => Some(request),
            Some(Err(err)) => {
                self.status_message = Some(format!("{label} refused: {err}"));
                self.scroll_to_bottom();
                return false;
            }
            None => None,
        };
        // asupersync TryLockError carries the guard, so the match temporary
        // would pin the immutable borrow across self mutations (bd-9x70g
        // unblock). Extract an owned decision first, mutate after.
        let (owner_session_id, session_busy) = self.session.try_lock().map_or_else(
            |_| (String::new(), true),
            |session| (session.header.id.clone(), false),
        );
        if session_busy {
            self.status_message = Some(format!("{label} unavailable: session is busy"));
            self.scroll_to_bottom();
            return false;
        }
        self.messages.push(ConversationMessage {
            role: MessageRole::System,
            content: if agent_busy {
                format!("({label}) {question} — queued until the current turn finishes")
            } else {
                format!("({label}) {question}")
            },
            thinking: None,
            collapsed: false,
        });
        self.status_message = Some(if agent_busy {
            format!("({label}) waiting for the current turn...")
        } else {
            format!("({label}) thinking...")
        });
        let runtime = self.runtime_handle.clone();
        let event_tx = self.event_tx.clone();
        let agent = Arc::clone(&self.agent);
        let session = Arc::clone(&self.session);
        runtime.spawn(async move {
            let result = async {
                let request = if let Some(request) = request {
                    request
                } else {
                    let cx = Cx::for_request();
                    let agent = OwnedMutexGuard::lock(agent, &cx).await?;
                    let live_session = OwnedMutexGuard::lock(session, &cx).await?;
                    if live_session.header.id != owner_session_id {
                        return Err(pi::error::Error::validation(
                            "PI_AUXILIARY_SESSION_CHANGED: side question cancelled after session switch",
                        ));
                    }
                    drop(live_session);
                    client.prepare_with_agent(&agent, &question)?
                };
                client.ask_prepared(request).await
            }
            .await;
            // Display-only delivery via the UI event channel; the session
            // writer never sees this message.
            // SessionSystemNote is display-only. PiMsg::System/AgentError
            // reset live agent state (Idle + dropped abort handle), while an
            // answer landing after a session switch must be discarded.
            let message = match result {
                Ok(answer) => format!("({label}) {answer}"),
                Err(err) => format!("({label}) failed: {err}"),
            };
            let msg = PiMsg::SessionSystemNote {
                owner_session_id,
                message,
            };
            let _ = crate::interactive::enqueue_pi_event(&event_tx, &Cx::for_request(), msg).await;
        });
        self.scroll_to_bottom();
        true
    }

    fn completed_tan_event(
        owner_session_id: String,
        completion: &pi::subagents::TanCompletion,
        hub: &pi::agent_hub::SharedHub,
    ) -> PiMsg {
        let card = pi::jobs::push_completion_notice_in_hub(
            &owner_session_id,
            completion.follow_up_text(),
            hub,
        )
        .map_or_else(
            |err| format!("(/tan failed to queue follow-up)\n{err}"),
            |()| completion.card_text(),
        );
        PiMsg::SessionSystemNote {
            owner_session_id,
            message: card,
        }
    }

    /// `/tan <work>` — run tangential work in a background task-role child
    /// (bd-cv653.3.16). The command returns immediately; the child joins the
    /// hub roster as `kind=tan`, renders a display-only completion card, and
    /// queues its summary through the background-jobs follow-up seam for the
    /// parent agent's next idle turn boundary.
    pub(super) fn handle_slash_tan(&mut self, args: &str) -> Option<Cmd> {
        enum TanGate {
            Enabled(
                Option<pi::tools::ToolModelSelection>,
                Option<pi::cost::CostBudget>,
                pi::jobs::JobSessionScope,
            ),
            Disabled,
            Busy,
        }

        let work = args.trim().to_string();
        if work.is_empty() {
            self.status_message = Some("Usage: /tan <work>".to_string());
            self.scroll_to_bottom();
            return None;
        }

        let gate = self.agent.try_lock().map_or(TanGate::Busy, |agent| {
            if agent.has_tool("subagent") {
                let tools = agent.shared_tools().snapshot();
                TanGate::Enabled(
                    tools.model_scope().current(),
                    tools.cost_scope().current(),
                    tools.job_session_scope(),
                )
            } else {
                TanGate::Disabled
            }
        });
        let (parent_model, cost_budget, job_session_scope) = match gate {
            TanGate::Busy => {
                self.status_message = Some("/tan unavailable: agent session is busy".to_string());
                self.scroll_to_bottom();
                return None;
            }
            TanGate::Disabled => {
                self.status_message = Some(
                    "/tan unavailable: enable the opt-in subagent tool with --tools ...subagent"
                        .to_string(),
                );
                self.scroll_to_bottom();
                return None;
            }
            TanGate::Enabled(model, cost, scope) => (model, cost, scope),
        };

        // Same TryLockError-guard temporary pattern as /btw (bd-9x70g).
        let (owner_session_id, session_busy) = self.session.try_lock().map_or_else(
            |_| (String::new(), true),
            |session| (session.header.id.clone(), false),
        );
        if session_busy {
            self.status_message = Some("/tan unavailable: session is busy".to_string());
            self.scroll_to_bottom();
            return None;
        }

        let hub = match job_session_scope.agent_hub_for_session(&owner_session_id) {
            Ok(hub) => hub,
            Err(error) => {
                self.status_message = Some(format!("/tan unavailable: {error}"));
                self.scroll_to_bottom();
                return None;
            }
        };

        let tool = pi::subagents::SubagentTool::new(&self.cwd)
            .with_workspace(self.workspace.clone())
            .with_secrets_settings(self.config.secrets.as_ref())
            .with_role_model_selection(pi::app::subagent_role_selection(&self.config))
            .with_model_config(Some(self.config.clone()))
            .with_parent_model(parent_model)
            .with_cost_budget(cost_budget);
        let runtime = self.runtime_handle.clone();
        let event_tx = self.event_tx.clone();
        let task_cx = Cx::current().unwrap_or_else(Cx::for_request);
        let display_work = work.clone();
        runtime.spawn(pi::agent_hub::with_registry(Arc::clone(&hub), async move {
            let event = match tool.run_background_tan(&work).await {
                Ok(completion) => Self::completed_tan_event(owner_session_id, &completion, &hub),
                Err(err) => PiMsg::SessionSystemNote {
                    owner_session_id,
                    message: format!("(/tan failed)\n{err}"),
                },
            };
            let _ = crate::interactive::enqueue_pi_event(&event_tx, &task_cx, event).await;
        }));

        self.messages.push(ConversationMessage {
            role: MessageRole::System,
            content: format!("(/tan started) {display_work}"),
            thinking: None,
            collapsed: false,
        });
        self.status_message = Some("(/tan) running in background".to_string());
        self.scroll_to_bottom();
        None
    }

    pub(super) fn handle_slash_crash(&mut self, args: &str) -> Option<Cmd> {
        let agent_dir = crate::config::Config::global_dir();
        match args.trim() {
            "" => {
                let bundles = pi::crash::list_bundles(&agent_dir);
                let message = if bundles.is_empty() {
                    "No crash bundles recorded.".to_string()
                } else {
                    bundles
                        .iter()
                        .map(|b| {
                            format!(
                                "{} {} {}{}",
                                b.created_at,
                                b.kind,
                                b.dir.display(),
                                if b.noticed { "" } else { " (new)" }
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                self.messages.push(ConversationMessage {
                    role: MessageRole::System,
                    content: message,
                    thinking: None,
                    collapsed: false,
                });
                self.scroll_to_bottom();
            }
            "show" => {
                let report = pi::crash::show_latest(&agent_dir)
                    .unwrap_or_else(|| "No crash bundles recorded.".into());
                self.messages.push(ConversationMessage {
                    role: MessageRole::System,
                    content: report,
                    thinking: None,
                    collapsed: false,
                });
                self.scroll_to_bottom();
            }
            "delete" => {
                let removed = pi::crash::delete_all(&agent_dir);
                self.status_message = Some(format!("Deleted {removed} crash bundle(s)"));
                self.scroll_to_bottom();
            }
            other => {
                self.status_message = Some(format!("Usage: /crash [show|delete] (got: {other})"));
                self.scroll_to_bottom();
            }
        }
        None
    }

    pub(super) fn handle_slash_omfg(&mut self, args: &str) -> Option<Cmd> {
        let report = super::workspace_reports::omfg(&self.cwd, args);
        self.show_workspace_report(report);
        None
    }

    pub(super) fn handle_slash_commit(&mut self, args: &str) -> Option<Cmd> {
        let report = super::workspace_reports::commit(&self.cwd, args);
        self.show_workspace_report(report);
        None
    }

    pub(super) fn handle_slash_review(&mut self, args: &str) -> Option<Cmd> {
        if self.agent_state != AgentState::Idle {
            self.status_message =
                Some("Review is available after the current request finishes".to_string());
            return None;
        }
        let prepared = self
            .agent
            .try_lock()
            .map_err(|_| pi::error::Error::validation("agent is busy"))
            .and_then(|agent| super::workspace_reports::prepare_review(&self.cwd, args, &agent));
        let request = match prepared {
            Ok(request) => request,
            Err(error) => {
                self.status_message = Some(format!("Review failed: {error}"));
                return None;
            }
        };
        let owner = self
            .session
            .try_lock()
            .ok()
            .map(|session| session.header.id.clone());
        let Some(owner_session_id) = owner else {
            self.status_message = Some("Review unavailable: session is busy".to_string());
            return None;
        };
        let request_id = uuid::Uuid::new_v4().to_string();
        let (abort_handle, abort_signal) = AbortHandle::new();
        self.review_request_id = Some(request_id.clone());
        self.abort_handle = Some(abort_handle);
        self.agent_state = AgentState::Processing;
        self.status_message =
            Some("Reviewing text changes with the current model (Esc to cancel)...".to_string());
        let event_tx = self.event_tx.clone();
        self.runtime_handle.spawn(async move {
            let report = request.run(Some(&abort_signal)).await;
            let message = report.card.unwrap_or(report.status);
            let _ = crate::interactive::enqueue_pi_event(
                &event_tx,
                &Cx::for_request(),
                PiMsg::ReviewFinished {
                    owner_session_id,
                    request_id,
                    message,
                },
            )
            .await;
        });
        self.scroll_to_bottom();
        None
    }

    /// Switch the active model to a role-resolved spec when one is configured.
    #[cfg(test)]
    fn switch_to_role_spec(&mut self, spec: &str, source: &str) -> Result<(), String> {
        let (provider, model_id) = split_provider_model_spec(spec).ok_or_else(|| {
            format!("Invalid model {spec}. Use /model to choose a provider/model pair")
        })?;
        let entry = self
            .requested_model_entry(provider, model_id, true)?
            .ok_or_else(|| {
                format!("Model not found: {spec}. Use /model to inspect registered models")
            })?;
        let key = resolve_model_key_from_default_auth(&entry, &self.cwd);
        if model_requires_configured_credential(&entry) && key.is_none() {
            return Err(format!(
                "Missing credentials for provider {}. Run /login {}",
                entry.model.provider, entry.model.provider
            ));
        }
        let provider_impl = create_runtime_provider(&entry, self.extensions.as_ref(), &self.cwd)
            .map_err(|error| error.to_string())?;
        self.switch_active_model(&entry, provider_impl, key.as_deref(), source)
    }

    /// `/advisor` (bd-cv653.3.3): status + pause/resume for the turn-review
    /// second model.
    fn handle_slash_advisor(&mut self, args: &str) -> Option<Cmd> {
        let configured = self
            .config
            .model_roles
            .as_ref()
            .and_then(|roles| crate::app::role_spec_from_settings(roles, ModelRole::Advisor));
        let report = super::workspace_reports::advisor(configured, args);
        self.show_workspace_report(report);
        None
    }

    fn handle_slash_fast(&mut self, args: &str) -> Option<Cmd> {
        let Some(request) = crate::provider::ServiceTierCommand::parse(args) else {
            self.status_message = Some(crate::provider::ServiceTierCommand::USAGE.to_string());
            return None;
        };
        let Ok(mut agent) = self.agent.try_lock() else {
            self.status_message = Some("Agent busy; try again".to_string());
            return None;
        };
        let entry = agent.handle.session().current_model_entry();
        let provider = agent.provider();
        let result = request.apply(
            &mut agent.stream_options_mut().service_tier,
            provider.name(),
            provider.api(),
            entry.as_ref().and_then(ModelEntry::service_tiers),
        );
        drop(agent);
        self.status_message = Some(result);
        None
    }

    pub(super) fn handle_slash_thinking(&mut self, args: &str) -> Option<Cmd> {
        let clear_command_input = SlashCommand::parse(self.input.value().trim())
            .is_some_and(|(parsed, _)| parsed == SlashCommand::Thinking);
        let value = args.trim();
        if value.is_empty() {
            let current = if self.model_entry.has_fixed_reasoning() {
                "fixed (always on)".to_string()
            } else {
                self.session
                    .try_lock()
                    .ok()
                    .and_then(|guard| guard.header.thinking_level.clone())
                    .unwrap_or_else(|| ThinkingLevel::Off.to_string())
            };
            if clear_command_input {
                self.input.reset();
            }
            self.status_message = Some(format!("Thinking level: {current}"));
            return None;
        }

        let level: ThinkingLevel = match value.parse() {
            Ok(level) => level,
            Err(err) => {
                self.status_message = Some(err);
                return None;
            }
        };

        match self.request_manual_thinking_selection(level) {
            Ok(()) => {
                if clear_command_input {
                    self.input.reset();
                }
            }
            Err(error) => {
                self.status_message = Some(error);
            }
        }
        None
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn handle_slash_scoped_models(&mut self, args: &str) -> Option<Cmd> {
        if self.agent_state == AgentState::Idle
            && let Err(error) = self.refresh_runtime_model_choices()
        {
            self.status_message = Some(error);
            return None;
        }
        let value = args.trim();
        if value.is_empty() {
            self.messages.push(ConversationMessage {
                role: MessageRole::System,
                content: self.format_scoped_models_status(),
                thinking: None,
                collapsed: false,
            });
            self.scroll_to_last_match("Scoped models");
            return None;
        }

        if value.eq_ignore_ascii_case("clear") {
            let previous_patterns = self
                .config
                .enabled_models
                .as_deref()
                .unwrap_or(&[])
                .to_vec();
            self.config.enabled_models = Some(Vec::new());
            self.model_scope.clear();

            let global_dir = Config::global_dir();
            let patch = json!({ "enabled_models": [] });
            let cleared_msg = if previous_patterns.is_empty() {
                "Scoped models cleared (was: all models)".to_string()
            } else {
                format!(
                    "Scoped models cleared: removed {} pattern(s) (was: {})",
                    previous_patterns.len(),
                    previous_patterns.join(", ")
                )
            };
            if let Err(err) = Config::patch_settings_with_roots(
                SettingsScope::Project,
                &global_dir,
                &self.cwd,
                patch,
            ) {
                tracing::warn!("Failed to persist enabled_models: {err}");
                self.status_message = Some(format!("{cleared_msg} (not saved: {err})"));
            } else {
                self.status_message = Some(cleared_msg);
            }
            return None;
        }

        let patterns = parse_scoped_model_patterns(value);
        if patterns.is_empty() {
            self.status_message = Some("Usage: /scoped-models [patterns|clear]".to_string());
            return None;
        }

        let resolved = match resolve_scoped_model_entries(&patterns, &self.available_models) {
            Ok(resolved) => resolved,
            Err(err) => {
                self.status_message =
                    Some(format!("{err}\n  Example: /scoped-models gpt-4*,claude-3*"));
                return None;
            }
        };

        self.model_scope = resolved;
        self.config.enabled_models = Some(patterns.clone());

        let match_count = self.model_scope.len();

        // Build a preview of matched models for the conversation pane.
        let mut preview = String::new();
        if match_count == 0 {
            let _ = writeln!(
                preview,
                "Warning: No models matched patterns: {}",
                patterns.join(", ")
            );
            let _ = writeln!(preview, "Ctrl+P cycling will use all available models.");
        } else {
            let _ = writeln!(preview, "Matching {match_count} model(s):");
            let mut model_names: Vec<String> = self
                .model_scope
                .iter()
                .map(|e| format!("{}/{}", e.model.provider, e.model.id))
                .collect();
            model_names.sort_by_key(|s| s.to_ascii_lowercase());
            model_names.dedup_by(|a, b| a.eq_ignore_ascii_case(b));
            for name in &model_names {
                let _ = writeln!(preview, "  {name}");
            }
        }
        let _ = writeln!(
            preview,
            "Patterns saved. Press Ctrl+P to cycle through matched models."
        );

        self.messages.push(ConversationMessage {
            role: MessageRole::System,
            content: preview,
            thinking: None,
            collapsed: false,
        });
        self.scroll_to_bottom();

        let status = if match_count == 0 {
            "Scoped models updated: 0 matched; cycling will use all available models".to_string()
        } else {
            format!("Scoped models updated: {match_count} matched")
        };
        let global_dir = Config::global_dir();
        let patch = json!({ "enabled_models": patterns });
        if let Err(err) =
            Config::patch_settings_with_roots(SettingsScope::Project, &global_dir, &self.cwd, patch)
        {
            tracing::warn!("Failed to persist enabled_models: {err}");
            self.status_message = Some(format!("{status} (not saved: {err})"));
        } else {
            self.status_message = Some(status);
        }
        None
    }

    pub(super) fn handle_slash_reload(&mut self) -> Option<Cmd> {
        if self.agent_state != AgentState::Idle {
            self.status_message = Some("Cannot reload while processing".to_string());
            return None;
        }

        let config = self.config.clone();
        let cli = self.resource_cli.clone();
        let package_manager = self.package_manager.clone();
        let workspace_trust_guard = self.workspace_trust_guard.clone();
        let cwd = self.cwd.clone();
        let event_tx = self.event_tx.clone();
        let extensions = self.extensions.clone();
        let runtime_handle = self.runtime_handle.clone();
        let task_cx = Cx::current().unwrap_or_else(Cx::for_request);

        runtime_handle.spawn(async move {
            let global_dir = workspace_trust_guard
                .as_ref()
                .map_or_else(Config::global_dir, |guard| guard.global_dir().to_path_buf());
            let loaded = async {
                if let Some(guard) = &workspace_trust_guard {
                    guard.validate_workspace(&cwd)?;
                }
                ResourceLoader::load(&package_manager, &cwd, &config, &cli).await
            }
            .await;
            match loaded {
                Ok(mut resources) => {
                    if let Some(manager) = extensions {
                        let discovered = manager.discover_resources(&cwd, "reload").await;
                        if !discovered.is_empty()
                            && let Err(err) = resources.extend_with_paths(&cwd, &discovered)
                        {
                            tracing::warn!(
                                event = "pi.resources.reload.extension_paths_failed",
                                error = %err,
                                "Failed to apply extension-discovered resource paths"
                            );
                        }
                    }

                    let auth_result =
                        crate::auth::AuthStorage::load_async(global_dir.join("auth.json"))
                            .await
                            .and_then(|mut auth| {
                                auth.set_command_working_directory(&cwd)?;
                                Ok(auth)
                            });
                    let models_error = match auth_result {
                        Ok(auth) => {
                            let models_path = default_models_path(&global_dir);
                            let registry = ModelRegistry::load(&auth, Some(models_path));
                            registry.error().map(ToString::to_string)
                        }
                        Err(err) => Some(format!("Failed to load auth.json: {err}")),
                    };

                    let (diagnostics, diag_count) =
                        build_reload_diagnostics(models_error, &resources);

                    let mut status = format!(
                        "Reloaded resources: {} skills, {} prompts, {} themes",
                        resources.skills().len(),
                        resources.prompts().len(),
                        resources.themes().len()
                    );
                    if diag_count > 0 {
                        let _ = write!(status, " ({diag_count} diagnostics)");
                    }

                    let _ = crate::interactive::enqueue_pi_event(
                        &event_tx,
                        &task_cx,
                        PiMsg::ResourcesReloaded {
                            resources,
                            status,
                            diagnostics,
                        },
                    )
                    .await;
                }
                Err(err) => {
                    let _ = crate::interactive::enqueue_pi_event(
                        &event_tx,
                        &task_cx,
                        PiMsg::AgentError(format!("Failed to reload resources: {err}")),
                    )
                    .await;
                }
            }
        });

        self.status_message = Some("Reloading resources...".to_string());
        None
    }

    /// MCP (Model Context Protocol) server management: list, add, remove,
    /// test, trust lifecycle (bd-cv653.6.1).
    ///
    /// One client registry unifies three config sources: native files
    /// (`.pi/mcp.json`, `.agents/mcp.json`, `~/.pi/agent/mcp.json`,
    /// `--mcp-config`), foreign files (`.claude/`, `.cursor/`, ...), and
    /// extension-registered specs. Server processes are capability-equivalent
    /// to `exec`: they never spawn until acknowledged via `/mcp trust`.
    pub(super) fn handle_slash_mcp(&mut self, args: &str) -> Option<Cmd> {
        let Some(manager) = self.mcp_manager.clone() else {
            self.messages.push(ConversationMessage {
                role: MessageRole::System,
                content: "MCP client is unavailable (bootstrap failed at startup).".to_string(),
                thinking: None,
                collapsed: false,
            });
            return None;
        };
        let trimmed = args.trim();
        if let Some((verb @ ("reauth" | "unauth"), name)) = trimmed.split_once(char::is_whitespace)
        {
            return self.mcp_handle_auth(&manager, verb, name.trim());
        }
        let mut parts = args.split_whitespace();
        let subcommand = parts.next().unwrap_or("list");
        let rest: Vec<&str> = parts.collect();
        match subcommand {
            "reauth" | "unauth" => self.mcp_handle_auth(&manager, subcommand, ""),
            "list" => self.mcp_handle_list(&manager),
            "add" => self.mcp_handle_add(&rest),
            "remove" => self.mcp_handle_remove(&rest),
            "trust" | "deny" | "test" => self.mcp_handle_action(&manager, subcommand, &rest),
            other => {
                self.status_message = Some(format!(
                    "unknown /mcp subcommand {other:?}; expected list|add|remove|test|trust|deny|reauth|unauth"
                ));
                None
            }
        }
    }

    /// `/mcp list`: every server with provenance, trust state, and health.
    fn mcp_handle_list(&mut self, manager: &crate::mcp::McpManager) -> Option<Cmd> {
        let rows = manager.list();
        let mut content = String::from("MCP servers (Model Context Protocol)\n");
        if rows.is_empty() {
            content.push_str(
                "\n  No MCP servers configured. Add one with:\n\
                 \x20   /mcp add <name> <command> [args...]     (stdio server)\n\
                 \x20   /mcp add <name> --url <https://...>     (HTTP server)\n\
                 or create .pi/mcp.json. Foreign configs (.claude/mcp.json,\n\
                 .cursor/mcp.json, ...) are discovered automatically.\n",
            );
        } else {
            let _ = writeln!(content, "\n  {} configured:", rows.len());
            for row in &rows {
                let _ = writeln!(
                    content,
                    "    • {} — {} [{}; trust: {}; {}]",
                    row.name, row.target, row.provenance, row.trust, row.health
                );
            }
            if rows.iter().any(|row| row.trust == "pending") {
                content.push_str(
                    "\nPending servers never spawn. Acknowledge one with /mcp trust <name>.\n",
                );
            }
        }
        for warning in manager.warnings() {
            let _ = writeln!(content, "  ⚠ {warning}");
        }
        self.messages.push(ConversationMessage {
            role: MessageRole::System,
            content,
            thinking: None,
            collapsed: false,
        });
        self.scroll_to_last_match("MCP servers");
        None
    }

    /// `/mcp add <name> <command...>` or `/mcp add <name> --url <url>`.
    fn mcp_handle_add(&mut self, rest: &[&str]) -> Option<Cmd> {
        let Some(name) = rest.first() else {
            self.status_message = Some(
                "usage: /mcp add <name> <command...> | /mcp add <name> --url <url>".to_string(),
            );
            return None;
        };
        let name = (*name).to_string();
        let entry_value = if rest.get(1) == Some(&"--url") {
            let Some(url) = rest.get(2) else {
                self.status_message = Some("/mcp add --url requires a URL".to_string());
                return None;
            };
            serde_json::json!({ "url": url })
        } else {
            match rest.get(1) {
                Some(command) if !command.is_empty() => {
                    let args: Vec<&str> = rest.iter().skip(2).copied().collect();
                    serde_json::json!({ "command": command, "args": args })
                }
                _ => {
                    self.status_message = Some("/mcp add requires a command or --url".to_string());
                    return None;
                }
            }
        };
        let path = self.cwd.join(".pi/mcp.json");
        let result = crate::mcp::config::read_project_config(&path).and_then(|mut value| {
            crate::mcp::config::insert_project_server(&mut value, &name, entry_value)?;
            crate::mcp::config::write_project_config(&path, &value)
        });
        match result {
            Ok(()) => {
                self.messages.push(ConversationMessage {
                    role: MessageRole::System,
                    content: format!(
                        "Added MCP server {name:?} to {}. It is pending trust — run /mcp trust {name} to allow spawning it (takes effect next session for tool mounting).",
                        path.display()
                    ),
                    thinking: None,
                    collapsed: false,
                });
            }
            Err(err) => {
                self.status_message = Some(format!("/mcp add failed: {err}"));
            }
        }
        None
    }

    /// `/mcp remove <name>`.
    fn mcp_handle_remove(&mut self, rest: &[&str]) -> Option<Cmd> {
        let Some(name) = rest.first() else {
            self.status_message = Some("usage: /mcp remove <name>".to_string());
            return None;
        };
        let name = (*name).to_string();
        let path = self.cwd.join(".pi/mcp.json");
        let result = crate::mcp::config::read_project_config(&path).and_then(|mut value| {
            if !crate::mcp::config::remove_project_server(&mut value, &name) {
                return Err(crate::error::Error::tool(
                    "mcp",
                    format!("[MCP_UNKNOWN_SERVER] {name:?} is not in {}", path.display()),
                ));
            }
            crate::mcp::config::write_project_config(&path, &value)
        });
        match result {
            Ok(()) => {
                self.messages.push(ConversationMessage {
                    role: MessageRole::System,
                    content: format!(
                        "Removed MCP server {name:?} from {} (takes effect next session).",
                        path.display()
                    ),
                    thinking: None,
                    collapsed: false,
                });
            }
            Err(err) => self.status_message = Some(format!("/mcp remove failed: {err}")),
        }
        None
    }

    /// Browser login is an operator action, with the same abort lane as a turn.
    /// No agent lock is held while the callback waits for the browser.
    fn mcp_handle_auth(
        &mut self,
        manager: &std::sync::Arc<crate::mcp::McpManager>,
        subcommand: &str,
        name: &str,
    ) -> Option<Cmd> {
        if name.is_empty() || name.contains(['\r', '\n']) {
            self.status_message = Some(format!("usage: /mcp {subcommand} <name>"));
            return None;
        }
        if self.agent_state != AgentState::Idle || self.bash_running {
            self.status_message = Some("MCP authentication needs an idle session".to_string());
            return None;
        }
        let name = name.to_string();
        let subcommand = subcommand.to_string();
        let manager = Arc::clone(manager);
        let agent = Arc::clone(&self.agent);
        let event_tx = self.event_tx.clone();
        let owner = crate::agent_cx::AgentCx::for_current_or_request();
        let (abort_handle, abort_signal) = AbortHandle::new();
        self.abort_handle = Some(abort_handle);
        self.agent_state = AgentState::Processing;
        self.status_message = Some(format!("MCP {subcommand} {name:?} (Esc to cancel)…"));
        let request_id = uuid::Uuid::new_v4().to_string();
        self.mcp_auth_request_id = Some(request_id.clone());
        self.runtime_handle.spawn(async move {
            let output_failed = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let callback_failed = Arc::clone(&output_failed);
            let callback_tx = event_tx.clone();
            let on_url: Arc<dyn Fn(&str) + Send + Sync> = Arc::new(move |url| {
                if callback_tx.try_send(PiMsg::SystemNote(format!(
                    "Open this URL to sign in to the MCP server:\n{url}\n"
                ))).is_err() {
                    callback_failed.store(true, Ordering::Release);
                }
            });
            let work = owner.with_current(async {
                if subcommand == "reauth" {
                    manager.reauthenticate(&name, None, on_url).await
                } else {
                    manager.unauthenticate(&name).await
                }
            });
            let cancelled = async {
                while !abort_signal.is_aborted()
                    && !owner.is_cancel_requested()
                    && !output_failed.load(Ordering::Acquire)
                {
                    owner.time().sleep(std::time::Duration::from_millis(10)).await;
                }
            };
            let outcome = match futures::future::select(
                Box::pin(cancelled), Box::pin(work),
            ).await {
                futures::future::Either::Left(((), pending)) => {
                    drop(pending);
                    Err(crate::error::Error::tool(
                        "mcp", "[MCP_AUTH_CANCELLED] authentication cancelled or sign-in URL could not be delivered",
                    ))
                }
                futures::future::Either::Right((result, _)) => result,
            };
            let cleanup = Cx::for_request();
            if let Ok(agent) = agent.lock(&cleanup).await {
                crate::mcp::reconcile_tools(&manager, &agent.shared_tools());
            }
            let message = match outcome {
                Ok(()) if subcommand == "unauth" =>
                    format!("Removed the managed login for MCP server {name:?}; its connection and tools were retired. Trust is unchanged."),
                Ok(()) => format!("Signed in to MCP server {name:?}; its tool catalog has been refreshed."),
                Err(error) => format!("MCP {name:?}: {error}"),
            };
            let _ = enqueue_pi_event(
                &event_tx, &cleanup, PiMsg::McpAuthFinished { request_id, message },
            ).await;
        });
        None
    }

    /// `/mcp trust|deny|test <name>` — async via the runtime, reporting back
    /// as a system message; newly available tools mount into the live agent.
    #[allow(clippy::option_if_let_else)]
    fn mcp_handle_action(
        &mut self,
        manager: &std::sync::Arc<crate::mcp::McpManager>,
        subcommand: &str,
        rest: &[&str],
    ) -> Option<Cmd> {
        let Some(name) = rest.first() else {
            self.status_message = Some(format!("usage: /mcp {subcommand} <name>"));
            return None;
        };
        let name = (*name).to_string();
        let status_label = name.clone();
        let subcommand = subcommand.to_string();
        let status_verb = subcommand.clone();
        let runtime_handle = self.runtime_handle.clone();
        let event_tx = self.event_tx.clone();
        let agent = Arc::clone(&self.agent);
        let manager = manager.clone();
        let task_cx = Cx::current().unwrap_or_else(Cx::for_request);
        runtime_handle.spawn(async move {
            let outcome = match subcommand.as_str() {
                "deny" => manager.deny(&name).await.map(|()| Vec::new()),
                "test" => manager.test(&name).await,
                _ => manager.trust(&name).await,
            };
            // A refreshed catalog replaces old definitions and removes tools
            // no longer admitted, including deny and failed discovery. Take
            // the Agent lock so publication occurs between its active turns.
            let changed = if let Ok(agent) = agent.lock(&task_cx).await {
                crate::mcp::reconcile_tools(&manager, &agent.shared_tools())
            } else {
                0
            };
            let message = match outcome {
                Ok(_) if subcommand == "deny" => format!("MCP server {name:?} denied and stopped."),
                Ok(tools) => {
                    let verb = if subcommand == "test" {
                        "tested"
                    } else {
                        "trusted"
                    };
                    let mut line = format!(
                        "MCP server {name:?} {verb}: {} tool(s) available.",
                        tools.len()
                    );
                    for tool in tools.iter().take(12) {
                        let _ = writeln!(line, "  • {} — {}", tool.name, tool.description);
                    }
                    if tools.len() > 12 {
                        let _ = writeln!(line, "  … and {} more", tools.len() - 12);
                    }
                    if changed > 0 {
                        let _ = writeln!(
                            line,
                            "Updated {changed} MCP tool definition(s) in the live session."
                        );
                    }
                    line
                }
                Err(err) => format!("MCP {name:?}: {err}"),
            };
            let _ = enqueue_pi_event(&event_tx, &task_cx, PiMsg::System(message)).await;
        });
        self.status_message = Some(format!("MCP {status_verb} {status_label:?} started…"));
        None
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn handle_slash_template(&mut self, args: &str) -> Option<Cmd> {
        if self.agent_state != AgentState::Idle {
            self.status_message = Some("Cannot expand template while processing".to_string());
            return None;
        }

        let trimmed = args.trim();
        if trimmed.is_empty() {
            let templates = self.resources.prompts();
            if templates.is_empty() {
                self.status_message = Some("No prompt templates loaded".to_string());
                return None;
            }

            let mut listing = String::from("Available prompt templates:\n");
            for template in templates {
                if template.description.trim().is_empty() {
                    let _ = writeln!(listing, "  /{}", template.name);
                } else {
                    let _ = writeln!(listing, "  /{} - {}", template.name, template.description);
                }
            }

            self.messages.push(ConversationMessage {
                role: MessageRole::System,
                content: listing,
                thinking: None,
                collapsed: false,
            });
            self.scroll_to_last_match("Available prompt templates");
            return None;
        }

        let history_entry = format!("/template {trimmed}");

        let (name, rest) = trimmed
            .split_once(char::is_whitespace)
            .unwrap_or((trimmed, ""));
        let name = name.trim_start_matches('/');
        if name.is_empty() {
            self.status_message = Some("Usage: /template <name> [args]".to_string());
            return None;
        }

        let raw_input = if rest.trim().is_empty() {
            format!("/{name}")
        } else {
            format!("/{name} {rest}")
        };

        let expanded = {
            let templates = self.resources.prompts();
            if templates.iter().all(|template| template.name != name) {
                self.status_message = Some(format!("Template not found: {name}"));
                return None;
            }
            crate::resources::expand_prompt_template(&raw_input, templates)
        };

        if expanded.trim().is_empty() {
            self.status_message = Some("Template expansion produced empty output".to_string());
            return None;
        }

        let (message_without_refs, file_refs) = self.extract_file_references(&expanded);
        let message_for_agent = message_without_refs.trim().to_string();

        if !file_refs.is_empty() {
            let processed = match process_file_arguments(
                &file_refs,
                &self.cwd,
                crate::tools::FileArgumentOptions::from_config(&self.config),
                self.workspace(),
            ) {
                Ok(processed) => processed,
                Err(err) => {
                    self.status_message = Some(err.to_string());
                    return None;
                }
            };

            let keyword_scan_source = raw_input;
            let mut text = processed.text;
            if !message_for_agent.trim().is_empty() {
                text.push_str(&message_for_agent);
            }

            let mut content = Vec::new();
            if !text.trim().is_empty() {
                content.push(ContentBlock::Text(TextContent::new(text)));
            }
            content.extend(processed.attachments);

            if content.is_empty() {
                self.status_message =
                    Some("Template expansion produced no usable content".to_string());
                return None;
            }

            self.history.push(history_entry);
            let display = super::conversation::content_blocks_to_text(&content);
            return self.submit_content_with_display_and_keyword_source(
                content,
                &display,
                Some(keyword_scan_source),
            );
        }

        if message_for_agent.is_empty() {
            self.status_message = Some("Template expansion produced empty output".to_string());
            return None;
        }

        self.history.push(history_entry);
        let content = vec![ContentBlock::Text(TextContent::new(message_for_agent))];
        let display = super::conversation::content_blocks_to_text(&content);
        self.submit_content_with_display_and_keyword_source(content, &display, Some(raw_input))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AgentState, ForkDraft, LoginAttempt, PendingInput, PendingLoginKind, PendingOAuth, PiApp,
        SlashCommand,
    };
    use super::{
        BashPersistenceOutcome, PiMsg, parse_bash_command, parse_extension_command,
        persist_bash_execution, should_show_startup_oauth_hint, spawn_bash_completion,
    };
    use crate::agent::{Agent, AgentConfig, QueuedAgentMessage};
    use crate::auth::{AuthCredential, AuthStorage};
    use crate::config::Config;
    use crate::extensions::ExtensionManager;
    use crate::keybindings::{AppAction, KeyBindings};
    use crate::model::{
        ContentBlock, Message as ModelMessage, StreamEvent, TextContent, ThinkingLevel, Usage,
        UserContent, UserMessage,
    };
    use crate::models::{ExtensionProviderBinding, ModelEntry, ModelRole};
    use crate::package_manager::PackageManager;
    use crate::provider::{Context, Provider, StreamOptions};
    use crate::provider::{InputType, Model, ModelCost};
    use crate::resources::{ResourceCliOptions, ResourceLoader};
    use crate::session::{Session, SessionEntry, SessionMessage};
    use crate::tools::ToolRegistry;
    use asupersync::Cx;
    use asupersync::runtime::RuntimeBuilder;
    use asupersync::sync::{Mutex, OwnedMutexGuard};
    use bubbletea::{KeyMsg, KeyType};
    use futures::stream;
    use std::collections::{HashMap, HashSet};
    use std::path::{Path, PathBuf};
    use std::pin::Pin;
    use std::sync::{Arc, OnceLock};
    use std::time::{SystemTime, UNIX_EPOCH};
    use tempfile::TempDir;

    struct DummyProvider;

    #[async_trait::async_trait]
    impl Provider for DummyProvider {
        fn name(&self) -> &'static str {
            "dummy"
        }

        fn api(&self) -> &'static str {
            "dummy"
        }

        fn model_id(&self) -> &'static str {
            "dummy-model"
        }

        async fn stream(
            &self,
            _context: &Context<'_>,
            _options: &StreamOptions,
        ) -> crate::error::Result<
            Pin<Box<dyn futures::Stream<Item = crate::error::Result<StreamEvent>> + Send>>,
        > {
            Ok(Box::pin(stream::empty()))
        }
    }

    fn runtime() -> &'static asupersync::runtime::Runtime {
        static RT: OnceLock<asupersync::runtime::Runtime> = OnceLock::new();
        RT.get_or_init(|| {
            RuntimeBuilder::multi_thread()
                .blocking_threads(1, 4)
                .build()
                .expect("build runtime")
        })
    }

    fn excluded_bash_message(command: &str) -> SessionMessage {
        SessionMessage::BashExecution {
            command: command.to_string(),
            output: "side effect completed".to_string(),
            exit_code: 0,
            cancelled: Some(false),
            truncated: Some(false),
            full_output_path: None,
            timestamp: None,
            extra: HashMap::from([(
                "excludeFromContext".to_string(),
                serde_json::Value::Bool(true),
            )]),
        }
    }

    fn assert_exact_excluded_bash_record(
        session: &Session,
        expected_command: &str,
        expected_output: &str,
        expected_timestamp_range: Option<std::ops::RangeInclusive<i64>>,
    ) {
        let records = session
            .entries
            .iter()
            .filter_map(|entry| match entry {
                SessionEntry::Message(message) => match &message.message {
                    SessionMessage::BashExecution {
                        command,
                        output,
                        exit_code,
                        cancelled,
                        truncated,
                        full_output_path,
                        timestamp,
                        extra,
                    } => Some((
                        command,
                        output,
                        exit_code,
                        cancelled,
                        truncated,
                        full_output_path,
                        timestamp,
                        extra,
                    )),
                    _ => None,
                },
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(records.len(), 1, "exactly one bash record must exist");
        let (command, output, exit_code, cancelled, truncated, full_output_path, timestamp, extra) =
            records[0];
        assert_eq!(command, expected_command);
        assert_eq!(output, expected_output);
        assert_eq!(*exit_code, 0);
        assert_eq!(*cancelled, Some(false));
        assert_eq!(*truncated, Some(false));
        assert!(full_output_path.is_none());
        match expected_timestamp_range {
            Some(range) => assert!(
                timestamp
                    .as_ref()
                    .is_some_and(|value| range.contains(value)),
                "bash timestamp {timestamp:?} must fall inside the submission window {range:?}"
            ),
            None => assert!(timestamp.is_none()),
        }
        assert_eq!(
            extra,
            &HashMap::from([(
                "excludeFromContext".to_string(),
                serde_json::Value::Bool(true),
            )])
        );
    }

    /// GH #242: WSL is recognized by its env vars or by the kernel release
    /// string; a plain Linux or macOS host is not.
    #[test]
    fn wsl_is_detected_from_env_or_kernel_release() {
        use super::wsl_detected;
        assert!(wsl_detected(true, None));
        assert!(wsl_detected(
            false,
            Some("5.15.153.1-microsoft-standard-WSL2\n")
        ));
        assert!(!wsl_detected(false, Some("6.8.0-45-generic\n")));
        assert!(!wsl_detected(false, None));
    }

    #[cfg(windows)]
    #[test]
    fn native_clipboard_refuses_text_that_windows_would_truncate() {
        let error = super::set_system_clipboard_text("before\0after").unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
    }

    /// clip.exe gets UTF-16LE with a BOM, so non-ASCII text survives.
    #[test]
    fn clip_exe_payload_is_utf16le_with_bom() {
        let payload = super::clip_exe_payload("é!");
        assert_eq!(payload, vec![0xFF, 0xFE, 0xE9, 0x00, 0x21, 0x00]);
    }

    #[test]
    fn excluded_bash_persistence_success_reopens_exact_record() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::create_with_dir(Some(
            temp.path().join("sessions"),
        ))));
        let cx = Cx::for_testing();

        let persisted_path = runtime().block_on(async {
            let outcome = persist_bash_execution(
                Arc::clone(&session),
                excluded_bash_message("create-once"),
                true,
                &cx,
            )
            .await;
            assert_eq!(outcome, BashPersistenceOutcome::Saved);

            let guard = OwnedMutexGuard::lock(Arc::clone(&session), &cx)
                .await
                .expect("lock saved session");
            guard.path.clone().expect("saved session path")
        });

        let reopened = runtime()
            .block_on(Session::open(persisted_path.to_string_lossy().as_ref()))
            .expect("reopen saved session");
        assert_exact_excluded_bash_record(&reopened, "create-once", "side effect completed", None);
    }

    #[test]
    fn excluded_bash_save_failure_preserves_result_and_warns_against_rerun() {
        let temp = TempDir::new().expect("tempdir");
        let blocked_path = temp.path().join("blocked.jsonl");
        std::fs::create_dir(&blocked_path).expect("create directory at session path");

        let mut raw_session = Session::create_with_dir(Some(temp.path().join("sessions")));
        raw_session.path = Some(blocked_path.clone());
        let session = Arc::new(Mutex::new(raw_session));
        let cx = Cx::for_testing();

        let outcome = runtime().block_on(persist_bash_execution(
            Arc::clone(&session),
            excluded_bash_message("charge-card-once"),
            true,
            &cx,
        ));
        assert_eq!(
            outcome,
            BashPersistenceOutcome::NotConfirmed {
                pending_mutations: Some(1),
                failed_flushes: Some(1),
            }
        );

        let warning = outcome.warning_text().expect("persistence warning");
        assert!(warning.contains("Execution ended and may have performed side effects"));
        assert!(warning.contains("do not rerun"));
        assert!(warning.contains("Pending mutation slots (bounded/coalescing): 1"));
        assert!(warning.contains("Total failed save attempts: 1"));
        assert!(
            !warning.contains(blocked_path.to_string_lossy().as_ref()),
            "user-facing warning should not leak storage paths"
        );

        runtime().block_on(async {
            let guard = OwnedMutexGuard::lock(Arc::clone(&session), &cx)
                .await
                .expect("lock failed-save session");
            assert_exact_excluded_bash_record(
                &guard,
                "charge-card-once",
                "side effect completed",
                None,
            );
            let metrics = guard.autosave_metrics();
            assert_eq!(metrics.pending_mutations, 1);
            assert_eq!(metrics.flush_failed, 1);
        });
    }

    #[test]
    fn excluded_bash_completion_survives_cancelled_command_context() {
        let temp = TempDir::new().expect("tempdir");
        let blocked_path = temp.path().join("blocked.jsonl");
        std::fs::create_dir(&blocked_path).expect("create directory at session path");

        let mut raw_session = Session::create_with_dir(Some(temp.path().join("sessions")));
        raw_session.path = Some(blocked_path);
        let session = Arc::new(Mutex::new(raw_session));
        let (event_tx, mut event_rx) = asupersync::channel::mpsc::channel(4);
        let command_runtime_handle = runtime().handle();
        let completion_runtime_handle = command_runtime_handle.clone();
        let session_for_task = Arc::clone(&session);

        command_runtime_handle.spawn_with_cx(move |command_cx| async move {
            command_cx.set_cancel_requested(true);
            spawn_bash_completion(
                &completion_runtime_handle,
                event_tx,
                Some((
                    session_for_task,
                    excluded_bash_message("side-effect-before-cancellation"),
                    true,
                )),
                "side effect completed\n\n[Output excluded from model context]".to_string(),
            );
        });

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let result = loop {
            match event_rx.try_recv() {
                Ok(message @ PiMsg::BashResult { .. }) => break message,
                Ok(_) | Err(_) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Ok(other) => panic!("unexpected event after bash deadline: {other:?}"),
                Err(err) => panic!("bash completion was not delivered before deadline: {err}"),
            }
        };
        let PiMsg::BashResult { display } = result else {
            unreachable!("loop only exits with BashResult")
        };
        assert!(display.contains("side effect completed"));
        assert!(display.contains("[Persistence warning]"));
        assert!(display.contains("do not rerun"));

        let cx = Cx::for_testing();
        runtime().block_on(async {
            let guard = OwnedMutexGuard::lock(Arc::clone(&session), &cx)
                .await
                .expect("lock completion session");
            assert_exact_excluded_bash_record(
                &guard,
                "side-effect-before-cancellation",
                "side effect completed",
                None,
            );
            assert_eq!(guard.autosave_metrics().pending_mutations, 1);
            assert_eq!(guard.autosave_metrics().flush_failed, 1);
        });
    }

    #[test]
    fn bash_completion_waits_for_event_capacity_instead_of_dropping_terminal_result() {
        let (event_tx, mut event_rx) = asupersync::channel::mpsc::channel(1);
        event_tx
            .try_send(PiMsg::System("occupy channel".to_string()))
            .expect("fill event channel");
        let runtime_handle = runtime().handle();
        spawn_bash_completion(
            &runtime_handle,
            event_tx,
            None,
            "terminal bash result".to_string(),
        );

        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(matches!(
            event_rx.try_recv(),
            Ok(PiMsg::System(message)) if message == "occupy channel"
        ));

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            match event_rx.try_recv() {
                Ok(PiMsg::BashResult { display }) => {
                    assert_eq!(display, "terminal bash result");
                    break;
                }
                Ok(other) => panic!("unexpected event while awaiting bash result: {other:?}"),
                Err(_) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(err) => panic!("bash result was not delivered after capacity freed: {err}"),
            }
        }
    }

    fn build_bash_test_app(
        session: Arc<Mutex<Session>>,
        cwd: &Path,
    ) -> (PiApp, asupersync::channel::mpsc::Receiver<PiMsg>) {
        let current = test_model_entry("dummy", "dummy-model");
        let agent = Agent::new(
            Arc::new(DummyProvider),
            ToolRegistry::new(&[], cwd, None),
            AgentConfig::default(),
        );
        let resources = ResourceLoader::empty(false);
        let resource_cli = ResourceCliOptions {
            no_skills: false,
            no_prompt_templates: false,
            no_extensions: false,
            no_themes: false,
            skill_paths: Vec::new(),
            prompt_paths: Vec::new(),
            extension_paths: Vec::new(),
            theme_paths: Vec::new(),
        };
        let (event_tx, event_rx) = asupersync::channel::mpsc::channel(64);
        let config = Config {
            last_changelog_version: Some(crate::platform::VERSION.to_string()),
            ..Config::default()
        };
        let app = PiApp::new(
            agent,
            session,
            config,
            resources,
            resource_cli,
            cwd.to_path_buf(),
            current.clone(),
            Vec::new(),
            vec![current],
            None,
            Vec::new(),
            event_tx,
            runtime().handle(),
            true,
            false,
            None,
            Some(KeyBindings::new()),
            Vec::new(),
            Usage::default(),
            None,
        );
        (app, event_rx)
    }

    #[test]
    fn reload_reuses_startup_package_trust_and_keeps_explicit_resources() {
        let temp = TempDir::new().expect("tempdir");
        let cwd = temp.path();
        let project_skill = cwd.join(".pi/skills/project-only/SKILL.md");
        let explicit_skill = cwd.join("explicit/explicit-only/SKILL.md");
        std::fs::create_dir_all(project_skill.parent().expect("project skill parent"))
            .expect("create project skill directory");
        std::fs::create_dir_all(explicit_skill.parent().expect("explicit skill parent"))
            .expect("create explicit skill directory");
        std::fs::write(
            &project_skill,
            "---\nname: project-only\ndescription: Project trust sentinel\n---\nProject body.\n",
        )
        .expect("write project skill");
        std::fs::write(cwd.join(".pi/settings.json"), "{}\n")
            .expect("write project trust sentinel");
        std::fs::write(
            &explicit_skill,
            "---\nname: explicit-only\ndescription: Explicit path sentinel\n---\nExplicit body.\n",
        )
        .expect("write explicit skill");

        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, mut event_rx) = build_bash_test_app(session, cwd);
        app.resource_cli.no_prompt_templates = true;
        app.resource_cli.no_extensions = true;
        app.resource_cli.no_themes = true;
        app.resource_cli.skill_paths = vec![explicit_skill.to_string_lossy().to_string()];

        assert!(app.handle_slash_reload().is_none());
        let untrusted = runtime().block_on(async {
            let cx = Cx::for_testing();
            asupersync::time::timeout(
                asupersync::time::wall_now(),
                std::time::Duration::from_secs(30),
                event_rx.recv(&cx),
            )
            .await
            .expect("untrusted reload event before timeout")
            .expect("untrusted reload event")
        });
        let PiMsg::ResourcesReloaded { resources, .. } = untrusted else {
            panic!("unexpected untrusted reload event: {untrusted:?}");
        };
        assert!(
            resources
                .skills()
                .iter()
                .any(|skill| skill.name == "explicit-only"),
            "explicit CLI resources remain authorized in an untrusted workspace"
        );
        assert!(
            resources
                .skills()
                .iter()
                .all(|skill| skill.name != "project-only"),
            "untrusted reload must not rediscover project resources"
        );

        app.set_reload_package_manager(
            PackageManager::new(cwd.to_path_buf()).with_project_trust(true),
            None,
        );
        assert!(app.handle_slash_reload().is_none());
        let trusted = runtime().block_on(async {
            let cx = Cx::for_testing();
            asupersync::time::timeout(
                asupersync::time::wall_now(),
                std::time::Duration::from_secs(30),
                event_rx.recv(&cx),
            )
            .await
            .expect("trusted reload event before timeout")
            .expect("trusted reload event")
        });
        let PiMsg::ResourcesReloaded { resources, .. } = trusted else {
            panic!("unexpected trusted reload event: {trusted:?}");
        };
        for expected in ["explicit-only", "project-only"] {
            assert!(
                resources
                    .skills()
                    .iter()
                    .any(|skill| skill.name == expected),
                "trusted reload should include {expected}"
            );
        }
    }

    fn classic_reload_guard(
        cwd: &Path,
        global_dir: &Path,
        trusted: bool,
    ) -> crate::workspace_trust::WorkspaceTrustGuard {
        let inputs = crate::workspace_trust::TrustInputs {
            cli_trust: trusted,
            trust_all_workspaces: false,
            env_override: None,
            interactive: false,
        };
        let state = crate::workspace_trust::establish(
            cwd,
            &global_dir.join(crate::workspace_trust::TRUST_STORE_FILE),
            &inputs,
            |_| Ok(false),
        )
        .expect("establish launch trust");
        assert_eq!(state.trusted, trusted);
        crate::workspace_trust::WorkspaceTrustGuard::from_established(
            cwd, &state, &inputs, global_dir, None,
        )
    }

    fn receive_reload_event(event_rx: &mut asupersync::channel::mpsc::Receiver<PiMsg>) -> PiMsg {
        runtime().block_on(async {
            let cx = Cx::for_testing();
            asupersync::time::timeout(
                asupersync::time::wall_now(),
                std::time::Duration::from_secs(30),
                event_rx.recv(&cx),
            )
            .await
            .expect("reload event before timeout")
            .expect("reload event")
        })
    }

    #[test]
    fn classic_reload_rejects_changed_packages_and_preserves_loaded_prompts() {
        let workspace = TempDir::new().expect("workspace");
        let global = TempDir::new().expect("global configuration");
        let cwd = workspace.path();
        let project_dir = cwd.join(".pi");
        let prompts = project_dir.join("prompts");
        std::fs::create_dir_all(&prompts).expect("prompt directory");
        let settings_path = project_dir.join("settings.json");
        std::fs::write(&settings_path, r#"{"packages":[]}"#).expect("initial settings");
        let prompt_path = prompts.join("trust-reload-281.md");
        std::fs::write(&prompt_path, "Trusted $1").expect("initial prompt");
        let guard = classic_reload_guard(cwd, global.path(), true);
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, mut event_rx) = build_bash_test_app(session, cwd);
        app.resource_cli = ResourceCliOptions {
            no_skills: true,
            no_prompt_templates: true,
            no_extensions: true,
            no_themes: true,
            skill_paths: Vec::new(),
            prompt_paths: vec![prompt_path.to_string_lossy().into_owned()],
            extension_paths: Vec::new(),
            theme_paths: Vec::new(),
        };
        // Seed an actual loader without resolving any configured packages.
        app.resources = runtime()
            .block_on(ResourceLoader::load(
                &app.package_manager,
                cwd,
                &app.config,
                &app.resource_cli,
            ))
            .expect("initial explicit prompt");
        app.autocomplete.provider.set_catalog(
            crate::autocomplete::AutocompleteCatalog::from_resources(&app.resources),
        );
        app.resource_cli.no_prompt_templates = false;
        app.set_reload_package_manager(
            PackageManager::new(cwd.to_path_buf()).with_project_trust(true),
            Some(guard),
        );
        let session_id = current_session_id(&app);
        std::fs::write(&settings_path, r#"{"packages":["git:./missing-package"]}"#)
            .expect("changed project package");
        std::fs::write(&prompt_path, "Changed $1").expect("changed prompt");

        assert!(app.handle_slash_reload().is_none());
        let event = receive_reload_event(&mut event_rx);
        assert!(matches!(&event, PiMsg::AgentError(error)
            if error.contains("PI_WORKSPACE_TRUST_RESTART_REQUIRED")));
        let _ = app.handle_pi_message(event);
        assert_eq!(
            app.resources.expand_input("/trust-reload-281 #281"),
            "Trusted #281"
        );
        assert_eq!(current_session_id(&app), session_id);
        assert_eq!(app.agent_state, AgentState::Idle);
        for path in [
            "git",
            "npm",
            "packages.lock.json",
            "package-trust-audit.jsonl",
        ] {
            assert!(
                !project_dir.join(path).exists(),
                "created package state: {path}"
            );
        }
    }

    #[test]
    fn classic_reload_keeps_a_denied_launch_inert_despite_a_trusted_manager() {
        let workspace = TempDir::new().expect("workspace");
        let global = TempDir::new().expect("global configuration");
        let cwd = workspace.path();
        let project_dir = cwd.join(".pi");
        let prompts = project_dir.join("prompts");
        std::fs::create_dir_all(&prompts).expect("prompt directory");
        let settings_path = project_dir.join("settings.json");
        let package_settings = r#"{"packages":["git:./missing-package"]}"#;
        std::fs::write(&settings_path, package_settings).expect("untrusted package");
        std::fs::write(prompts.join("trust-reload-project-281.md"), "Project $1")
            .expect("project prompt");
        let explicit_prompt = cwd.join("trust-reload-explicit-281.md");
        std::fs::write(&explicit_prompt, "Explicit $1").expect("explicit prompt");
        let guard = classic_reload_guard(cwd, global.path(), false);
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, mut event_rx) = build_bash_test_app(session, cwd);
        app.resource_cli = ResourceCliOptions {
            no_skills: true,
            no_prompt_templates: false,
            no_extensions: true,
            no_themes: true,
            skill_paths: Vec::new(),
            prompt_paths: vec![explicit_prompt.to_string_lossy().into_owned()],
            extension_paths: Vec::new(),
            theme_paths: Vec::new(),
        };
        app.set_reload_package_manager(
            PackageManager::new(cwd.to_path_buf()).with_project_trust(true),
            Some(guard),
        );

        for settings in [package_settings, "malformed project configuration"] {
            std::fs::write(&settings_path, settings).expect("update untrusted settings");
            assert!(app.handle_slash_reload().is_none());
            let event = receive_reload_event(&mut event_rx);
            assert!(matches!(&event, PiMsg::ResourcesReloaded { .. }));
            let _ = app.handle_pi_message(event);
            assert_eq!(
                app.resources
                    .expand_input("/trust-reload-explicit-281 #281"),
                "Explicit #281"
            );
            assert!(
                app.resources
                    .prompts()
                    .iter()
                    .all(|prompt| prompt.name != "trust-reload-project-281")
            );
            for path in [
                "git",
                "npm",
                "packages.lock.json",
                "package-trust-audit.jsonl",
            ] {
                assert!(
                    !project_dir.join(path).exists(),
                    "created package state: {path}"
                );
            }
        }
    }

    fn stage_private_follow_up(app: &PiApp) {
        let mut agent = app.agent.try_lock().expect("test agent lock");
        agent.queue_follow_up(ModelMessage::User(UserMessage {
            content: UserContent::Text("old-session follow-up".to_string()),
            timestamp: 0,
        }));
    }

    fn current_session_id(app: &PiApp) -> String {
        app.session
            .try_lock()
            .expect("test session lock")
            .header
            .id
            .clone()
    }

    #[cfg(unix)]
    struct ClassicServiceFixture {
        owner: crate::hub::ServiceOwner,
        name: String,
        pid: u32,
        detached: bool,
    }

    #[cfg(unix)]
    impl ClassicServiceFixture {
        fn start(owner: crate::hub::ServiceOwner, cwd: &Path, name: &str, detached: bool) -> Self {
            let snapshot = crate::hub::start(
                &owner,
                &crate::hub::LaunchSpec {
                    name: name.to_string(),
                    program: "sh".to_string(),
                    args: vec![
                        "-c".to_string(),
                        "printf 'ready\\n'; exec sleep 60".to_string(),
                    ],
                    cwd: cwd.to_path_buf(),
                    env: Vec::new(),
                    ready: Some(crate::hub::ReadySpec {
                        log: Some("ready".to_string()),
                        timeout_secs: Some(10),
                        ..crate::hub::ReadySpec::default()
                    }),
                    detached,
                },
            )
            .expect("start classic transition service");
            assert_eq!(snapshot.status, "running");
            Self {
                owner,
                name: name.to_string(),
                pid: snapshot.pid.expect("running service PID"),
                detached,
            }
        }

        fn assert_live(&self) {
            let snapshot = crate::hub::describe(&self.owner, &self.name).unwrap();
            assert_eq!(snapshot.status, "running");
            assert_eq!(snapshot.pid, Some(self.pid));
        }

        fn assert_stopped(&self) {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(12);
            loop {
                let snapshot = crate::hub::describe(&self.owner, &self.name).unwrap();
                if matches!(snapshot.status.as_str(), "killed" | "exited") {
                    assert!(snapshot.pid.is_none());
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "committed transition must reap its departing service"
                );
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            let pid = rustix::process::Pid::from_raw(i32::try_from(self.pid).unwrap()).unwrap();
            assert!(rustix::process::test_kill_process(pid).is_err());
        }
    }

    #[cfg(unix)]
    impl Drop for ClassicServiceFixture {
        fn drop(&mut self) {
            let _ = crate::hub::send_signal(&self.owner, &self.name, sysinfo::Signal::Kill);
            let _ = crate::hub::stop(&self.owner, &self.name);
            if self.detached {
                // A retired driver cannot manage even its accepted detached
                // services. Resume only that durable session's detached
                // fixture through a fresh live registry for final cleanup.
                let scope = crate::jobs::JobSessionScope::fixed(self.owner.session_id());
                let resumed_owner = scope.service_owner(self.owner.session_id());
                let _ = crate::hub::send_signal(&resumed_owner, &self.name, sysinfo::Signal::Kill);
                let _ = crate::hub::stop(&resumed_owner, &self.name);
            }
        }
    }

    #[cfg(unix)]
    fn assert_classic_service_registry_retired(owner: &crate::hub::ServiceOwner, cwd: &Path) {
        let error = crate::hub::start(
            owner,
            &crate::hub::LaunchSpec {
                name: "late-driver-service".to_string(),
                program: "sh".to_string(),
                args: vec!["-c".to_string(), "exit 0".to_string()],
                cwd: cwd.to_path_buf(),
                env: Vec::new(),
                ready: None,
                detached: false,
            },
        )
        .expect_err("a consumed classic driver must permanently close service admission");
        assert!(error.to_string().contains("PI_HUB_SESSION_RETIRED"));
    }

    #[cfg(unix)]
    #[test]
    fn classic_driver_drop_during_initial_session_lock_reaps_owned_services() {
        let _hub_guard = crate::hub::test_lock();
        let temp = TempDir::new().unwrap();
        runtime().block_on(async {
            let source = Session::in_memory();
            let session_id = source.header.id.clone();
            let agent = Agent::new(
                Arc::new(DummyProvider),
                ToolRegistry::new(&[], temp.path(), None),
                AgentConfig::default(),
            );
            let owner = agent.service_owner(session_id.clone());
            let owned =
                ClassicServiceFixture::start(owner.clone(), temp.path(), "driver-owned", false);
            let detached =
                ClassicServiceFixture::start(owner.clone(), temp.path(), "driver-detached", true);
            let foreign_scope = crate::jobs::JobSessionScope::fixed(session_id);
            let foreign = ClassicServiceFixture::start(
                foreign_scope.service_owner(owner.session_id()),
                temp.path(),
                "driver-owned",
                false,
            );
            let store = Arc::new(Mutex::new(source));
            let agent_session = crate::agent::AgentSession::new(
                agent,
                Arc::clone(&store),
                false,
                crate::compaction::ResolvedCompactionSettings::default(),
            );
            let cx = Cx::for_request();
            let held_session = store.lock(&cx).await.unwrap();
            let model = test_model_entry("dummy", "dummy-model");
            let mut driver = Box::pin(crate::interactive::run_interactive(
                agent_session,
                Config::default(),
                model.clone(),
                Vec::new(),
                vec![model],
                None,
                Vec::new(),
                false,
                ResourceLoader::empty(false),
                ResourceCliOptions {
                    no_skills: true,
                    no_prompt_templates: true,
                    no_extensions: true,
                    no_themes: true,
                    skill_paths: Vec::new(),
                    prompt_paths: Vec::new(),
                    extension_paths: Vec::new(),
                    theme_paths: Vec::new(),
                },
                PackageManager::new(temp.path().to_path_buf()),
                None,
                temp.path().to_path_buf(),
                runtime().handle(),
                crate::workspace::WorkspaceHandle::single(temp.path()),
                None,
                None,
                None,
                None,
                None,
            ));
            assert!(futures::poll!(driver.as_mut()).is_pending());
            drop(driver);
            assert_classic_service_registry_retired(&owner, temp.path());
            // Observe the original Drop request while the store remains
            // locked; a rescue shutdown would hide a missing driver guard.
            owned.assert_stopped();
            detached.assert_live();
            foreign.assert_live();
            drop(held_session);
        });
    }

    #[cfg(unix)]
    #[test]
    fn classic_driver_explicit_retirement_settles_every_session_in_its_registry() {
        let _hub_guard = crate::hub::test_lock();
        let temp = TempDir::new().unwrap();
        let scope = crate::jobs::JobSessionScope::fixed("classic-exit");
        let owner = scope.service_owner("classic-exit");
        let next_owner = scope.service_owner("classic-next");
        let owned = ClassicServiceFixture::start(owner.clone(), temp.path(), "driver-owned", false);
        let next =
            ClassicServiceFixture::start(next_owner.clone(), temp.path(), "driver-next", false);
        let detached =
            ClassicServiceFixture::start(owner.clone(), temp.path(), "driver-detached", true);
        let foreign_scope = crate::jobs::JobSessionScope::fixed("classic-exit");
        let foreign = ClassicServiceFixture::start(
            foreign_scope.service_owner("classic-exit"),
            temp.path(),
            "driver-owned",
            false,
        );
        let mut guard =
            crate::interactive::ClassicServiceRegistryGuard(Some(scope.service_owner("")));
        let shutdown = guard.retire();
        assert_classic_service_registry_retired(&owner, temp.path());
        assert_classic_service_registry_retired(&next_owner, temp.path());
        runtime()
            .block_on(crate::interactive::finish_classic_service_cleanup(shutdown))
            .unwrap();
        drop(guard);
        owned.assert_stopped();
        next.assert_stopped();
        detached.assert_live();
        foreign.assert_live();
        assert_classic_service_registry_retired(&owner, temp.path());
        assert_classic_service_registry_retired(&next_owner, temp.path());
    }

    #[cfg(unix)]
    #[test]
    fn classic_new_fork_and_resume_stop_only_departing_owned_services() {
        let _hub_guard = crate::hub::test_lock();
        for operation in ["new-sync", "new-async", "fork", "resume"] {
            let temp = TempDir::new().unwrap();
            let mut initial = Session::create_with_dir(Some(temp.path().join("sessions")));
            initial.header.cwd = temp.path().display().to_string();
            initial.append_model_message(ModelMessage::User(UserMessage {
                content: UserContent::Text("forkable source prompt".to_string()),
                timestamp: 0,
            }));
            runtime().block_on(initial.save()).unwrap();
            let session = Arc::new(Mutex::new(initial));
            let (mut app, mut events) = build_bash_test_app(session, temp.path());
            let original_id = current_session_id(&app);
            let owner = app
                .agent
                .try_lock()
                .unwrap()
                .service_owner(original_id.clone());
            let owned =
                ClassicServiceFixture::start(owner.clone(), temp.path(), "classic-owned", false);
            let detached =
                ClassicServiceFixture::start(owner, temp.path(), "classic-detached", true);
            let foreign_scope = crate::jobs::JobSessionScope::fixed(original_id.clone());
            let foreign = ClassicServiceFixture::start(
                foreign_scope.service_owner(original_id.clone()),
                temp.path(),
                "classic-owned",
                false,
            );
            if operation == "new-async" {
                app.extensions = Some(crate::extensions::ExtensionManager::default());
            }
            match operation {
                "new-sync" | "new-async" => {
                    let _ = app.handle_slash_command(SlashCommand::New, "");
                }
                "fork" => {
                    let _ = app.handle_slash_fork("1");
                }
                "resume" => {
                    let mut target = Session::create_with_dir(Some(temp.path().join("sessions")));
                    target.header.cwd = temp.path().display().to_string();
                    runtime().block_on(target.save()).unwrap();
                    let _ =
                        app.load_session_from_path(target.path.as_ref().unwrap().to_str().unwrap());
                }
                _ => unreachable!(),
            }
            if operation == "new-sync" {
                assert!(matches!(app.agent_state, AgentState::Idle));
                assert!(
                    matches!(
                        crate::hub::describe(&owned.owner, &owned.name)
                            .unwrap()
                            .status
                            .as_str(),
                        "stopping" | "killed" | "exited"
                    ),
                    "the synchronous transition must request stop before returning"
                );
            } else {
                let terminal = runtime().block_on(async {
                    let cx = Cx::for_testing();
                    asupersync::time::timeout(
                        asupersync::time::wall_now(),
                        std::time::Duration::from_secs(20),
                        events.recv(&cx),
                    )
                    .await
                    .unwrap()
                    .unwrap()
                });
                assert!(
                    matches!(terminal, PiMsg::ConversationReset { .. }),
                    "{operation}: {terminal:?}"
                );
                let _ = app.handle_pi_message(terminal);
            }
            assert_ne!(current_session_id(&app), original_id, "{operation}");
            owned.assert_stopped();
            detached.assert_live();
            foreign.assert_live();
        }
    }

    #[cfg(unix)]
    #[test]
    fn classic_rejected_candidate_and_same_id_reload_retain_services() {
        let _hub_guard = crate::hub::test_lock();
        let temp = TempDir::new().unwrap();
        let mut initial = Session::create_with_dir(Some(temp.path().join("sessions")));
        initial.header.cwd = temp.path().display().to_string();
        let session = Arc::new(Mutex::new(initial));
        let (app, _events) = build_bash_test_app(Arc::clone(&session), temp.path());
        let original_id = current_session_id(&app);
        let owner = app
            .agent
            .try_lock()
            .unwrap()
            .service_owner(original_id.clone());
        let service =
            ClassicServiceFixture::start(owner.clone(), temp.path(), "classic-retained", false);
        app.agent.try_lock().unwrap().set_cost_budget(Some(
            crate::cost::CostBudget::new(None, Some(2.0), 0.25).unwrap(),
        ));
        let blocked = temp.path().join("not-a-session-directory");
        std::fs::write(&blocked, "candidate must fail before service shutdown").unwrap();
        let result = runtime().block_on(PiApp::try_install_session(
            &session,
            &app.agent,
            &app.session_action_admission,
            Session::create_with_dir(Some(blocked)),
            Vec::new(),
            None,
            false,
        ));
        assert!(result.is_err());
        assert_eq!(current_session_id(&app), original_id);
        service.assert_live();
        let still_admitted =
            ClassicServiceFixture::start(owner, temp.path(), "classic-still-admitted", false);

        let same_session = session.try_lock().unwrap().clone();
        let warning = runtime()
            .block_on(PiApp::try_install_session(
                &session,
                &app.agent,
                &app.session_action_admission,
                same_session,
                Vec::new(),
                None,
                false,
            ))
            .unwrap();
        assert!(warning.is_none());
        assert_eq!(current_session_id(&app), original_id);
        service.assert_live();
        still_admitted.assert_live();
    }

    #[test]
    fn classic_service_cleanup_warning_keeps_the_new_foreground_turn_owned() {
        let temp = TempDir::new().unwrap();
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, _events) = build_bash_test_app(session, temp.path());
        let owner_session_id = current_session_id(&app);
        let message = runtime()
            .block_on(PiApp::finish_departing_services(Err(
                crate::error::Error::tool("hub", "fixture cleanup failure"),
            )))
            .unwrap();
        assert!(message.contains("Session changed"));
        app.agent_state = AgentState::Processing;
        let (abort, _) = crate::agent::AbortHandle::new();
        app.abort_handle = Some(abort);
        let _ = app.handle_pi_message(PiMsg::SessionSystemNote {
            owner_session_id,
            message: message.clone(),
        });
        assert!(matches!(app.agent_state, AgentState::Processing));
        assert!(app.abort_handle.is_some());
        assert!(app.messages.iter().any(|entry| entry.content == message));
    }

    #[test]
    fn completed_tan_event_keeps_card_and_follow_up_bound_to_the_origin_session() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, mut event_rx) = build_bash_test_app(session, temp.path());
        let origin_session_id = current_session_id(&app);
        let task_marker = "origin-only-tan-task";
        let output_marker = "origin-only-tan-output";
        let completion = pi::subagents::TanCompletion {
            schema: "pi.background-tan.result.v1",
            hub_id: Some("tan-origin-proof".to_string()),
            task: task_marker.to_string(),
            status: "completed".to_string(),
            output: output_marker.to_string(),
            error: None,
            is_error: false,
            workspace_roots: None,
        };
        let expected_card = completion.card_text();
        let expected_follow_up = completion.follow_up_text();
        let origin_hub = app
            .agent
            .try_lock()
            .expect("test agent lock")
            .shared_tools()
            .snapshot()
            .job_session_scope()
            .agent_hub_for_session(&origin_session_id)
            .expect("origin hub");
        let event = PiApp::completed_tan_event(origin_session_id.clone(), &completion, &origin_hub);
        assert!(matches!(
            &event,
            PiMsg::SessionSystemNote {
                owner_session_id,
                message,
            } if owner_session_id == &origin_session_id
                && message == &expected_card
        ));
        assert!(runtime().block_on(async {
            let cx = Cx::for_testing();
            crate::interactive::enqueue_pi_event(&app.event_tx, &cx, event).await
        }));

        let replacement_session = Session::in_memory();
        let replacement_session_id = replacement_session.header.id.clone();
        assert_ne!(replacement_session_id, origin_session_id);
        *app.session.try_lock().expect("replace live session") = replacement_session;
        let messages_before_delivery = app.messages.len();

        let queued_event = runtime().block_on(async {
            let cx = Cx::for_testing();
            asupersync::time::timeout(
                asupersync::time::wall_now(),
                std::time::Duration::from_secs(30),
                event_rx.recv(&cx),
            )
            .await
            .expect("/tan completion event before timeout")
            .expect("/tan completion event")
        });
        let _ = app.handle_pi_message(queued_event);
        assert_eq!(
            app.messages.len(),
            messages_before_delivery,
            "the replacement transcript must discard the origin-bound /tan card"
        );
        assert!(app.messages.iter().all(|message| {
            !message.content.contains(task_marker) && !message.content.contains(output_marker)
        }));

        let foreign_hub = pi::jobs::JobSessionScope::fixed(origin_session_id.clone())
            .agent_hub_for_session(&origin_session_id)
            .expect("separate live hub");
        assert!(
            runtime()
                .block_on(pi::agent_hub::with_registry(foreign_hub, async {
                    pi::jobs::take_completion_notices(&origin_session_id)
                }))
                .is_empty(),
            "another live handle of the saved session must not consume this follow-up"
        );
        let origin_notices = runtime().block_on(pi::agent_hub::with_registry(origin_hub, async {
            pi::jobs::take_completion_notices(&origin_session_id)
        }));
        assert_eq!(
            origin_notices.len(),
            1,
            "the production completion helper must queue exactly one origin follow-up"
        );
        let ModelMessage::User(UserMessage {
            content: UserContent::Text(follow_up),
            ..
        }) = &origin_notices[0]
        else {
            panic!("/tan follow-up must be a user message");
        };
        assert_eq!(follow_up, &expected_follow_up);
        assert!(
            pi::jobs::take_completion_notices(&replacement_session_id).is_empty(),
            "the replacement session must not inherit the origin model follow-up"
        );
    }

    fn assert_staged_transition_rejected(app: &PiApp, original_session_id: &str) {
        assert!(matches!(app.agent_state, AgentState::Idle));
        assert_eq!(current_session_id(app), original_session_id);
        assert!(
            app.status_message
                .as_deref()
                .is_some_and(|status| status.contains("Queued input is still pending"))
        );
    }

    #[test]
    fn new_session_rejects_staged_old_session_delivery() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, _event_rx) = build_bash_test_app(session, temp.path());
        let original_session_id = current_session_id(&app);
        stage_private_follow_up(&app);

        let _ = app.handle_slash_command(SlashCommand::New, "");

        assert_staged_transition_rejected(&app, &original_session_id);
        assert_eq!(
            app.agent
                .try_lock()
                .expect("test agent lock")
                .queued_message_count(),
            1,
            "rejected transition must leave the old-session delivery intact"
        );
    }

    #[test]
    fn classic_fork_preserves_a_lazy_sources_attached_workspace() {
        let temp = TempDir::new().expect("tempdir");
        let fixture = runtime().block_on(crate::session::fork_tests::workspace_fixture(
            temp.path(),
            true,
        ));
        let source = Arc::new(Mutex::new(fixture.source.clone()));
        let (mut app, mut event_rx) = build_bash_test_app(source, &fixture.bound_cwd);

        let _ = app.handle_slash_fork(&fixture.target_id);
        let terminal = runtime().block_on(async {
            let cx = Cx::for_testing();
            asupersync::time::timeout(
                asupersync::time::wall_now(),
                std::time::Duration::from_secs(10),
                event_rx.recv(&cx),
            )
            .await
            .expect("fork event before timeout")
            .expect("fork event")
        });
        assert!(
            matches!(terminal, PiMsg::ConversationReset { .. }),
            "unexpected fork event: {terminal:?}"
        );
        let _ = app.handle_pi_message(terminal);
        assert!(matches!(app.agent_state, AgentState::Idle));
        assert_eq!(app.cwd, fixture.bound_cwd);
        let fork_path = {
            let fork = app.session.try_lock().expect("forked session");
            fixture.assert_workspace(&fork);
            fixture.assert_selected_context(&fork);
            fork.path.clone().expect("persisted fork path")
        };
        let saved = runtime()
            .block_on(Session::open(fork_path.to_str().expect("UTF-8 fork path")))
            .expect("reopen classic fork");
        fixture.assert_workspace(&saved);
        fixture.assert_selected_context(&saved);
        assert_eq!(
            std::fs::read(&fixture.source_file).expect("unchanged source"),
            fixture.source_bytes
        );
    }

    #[test]
    fn classic_fork_rejects_a_newer_attachment_outside_its_runtime_workspace() {
        let temp = TempDir::new().expect("tempdir");
        // Saving the fixture's source initializes its own `sessions` index
        // namespace, so build it apart from the store a fork would write to.
        let fixture_root = temp.path().join("fixture");
        std::fs::create_dir(&fixture_root).expect("fixture root");
        let fixture = runtime().block_on(crate::session::fork_tests::workspace_fixture(
            &fixture_root,
            true,
        ));
        let runtime_cwd = fixture_root
            .join("previous-workspace")
            .canonicalize()
            .expect("runtime workspace");
        assert_eq!(
            crate::session_workdir::require_session_workdir(&fixture.source)
                .expect("lazy active branch still sees its earlier binding"),
            runtime_cwd
        );
        let mut live_source = fixture.source.clone();
        live_source.session_dir = Some(temp.path().join("sessions"));
        let source = Arc::new(Mutex::new(live_source));
        let (mut app, mut event_rx) = build_bash_test_app(source, &runtime_cwd);
        let source_id = current_session_id(&app);

        let _ = app.handle_slash_fork(&fixture.target_id);
        let terminal = runtime().block_on(async {
            let cx = Cx::for_testing();
            asupersync::time::timeout(
                asupersync::time::wall_now(),
                std::time::Duration::from_secs(10),
                event_rx.recv(&cx),
            )
            .await
            .expect("fork error before timeout")
            .expect("fork error")
        });
        assert!(
            matches!(&terminal, PiMsg::AgentError(error) if error.contains("PI_SESSION_WORKDIR_MISMATCH")),
            "unexpected fork event: {terminal:?}"
        );
        let _ = app.handle_pi_message(terminal);
        assert!(matches!(app.agent_state, AgentState::Idle));
        assert_eq!(current_session_id(&app), source_id);
        assert_eq!(app.cwd, runtime_cwd);
        let source = app.session.try_lock().expect("unchanged source session");
        assert_eq!(source.leaf_id(), fixture.source.leaf_id());
        assert_eq!(source.entries.len(), fixture.source.entries.len());
        assert!(!temp.path().join("sessions").exists());
        assert_eq!(
            std::fs::read(&fixture.source_file).expect("unchanged source"),
            fixture.source_bytes
        );
    }

    #[test]
    fn fork_rejects_staged_old_session_delivery() {
        let temp = TempDir::new().expect("tempdir");
        let mut raw_session = Session::in_memory();
        raw_session.append_model_message(ModelMessage::User(UserMessage {
            content: UserContent::Text("fork source".to_string()),
            timestamp: 0,
        }));
        let session = Arc::new(Mutex::new(raw_session));
        let (mut app, _event_rx) = build_bash_test_app(session, temp.path());
        let original_session_id = current_session_id(&app);
        app.message_queue
            .lock()
            .expect("test user queue lock")
            .push_follow_up(QueuedAgentMessage::generated(ModelMessage::User(
                UserMessage {
                    content: UserContent::Text("queued authored delivery".to_string()),
                    timestamp: 0,
                },
            )));

        let _ = app.handle_slash_fork("");

        assert_staged_transition_rejected(&app, &original_session_id);
        assert_eq!(
            app.message_queue
                .lock()
                .expect("test user queue lock")
                .follow_up_len(),
            1
        );
    }

    #[test]
    fn resume_rejects_staged_old_session_delivery() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, _event_rx) = build_bash_test_app(session, temp.path());
        let original_session_id = current_session_id(&app);
        app.injected_queue
            .lock()
            .expect("test injected queue lock")
            .push_follow_up(ModelMessage::User(UserMessage {
                content: UserContent::Text("queued extension delivery".to_string()),
                timestamp: 0,
            }));

        let _ = app.load_session_from_path(
            temp.path()
                .join("unused-session.jsonl")
                .to_string_lossy()
                .as_ref(),
        );

        assert_staged_transition_rejected(&app, &original_session_id);
        assert_eq!(
            app.injected_queue
                .lock()
                .expect("test injected queue lock")
                .pending_count(),
            1
        );
    }

    #[test]
    fn new_session_rejects_unconsumed_pending_input() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, _event_rx) = build_bash_test_app(session, temp.path());
        let original_session_id = current_session_id(&app);
        app.pending_inputs
            .push_back(PendingInput::Text("old-session startup input".to_string()));

        let _ = app.handle_slash_command(SlashCommand::New, "");

        assert_staged_transition_rejected(&app, &original_session_id);
        assert_eq!(app.pending_inputs.len(), 1);
    }

    #[test]
    fn new_session_clears_session_derived_title_and_todo_state() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, _event_rx) = build_bash_test_app(session, temp.path());
        let original_session_id = current_session_id(&app);
        app.title_requested = true;
        app.todo_summary = Some("1/2 todos complete".to_string());
        app.role_model_overrides.insert(
            crate::models::ModelRole::Smol,
            ("fixture-provider".to_string(), "fixture-model".to_string()),
        );

        let _ = app.handle_slash_command(SlashCommand::New, "");

        let new_session_id = current_session_id(&app);
        assert_ne!(new_session_id, original_session_id);
        assert!(!app.title_requested);
        assert!(app.todo_summary.is_none());
        assert!(app.role_model_overrides.is_empty());
        assert_eq!(
            app.displayed_session_id.as_deref(),
            Some(new_session_id.as_str())
        );
    }

    #[test]
    fn session_install_preserves_fork_spend_and_rebinds_new_or_resumed_accounts() {
        let temp = TempDir::new().unwrap();
        let make_session = || {
            let mut s = Session::create_with_dir(Some(temp.path().join("sessions")));
            s.header.cwd = temp.path().display().to_string();
            s
        };
        let session = Arc::new(Mutex::new(make_session()));
        let (app, _events) = build_bash_test_app(Arc::clone(&session), temp.path());
        let original = crate::cost::CostBudget::new(None, Some(2.0), 1.25).unwrap();
        app.agent
            .try_lock()
            .unwrap()
            .set_cost_budget(Some(original.clone()));

        let warning = runtime()
            .block_on(PiApp::try_install_session(
                &session,
                &app.agent,
                &app.session_action_admission,
                make_session(),
                Vec::new(),
                None,
                true,
            ))
            .unwrap();
        assert!(warning.is_none());
        assert!(
            app.agent
                .try_lock()
                .unwrap()
                .cost_budget()
                .unwrap()
                .same_tree(&original)
        );
        assert!(
            (crate::cost::recorded_spend(&session.try_lock().unwrap()).unwrap() - 1.25).abs()
                < f64::EPSILON
        );

        let same_session = session.try_lock().unwrap().clone();
        let warning = runtime()
            .block_on(PiApp::try_install_session(
                &session,
                &app.agent,
                &app.session_action_admission,
                same_session,
                Vec::new(),
                None,
                false,
            ))
            .unwrap();
        assert!(warning.is_none());
        assert!(
            app.agent
                .try_lock()
                .unwrap()
                .cost_budget()
                .unwrap()
                .same_tree(&original)
        );

        let mut resumed = make_session();
        crate::cost::CostBudget::new(None, Some(2.0), 0.5)
            .unwrap()
            .checkpoint(&mut resumed)
            .unwrap();
        let warning = runtime()
            .block_on(PiApp::try_install_session(
                &session,
                &app.agent,
                &app.session_action_admission,
                resumed,
                Vec::new(),
                None,
                false,
            ))
            .unwrap();
        assert!(warning.is_none());
        let resumed_budget = app
            .agent
            .try_lock()
            .unwrap()
            .cost_budget()
            .cloned()
            .unwrap();
        assert!(!resumed_budget.same_tree(&original));
        assert!((resumed_budget.spent() - 0.5).abs() < f64::EPSILON);
        assert!(
            app.agent
                .try_lock()
                .unwrap()
                .shared_tools()
                .snapshot()
                .cost_scope()
                .current()
                .unwrap()
                .same_tree(&resumed_budget)
        );

        let warning = runtime()
            .block_on(PiApp::try_install_session(
                &session,
                &app.agent,
                &app.session_action_admission,
                make_session(),
                Vec::new(),
                None,
                false,
            ))
            .unwrap();
        assert!(warning.is_none());
        let fresh = app
            .agent
            .try_lock()
            .unwrap()
            .cost_budget()
            .cloned()
            .unwrap();
        assert!(!fresh.same_tree(&resumed_budget));
        assert!(fresh.spent().abs() < f64::EPSILON);
        assert!((original.spent() - 1.25).abs() < f64::EPSILON);
    }

    #[test]
    // The cost-cap error carries the exact configured values, so `==` is intended.
    #[allow(clippy::float_cmp)]
    fn saved_fork_install_keeps_late_cost_ancestry_after_the_app_is_dropped() {
        let temp = TempDir::new().unwrap();
        let mut initial = Session::create_with_dir(Some(temp.path().join("sessions")));
        initial.header.cwd = temp.path().display().to_string();
        let session = Arc::new(Mutex::new(initial));
        let (app, _events) = build_bash_test_app(Arc::clone(&session), temp.path());
        let budget = crate::cost::CostBudget::new(None, Some(1.0), 0.0).unwrap();
        budget.record(0.25).unwrap();
        let mut outstanding = budget.start_attempt().unwrap();
        outstanding.observe(0.5).unwrap();
        app.agent
            .try_lock()
            .unwrap()
            .set_cost_budget(Some(budget.clone()));
        let mut fork = Session::create_with_dir(Some(temp.path().join("sessions")));
        fork.header.cwd = temp.path().display().to_string();
        let warning = runtime()
            .block_on(PiApp::try_install_session(
                &session,
                &app.agent,
                &app.session_action_admission,
                fork,
                Vec::new(),
                None,
                true,
            ))
            .unwrap();
        assert!(warning.is_none());
        let fork_path = session.try_lock().unwrap().path.clone().unwrap();
        let bytes = std::fs::read(&fork_path).unwrap();
        drop(app);
        drop(session);
        outstanding.finish(0.75).unwrap();
        drop(outstanding);
        drop(budget);
        assert_eq!(std::fs::read(&fork_path).unwrap(), bytes);
        let reopened = runtime()
            .block_on(Session::open(fork_path.to_str().unwrap()))
            .unwrap();
        let restored = crate::cost::resolve_budget(&reopened, None, None, Some(1.0), None)
            .unwrap()
            .unwrap();
        assert_eq!(restored.spent(), 1.0);
        assert!(
            matches!(restored.admit(), Err(crate::error::Error::CostCap { spent, cap })
            if spent == 1.0 && cap == 1.0)
        );
    }

    #[test]
    #[allow(clippy::float_cmp)] // Exact quarters distinguish durable bills from a refunded attempt.
    fn rejected_cost_candidate_keeps_the_live_account_admitted_and_durable() {
        for preserve_cost in [false, true] {
            let temp = TempDir::new().unwrap();
            let mut initial = Session::create_with_dir(Some(temp.path().join("sessions")));
            initial.header.cwd = temp.path().display().to_string();
            initial.append_message(crate::session::SessionMessage::User {
                content: UserContent::Text("keep this live conversation".to_string()),
                timestamp: Some(0),
            });
            let messages = initial.to_messages_for_current_path();
            let session = Arc::new(Mutex::new(initial));
            let (app, _events) = build_bash_test_app(Arc::clone(&session), temp.path());
            let original_id = current_session_id(&app);
            let budget = crate::cost::CostBudget::new(None, Some(2.0), 0.0).unwrap();
            budget.record(0.25).unwrap();
            {
                let mut agent = app.agent.try_lock().unwrap();
                agent.set_cost_budget(Some(budget.clone()));
                agent.replace_messages(messages.clone());
            }
            let blocked = temp.path().join("not-a-session-directory");
            std::fs::write(&blocked, "keep the candidate failure evidence").unwrap();
            let candidate = Session::create_with_dir(Some(blocked.clone()));
            let result = runtime().block_on(PiApp::try_install_session(
                &session,
                &app.agent,
                &app.session_action_admission,
                candidate,
                Vec::new(),
                None,
                preserve_cost,
            ));
            assert!(result.is_err(), "the candidate save must actually fail");
            assert_eq!(current_session_id(&app), original_id);
            {
                let agent = app.agent.try_lock().unwrap();
                assert!(agent.cost_budget().unwrap().same_tree(&budget));
                assert_eq!(
                    serde_json::to_value(agent.messages()).unwrap(),
                    serde_json::to_value(&messages).unwrap()
                );
                agent
                    .handle
                    .session()
                    .ensure_provider_reentry_allowed()
                    .expect("a rejected candidate must not quarantine the source");
            }
            let source_path = session.try_lock().unwrap().path.clone().unwrap();
            let source_bytes = std::fs::read(&source_path).unwrap();
            let mut admitted = budget
                .start_attempt()
                .expect("later source work remains admitted");
            admitted.finish(0.5).unwrap();
            drop(admitted);
            assert_eq!(budget.spent(), 0.75);
            drop(app);
            drop(session);
            drop(budget);
            assert_eq!(std::fs::read(&source_path).unwrap(), source_bytes);
            assert_eq!(
                std::fs::read_to_string(&blocked).unwrap(),
                "keep the candidate failure evidence"
            );
            let cold = runtime()
                .block_on(Session::open(source_path.to_str().unwrap()))
                .unwrap();
            let recovered = crate::cost::resolve_budget(&cold, None, None, Some(2.0), None)
                .unwrap()
                .unwrap();
            assert_eq!(recovered.spent(), 0.75);
            recovered.admit().unwrap();
        }
    }

    #[test]
    fn new_without_extensions_saves_departing_shared_spend_before_reset() {
        let temp = TempDir::new().unwrap();
        let mut initial = Session::create_with_dir(Some(temp.path().join("sessions")));
        initial.header.cwd = temp.path().display().to_string();
        runtime().block_on(initial.save()).unwrap();
        let source_path = initial.path.clone().unwrap();
        let session = Arc::new(Mutex::new(initial));
        let (mut app, mut events) = build_bash_test_app(session, temp.path());
        let original_id = current_session_id(&app);
        let budget = crate::cost::CostBudget::new(None, Some(1.0), 0.75).unwrap();
        app.agent
            .try_lock()
            .unwrap()
            .set_cost_budget(Some(budget.clone()));
        let _ = app.handle_slash_command(SlashCommand::New, "");
        let terminal = runtime().block_on(async {
            let cx = Cx::for_testing();
            asupersync::time::timeout(
                asupersync::time::wall_now(),
                std::time::Duration::from_secs(10),
                events.recv(&cx),
            )
            .await
            .unwrap()
            .unwrap()
        });
        assert!(
            matches!(terminal, PiMsg::ConversationReset { .. }),
            "{terminal:?}"
        );
        let _ = app.handle_pi_message(terminal);
        assert_ne!(current_session_id(&app), original_id);
        let active = app
            .agent
            .try_lock()
            .unwrap()
            .cost_budget()
            .cloned()
            .unwrap();
        assert!(!active.same_tree(&budget));
        assert!(active.spent().abs() < f64::EPSILON);
        let saved = runtime()
            .block_on(Session::open(source_path.to_str().unwrap()))
            .unwrap();
        assert!((crate::cost::recorded_spend(&saved).unwrap() - 0.75).abs() < f64::EPSILON);
        let original_transcript = std::fs::read(&source_path).unwrap();
        budget.record(0.125).unwrap();
        let saved = runtime()
            .block_on(Session::open(source_path.to_str().unwrap()))
            .unwrap();
        assert!((crate::cost::recorded_spend(&saved).unwrap() - 0.875).abs() < f64::EPSILON);
        assert_eq!(std::fs::read(&source_path).unwrap(), original_transcript);
        assert!(active.spent().abs() < f64::EPSILON);

        // A side question may bill immediately after /new, before the next
        // primary prompt has a chance to save or initialize the replacement.
        let active_path = app
            .session
            .try_lock()
            .unwrap()
            .path
            .clone()
            .expect("new cost account saved before the reset acknowledgement");
        let active_transcript = std::fs::read(&active_path).unwrap();
        active.record(0.5).unwrap();
        drop(active);
        drop(app);
        let cold = runtime()
            .block_on(Session::open(active_path.to_str().unwrap()))
            .unwrap();
        let recovered = crate::cost::resolve_budget(&cold, None, None, Some(1.0), None)
            .unwrap()
            .unwrap();
        assert!((recovered.spent() - 0.5).abs() < f64::EPSILON);
        assert_eq!(std::fs::read(&active_path).unwrap(), active_transcript);
    }

    #[test]
    fn atomic_session_install_does_not_mutate_agent_when_session_is_busy() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (app, _event_rx) = build_bash_test_app(Arc::clone(&session), temp.path());
        let original_session_id = current_session_id(&app);
        app.agent
            .try_lock()
            .expect("test agent lock")
            .add_message(ModelMessage::User(UserMessage {
                content: UserContent::Text("old-agent-history".to_string()),
                timestamp: 0,
            }));
        let held_session = session.try_lock().expect("hold session lock");
        let replacement_message = ModelMessage::User(UserMessage {
            content: UserContent::Text("replacement-history".to_string()),
            timestamp: 0,
        });

        let result = runtime().block_on(PiApp::try_install_session(
            &session,
            &app.agent,
            &app.session_action_admission,
            Session::in_memory(),
            vec![replacement_message],
            None,
            false,
        ));

        assert!(result.is_err());
        drop(held_session);
        assert_eq!(current_session_id(&app), original_session_id);
        let agent = app.agent.try_lock().expect("test agent lock");
        assert_eq!(agent.messages().len(), 1);
        assert!(matches!(
            &agent.messages()[0],
            ModelMessage::User(UserMessage {
                content: UserContent::Text(text),
                ..
            }) if text == "old-agent-history"
        ));
    }

    #[test]
    fn new_session_keeps_the_live_workspace_with_or_without_extensions() {
        let temp = TempDir::new().expect("tempdir");
        let process_cwd = std::env::current_dir().expect("process cwd");
        for with_extensions in [false, true] {
            let session = Arc::new(Mutex::new(Session::in_memory()));
            let (mut app, mut event_rx) = build_bash_test_app(session, temp.path());
            let original_id = current_session_id(&app);
            if with_extensions {
                app.extensions = Some(crate::extensions::ExtensionManager::default());
            }
            let _ = app.handle_slash_command(SlashCommand::New, "");
            if with_extensions {
                let terminal = runtime().block_on(async {
                    let cx = Cx::for_testing();
                    asupersync::time::timeout(
                        asupersync::time::wall_now(),
                        std::time::Duration::from_secs(10),
                        event_rx.recv(&cx),
                    )
                    .await
                    .expect("new-session event before timeout")
                    .expect("new-session event")
                });
                assert!(matches!(terminal, PiMsg::ConversationReset { .. }));
                let _ = app.handle_pi_message(terminal);
            }
            assert_ne!(current_session_id(&app), original_id);
            assert_eq!(
                app.session.try_lock().expect("session lock").header.cwd,
                temp.path().display().to_string()
            );
            assert_eq!(std::env::current_dir().expect("unchanged cwd"), process_cwd);
        }
    }

    #[test]
    fn resume_rejects_another_workspace_without_replacing_the_active_session() {
        let temp = TempDir::new().expect("tempdir");
        let other = temp.path().join("other-workspace");
        std::fs::create_dir(&other).expect("other workspace");
        let mut target = Session::create_with_dir(Some(temp.path().join("sessions")));
        target.header.cwd = other.display().to_string();
        runtime().block_on(target.save()).expect("save target");
        let path = target.path.clone().expect("target path");
        let original_bytes = std::fs::read(&path).expect("original target bytes");
        let source = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, mut event_rx) = build_bash_test_app(source, temp.path());
        let original_id = current_session_id(&app);

        let _ = app.load_session_from_path(path.to_str().expect("UTF-8 target path"));
        let terminal = runtime().block_on(async {
            let cx = Cx::for_testing();
            asupersync::time::timeout(
                asupersync::time::wall_now(),
                std::time::Duration::from_secs(10),
                event_rx.recv(&cx),
            )
            .await
            .expect("resume event before timeout")
            .expect("resume event")
        });
        assert!(matches!(
            &terminal,
            PiMsg::AgentError(message) if message.contains("PI_SESSION_WORKDIR_MISMATCH")
        ));
        let _ = app.handle_pi_message(terminal);
        assert!(matches!(app.agent_state, AgentState::Idle));
        assert_eq!(current_session_id(&app), original_id);
        assert_eq!(
            std::fs::read(&path).expect("unchanged target"),
            original_bytes
        );
    }

    #[test]
    fn resume_marks_processing_before_async_session_load() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, mut event_rx) = build_bash_test_app(session, temp.path());

        let _ = app.load_session_from_path(
            temp.path()
                .join("missing-session.jsonl")
                .to_string_lossy()
                .as_ref(),
        );
        assert!(matches!(app.agent_state, AgentState::Processing));

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let terminal = loop {
            match event_rx.try_recv() {
                Ok(message @ PiMsg::AgentError(_)) => break message,
                Ok(other) => panic!("unexpected resume event: {other:?}"),
                Err(_) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(err) => panic!("resume error was not delivered before deadline: {err}"),
            }
        };
        assert!(
            matches!(app.agent_state, AgentState::Processing),
            "background completion must not mutate UI state before its event is handled"
        );
        let _ = app.handle_pi_message(terminal);
        assert!(matches!(app.agent_state, AgentState::Idle));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn escape_cancels_user_bash_and_keeps_its_result_owner_until_history_is_recorded() {
        let temp = TempDir::new().expect("workspace");
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, mut event_rx) = build_bash_test_app(Arc::clone(&session), temp.path());
        app.save_enabled = false;
        let command = "printf before-abort; printf '%s' \"$$\" > shell.pid; \
            sleep 15 & printf '%s' \"$!\" > child.pid; wait; printf leaked > leaked.txt";
        let _ = app.submit_bash_command(&format!("!!{command}"), command.to_string(), true);
        let signal = app
            .abort_handle
            .as_ref()
            .expect("admitted abort handle")
            .signal();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while std::fs::read_to_string(temp.path().join("child.pid"))
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            .is_none()
        {
            assert!(std::time::Instant::now() < deadline, "shell must start");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        // Delayed provider/background messages do not own this shell's abort
        // handle, and a new foreground submission must preserve its draft.
        for message in [
            PiMsg::System("background notice".to_string()),
            PiMsg::AgentError("background error".to_string()),
            PiMsg::AgentDone {
                usage: None,
                stop_reason: crate::model::StopReason::Stop,
                error_message: None,
            },
        ] {
            let _ = app.handle_pi_message(message);
            assert!(app.bash_running);
            assert!(app.abort_handle.is_some());
            assert_eq!(app.agent_state, AgentState::ToolRunning);
        }
        app.input.set_value("/new");
        let _ = app.submit_message("/new");
        assert_eq!(app.input.value(), "/new");
        let _ = app.handle_action(AppAction::Interrupt, &KeyMsg::from_type(KeyType::Esc));
        assert!(signal.is_aborted());

        let terminal = loop {
            match event_rx.try_recv() {
                Ok(message @ PiMsg::BashResult { .. }) => break message,
                Ok(message) => {
                    let _ = app.handle_pi_message(message);
                }
                Err(_) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(error) => panic!("cancelled Bash did not settle: {error}"),
            }
        };
        assert!(app.bash_running, "UI owner stays live until its terminal");
        assert!(app.abort_handle.is_some());
        let store = session.try_lock().expect("completed history");
        let records: Vec<_> = store
            .entries
            .iter()
            .filter_map(|entry| match entry {
                SessionEntry::Message(message) => match &message.message {
                    SessionMessage::BashExecution {
                        output,
                        cancelled,
                        extra,
                        ..
                    } => Some((output, cancelled, extra)),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(records.len(), 1);
        assert!(records[0].0.contains("before-abort"));
        assert_eq!(*records[0].1, Some(true));
        assert_eq!(records[0].2["excludeFromContext"], true);
        drop(records);
        drop(store);
        assert!(!temp.path().join("leaked.txt").exists());
        let reap_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        for name in ["shell.pid", "child.pid"] {
            let pid = std::fs::read_to_string(temp.path().join(name)).expect("started process");
            let is_running = || {
                std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| {
                    stat.rsplit_once(") ")
                        .is_none_or(|(_, state)| !state.starts_with('Z') && !state.starts_with('X'))
                })
            };
            while is_running() && std::time::Instant::now() < reap_deadline {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert!(!is_running(), "cancelled process is still running: {pid}");
        }
        let _ = app.handle_pi_message(terminal);
        assert!(!app.bash_running);
        assert!(app.abort_handle.is_none());
        assert_eq!(app.agent_state, AgentState::Idle);
        assert!(app.messages.last().unwrap().content.contains("cancelled"));
    }

    #[cfg(unix)]
    #[test]
    fn excluded_bash_production_path_ignores_cancelled_ambient_context_during_cleanup() {
        let temp = TempDir::new().expect("tempdir");
        let blocked_path = temp.path().join("blocked.jsonl");
        std::fs::create_dir(&blocked_path).expect("create directory at session path");

        let mut raw_session = Session::create_with_dir(Some(temp.path().join("sessions")));
        raw_session.path = Some(blocked_path.clone());
        let session = Arc::new(Mutex::new(raw_session));
        let (mut app, mut event_rx) = build_bash_test_app(Arc::clone(&session), temp.path());

        let cancelled_ambient = Cx::for_testing();
        cancelled_ambient.set_cancel_requested(true);
        let _current_cx = Cx::set_current(Some(cancelled_ambient));

        let command = "printf side-effect-output";
        let submitted_at = chrono::Utc::now().timestamp_millis();
        let _ = app.submit_bash_command(&format!("! {command}"), command.to_string(), true);
        assert!(
            app.bash_running,
            "command should be marked running until its result is handled"
        );

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let result_message = loop {
            match event_rx.try_recv() {
                Ok(message @ PiMsg::BashResult { .. }) => break message,
                Ok(_) | Err(_) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Ok(other) => panic!("unexpected event after bash deadline: {other:?}"),
                Err(err) => panic!("bash result was not delivered before deadline: {err}"),
            }
        };

        let PiMsg::BashResult { display } = &result_message else {
            unreachable!("loop only exits with BashResult")
        };
        assert!(display.contains("side-effect-output"));
        assert!(display.contains("[Output excluded from model context]"));
        assert!(display.contains("[Persistence warning]"));
        assert!(display.contains("do not rerun"));
        let delivered_at = chrono::Utc::now().timestamp_millis();
        assert!(
            !display.contains(blocked_path.to_string_lossy().as_ref()),
            "user-facing result should not leak storage paths"
        );

        let _ = app.handle_pi_message(result_message);
        assert!(
            !app.bash_running,
            "handling the terminal result must clear running state"
        );
        let visible = app.messages.last().expect("visible bash result");
        assert!(visible.content.contains("side-effect-output"));
        assert!(visible.content.contains("[Persistence warning]"));

        runtime().block_on(async {
            let cx = Cx::for_testing();
            let guard = OwnedMutexGuard::lock(Arc::clone(&session), &cx)
                .await
                .expect("lock production session");
            assert_exact_excluded_bash_record(
                &guard,
                command,
                "side-effect-output",
                Some(submitted_at..=delivered_at),
            );
            let metrics = guard.autosave_metrics();
            assert_eq!(metrics.pending_mutations, 1);
            assert_eq!(metrics.flush_failed, 1);
        });
    }

    /// `!cmd` used to submit its output as a prompt, so every shell command
    /// started a model turn. OMP's bash runner records the run instead: the
    /// output joins the context the next prompt sends, and nothing runs now.
    #[test]
    fn bang_command_is_recorded_for_the_next_prompt_without_starting_a_turn() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::create_with_dir(Some(
            temp.path().join("sessions"),
        ))));
        let (mut app, mut event_rx) = build_bash_test_app(Arc::clone(&session), temp.path());

        let command = "printf bang-output";
        let _ = app.submit_bash_command(&format!("!{command}"), command.to_string(), false);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let display = loop {
            match event_rx.try_recv() {
                Ok(PiMsg::BashResult { display }) => break display,
                Ok(_) | Err(_) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Ok(other) => panic!("unexpected event after bash deadline: {other:?}"),
                Err(err) => panic!("bash result was not delivered before deadline: {err}"),
            }
        };
        assert!(display.contains("bang-output"), "{display}");
        assert!(!display.contains("[Output excluded"), "{display}");

        let follow_up = app.handle_pi_message(PiMsg::BashResult { display });
        assert!(follow_up.is_none(), "a `!` run must not start a turn");
        assert_eq!(app.agent_state, AgentState::Idle);

        runtime().block_on(async {
            let cx = Cx::for_testing();
            let guard = OwnedMutexGuard::lock(Arc::clone(&session), &cx)
                .await
                .expect("lock session");
            let records = guard
                .entries
                .iter()
                .filter_map(|entry| match entry {
                    SessionEntry::Message(message) => match &message.message {
                        SessionMessage::BashExecution {
                            command,
                            output,
                            extra,
                            ..
                        } => Some((command.clone(), output.clone(), extra.is_empty())),
                        _ => None,
                    },
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(
                records,
                vec![(command.to_string(), "bang-output".to_string(), true)]
            );
            let context = serde_json::to_string(&guard.to_messages_for_current_path())
                .expect("serialize context");
            assert!(context.contains("bang-output"), "{context}");
        });
    }

    fn empty_auth_storage() -> AuthStorage {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("pi_auth_storage_test_{nonce}.json"));
        AuthStorage::load(path).expect("load empty auth storage")
    }

    fn test_model_entry(provider: &str, id: &str) -> ModelEntry {
        ModelEntry {
            model: Model {
                id: id.to_string(),
                name: id.to_string(),
                api: "openai-responses".to_string(),
                provider: provider.to_string(),
                base_url: "https://example.test/v1".to_string(),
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
            api_key: Some("test-key".to_string()),
            headers: HashMap::new(),
            auth_header: true,
            compat: None,
            oauth_config: None,
        }
    }

    fn manual_selection_fixture() -> (
        TempDir,
        PiApp,
        asupersync::channel::mpsc::Receiver<PiMsg>,
        ModelEntry,
    ) {
        let directory = TempDir::new().unwrap();
        let session = Arc::new(Mutex::new(Session::create_with_dir(Some(
            directory.path().to_path_buf(),
        ))));
        session.try_lock().unwrap().set_model_header(
            Some("dummy".to_string()),
            Some("dummy-model".to_string()),
            Some("off".to_string()),
        );
        let (mut app, events) = build_bash_test_app(session, directory.path());
        let target = test_model_entry("openai", "manual-selection-target");
        let catalog = vec![app.model_entry.clone(), target.clone()];
        app.available_models = catalog.clone();
        runtime().block_on(async {
            let mut agent = app.agent.try_lock().unwrap();
            agent.handle.session_mut().set_model_registry(
                crate::models::ModelRegistry::from_entries_for_tests(catalog),
            );
            agent.handle.session_mut().persist_session().await.unwrap();
        });
        (directory, app, events, target)
    }

    fn manual_selection_completion(
        events: &mut asupersync::channel::mpsc::Receiver<PiMsg>,
    ) -> PiMsg {
        runtime().block_on(async {
            let cx = Cx::for_testing();
            let event = asupersync::time::timeout(
                asupersync::time::wall_now(),
                std::time::Duration::from_secs(10),
                events.recv(&cx),
            )
            .await
            .expect("model selection must finish")
            .expect("model selection completion");
            assert!(matches!(event, PiMsg::ModelSelectionFinished { .. }));
            event
        })
    }

    fn auth_recovery_fixture() -> (
        TempDir,
        PiApp,
        asupersync::channel::mpsc::Receiver<PiMsg>,
        PathBuf,
        ModelEntry,
    ) {
        let (directory, mut app, events, _target) = manual_selection_fixture();
        let auth_path = directory.path().join("recovery-auth.json");
        let mut auth = AuthStorage::empty_at(auth_path.clone());
        auth.set(
            "dummy",
            AuthCredential::ApiKey {
                key: "revoked-test-key".to_string(),
            },
        );
        auth.save().unwrap();
        let mut current = app.model_entry.clone();
        current.api_key = Some("revoked-test-key".to_string());
        let mut local = test_model_entry("recovery-local", "local-chat");
        local.api_key = None;
        local.auth_header = false;
        local.model.api = "openai-completions".to_string();
        local.model.base_url = "http://127.0.0.1:1234/v1".to_string();
        let catalog = vec![current.clone(), local.clone()];
        app.model_entry = current.clone();
        *app.model_entry_shared.lock().unwrap() = current;
        app.available_models = catalog.clone();
        app.config.enabled_models = Some(Vec::new());
        {
            let mut agent = app.agent.try_lock().unwrap();
            agent.handle.session_mut().set_model_registry(
                crate::models::ModelRegistry::from_entries_for_tests(catalog),
            );
            agent.handle.session_mut().set_auth_storage(auth);
            agent.stream_options_mut().api_key = Some("revoked-test-key".to_string());
        }
        (directory, app, events, auth_path, local)
    }

    #[test]
    fn classic_logout_waits_for_durable_recovery_without_reusing_a_revoked_picker_key() {
        let (_directory, mut app, mut events, auth_path, local) = auth_recovery_fixture();
        let path = app.session.try_lock().unwrap().path.clone().unwrap();
        let original_bytes = std::fs::read(&path).unwrap();
        let provider = app.agent.try_lock().unwrap().provider();
        let gate = app.session_action_admission.clone();
        let held = runtime()
            .block_on(gate.acquire(&Cx::for_testing()))
            .unwrap();
        app.input.set_value("unfinished draft");
        app.pending_inputs
            .push_back(PendingInput::Text("queued work".to_string()));
        assert!(
            app.handle_slash_logout_with_auth_path("dummy", &auth_path)
                .is_none()
        );
        assert!(
            AuthStorage::load(auth_path.clone())
                .unwrap()
                .get("dummy")
                .is_none()
        );
        let request = app
            .model_selection
            .as_ref()
            .expect("durable recovery owner");
        assert_eq!(request.source, "auth-sync");
        assert!(super::model_entry_matches(&request.selected, &local));
        assert!(
            app.pending_credential_sync.is_none(),
            "selection now owns admission"
        );
        assert_eq!(
            app.available_models[0].api_key.as_deref(),
            Some("revoked-test-key"),
            "the stale picker cache must not be used to admit a recovery model"
        );
        assert_eq!(app.model, "dummy/dummy-model");
        assert_eq!(app.input.value(), "unfinished draft");
        assert_eq!(app.pending_inputs.len(), 1);
        assert_eq!(std::fs::read(&path).unwrap(), original_bytes);
        assert!(
            !app.status_message
                .as_deref()
                .unwrap()
                .contains("Switched model:")
        );
        assert!(app.submit_message("unfinished draft").is_none());
        assert_eq!(app.input.value(), "unfinished draft");
        assert!(app.handle_pi_message(PiMsg::RunPending).is_none());
        assert_eq!(app.pending_inputs.len(), 1);
        let auth_bytes = std::fs::read(&auth_path).unwrap();
        assert!(
            app.handle_slash_logout_with_auth_path("recovery-local", &auth_path)
                .is_none()
        );
        assert_eq!(std::fs::read(&auth_path).unwrap(), auth_bytes);
        assert_eq!(app.model_selection.as_ref().unwrap().source, "auth-sync");
        drop(held);
        let event = manual_selection_completion(&mut events);
        assert!(matches!(
            &event,
            PiMsg::ModelSelectionFinished { error: None, .. }
        ));
        assert!(
            app.handle_pi_message(event).is_some(),
            "queued work may resume after save"
        );
        assert!(app.model_selection.is_none());
        assert_eq!(app.input.value(), "unfinished draft");
        assert_eq!(app.pending_inputs.len(), 1);
        assert_eq!(app.model, "recovery-local/local-chat");
        let status = app.status_message.as_deref().unwrap();
        assert!(
            status.contains("Removed stored credentials for dummy."),
            "{status}"
        );
        assert!(status.contains("Switched model:"), "{status}");
        let agent = app.agent.try_lock().unwrap();
        assert!(!Arc::ptr_eq(&provider, &agent.provider()));
        assert!(agent.stream_options().api_key.is_none());
        drop(agent);
        let reopened = runtime()
            .block_on(Session::open(&path.display().to_string()))
            .unwrap();
        assert_eq!(
            reopened.effective_model_for_current_path(),
            Some(("recovery-local".to_string(), "local-chat".to_string()))
        );
        assert_eq!(
            reopened
                .entries_for_current_path()
                .into_iter()
                .filter(|entry| matches!(entry, SessionEntry::ModelChange(_)))
                .count(),
            1
        );
    }

    #[test]
    fn classic_logout_recovery_save_failure_preserves_runtime_branch_and_draft() {
        let (directory, mut app, mut events, auth_path, local) = auth_recovery_fixture();
        runtime().block_on(async {
            app.agent
                .try_lock()
                .unwrap()
                .handle
                .arm_prewalk(crate::prewalk::PrewalkTarget {
                    provider: local.model.provider.clone(),
                    model: local.model.id.clone(),
                    thinking: Some(ThinkingLevel::High),
                })
                .await
                .unwrap();
        });
        let (provider, thinking, max_tokens, compaction, prewalk) = {
            let agent = app.agent.try_lock().unwrap();
            (
                agent.provider(),
                agent.handle.thinking_level(),
                agent.stream_options().max_tokens,
                agent.handle.compaction_settings().context_window_tokens,
                agent.handle.prewalk_target().cloned(),
            )
        };
        let before = {
            let session = app.session.try_lock().unwrap();
            (
                session.path.clone().unwrap(),
                serde_json::to_value(&session.header).unwrap(),
                serde_json::to_value(&session.entries).unwrap(),
            )
        };
        let bytes = std::fs::read(&before.0).unwrap();
        let blocked = directory.path().join("blocked-auth-selection.jsonl");
        std::fs::create_dir(&blocked).unwrap();
        app.session.try_lock().unwrap().path = Some(blocked);
        app.input.set_value("preserved draft");
        app.pending_inputs
            .push_back(PendingInput::Text("queued work".to_string()));
        assert!(
            app.handle_slash_logout_with_auth_path("", &auth_path)
                .is_none()
        );
        let event = manual_selection_completion(&mut events);
        let error = match &event {
            PiMsg::ModelSelectionFinished {
                error: Some(error), ..
            } => error.clone(),
            other => panic!("recovery must report its failed save: {other:?}"),
        };
        assert!(app.handle_pi_message(event).is_none());
        assert!(app.model_selection.is_none());
        assert!(app.pending_inputs_paused_by_model_selection);
        assert!(app.handle_pi_message(PiMsg::RunPending).is_none());
        assert_eq!(app.input.value(), "preserved draft");
        assert_eq!(app.pending_inputs.len(), 1);
        assert!(app.status_message.as_deref().unwrap().contains(&error));
        assert!(
            !app.status_message
                .as_deref()
                .unwrap()
                .contains("Switched model:")
        );
        assert!(AuthStorage::load(auth_path).unwrap().get("dummy").is_none());
        let agent = app.agent.try_lock().unwrap();
        assert!(Arc::ptr_eq(&provider, &agent.provider()));
        assert_eq!(
            agent.handle.model(),
            ("dummy".to_string(), "dummy-model".to_string())
        );
        assert!(
            agent.stream_options().api_key.is_none(),
            "revocation still takes effect"
        );
        assert_eq!(agent.stream_options().max_tokens, max_tokens);
        assert_eq!(agent.handle.thinking_level(), thinking);
        assert_eq!(
            agent.handle.compaction_settings().context_window_tokens,
            compaction
        );
        assert_eq!(agent.handle.prewalk_target(), prewalk.as_ref());
        assert!(
            agent
                .handle
                .session()
                .ensure_provider_reentry_allowed()
                .as_ref()
                .is_err_and(crate::error::Error::is_session_persistence)
        );
        let session = app.session.try_lock().unwrap();
        assert_eq!(serde_json::to_value(&session.header).unwrap(), before.1);
        assert_eq!(serde_json::to_value(&session.entries).unwrap(), before.2);
        assert_eq!(std::fs::read(&before.0).unwrap(), bytes);
    }

    #[test]
    fn classic_auth_recovery_refuses_cancelled_or_quarantined_selection_without_mutation() {
        for quarantine in [false, true] {
            let (_directory, mut app, mut events, auth_path, _local) = auth_recovery_fixture();
            let provider = app.agent.try_lock().unwrap().provider();
            let before = {
                let session = app.session.try_lock().unwrap();
                (
                    session.path.clone().unwrap(),
                    serde_json::to_value(&session.header).unwrap(),
                    serde_json::to_value(&session.entries).unwrap(),
                )
            };
            let bytes = std::fs::read(&before.0).unwrap();
            app.input.set_value("retained draft");
            app.pending_inputs.push_back(PendingInput::Continue);
            {
                let _ambient = if quarantine {
                    app.agent
                        .try_lock()
                        .unwrap()
                        .handle
                        .session()
                        .provider_admission_gate()
                        .block("unresolved persistence failure".to_string());
                    None
                } else {
                    let cancelled = Cx::for_testing();
                    cancelled.set_cancel_requested(true);
                    Some(Cx::set_current(Some(cancelled)))
                };
                assert!(
                    app.handle_slash_logout_with_auth_path("", &auth_path)
                        .is_none()
                );
            }
            assert!(app.model_selection.is_none());
            assert!(
                app.pending_credential_sync.is_some(),
                "failed recovery remains admitted"
            );
            assert!(
                !app.pending_inputs_paused_by_model_selection,
                "auth has its own owner"
            );
            assert!(events.try_recv().is_err());
            let status = app.status_message.as_deref().unwrap();
            assert!(
                status.contains(if quarantine {
                    "quarantined"
                } else {
                    "Cancelled"
                }),
                "{status}"
            );
            assert_eq!(app.pending_inputs.len(), 1);
            assert_eq!(app.input.value(), "retained draft");
            let agent = app.agent.try_lock().unwrap();
            assert!(Arc::ptr_eq(&provider, &agent.provider()));
            assert!(agent.stream_options().api_key.is_none());
            let session = app.session.try_lock().unwrap();
            assert_eq!(serde_json::to_value(&session.header).unwrap(), before.1);
            assert_eq!(serde_json::to_value(&session.entries).unwrap(), before.2);
            assert_eq!(std::fs::read(&before.0).unwrap(), bytes);
        }
    }

    #[test]
    fn classic_auth_recovery_stays_inside_effective_scope_and_workspace_provider_policy() {
        for policy in [
            "unmatched",
            "logged-out-only",
            "global-disabled",
            "workspace-disabled",
            "embedder-scope",
            "explicit-empty",
        ] {
            let (directory, mut app, mut events, auth_path, local) = auth_recovery_fixture();
            match policy {
                "unmatched" => {
                    app.config.enabled_models = Some(vec!["missing-provider/missing-model".into()]);
                }
                "logged-out-only" => {
                    app.config.enabled_models = Some(vec!["dummy/dummy-model".into()]);
                }
                "global-disabled" => {
                    app.config.disabled_providers = Some(vec![" RECOVERY-LOCAL ".into()]);
                }
                "workspace-disabled" => {
                    app.config.model_scope_overrides =
                        Some(vec![crate::config::ModelScopeOverride {
                            path: directory.path().display().to_string(),
                            enabled_models: None,
                            disabled_providers: Some(vec!["recovery-local".into()]),
                        }]);
                }
                "embedder-scope" => {
                    app.config.enabled_models = None;
                    app.model_scope = vec![app.model_entry.clone()];
                }
                "explicit-empty" => {
                    app.model_scope = vec![app.model_entry.clone()];
                    app.config.model_scope_overrides =
                        Some(vec![crate::config::ModelScopeOverride {
                            path: directory.path().display().to_string(),
                            enabled_models: Some(vec!["dummy/dummy-model".into()]),
                            disabled_providers: None,
                        }]);
                }
                _ => unreachable!(),
            }
            app.input.set_value("draft");
            app.pending_inputs.push_back(PendingInput::Continue);
            assert!(
                app.handle_slash_logout_with_auth_path("", &auth_path)
                    .is_none()
            );
            if policy == "explicit-empty" {
                assert!(super::model_entry_matches(
                    &app.model_selection.as_ref().unwrap().selected,
                    &local
                ));
                let completion = manual_selection_completion(&mut events);
                assert!(matches!(
                    &completion,
                    PiMsg::ModelSelectionFinished { error: None, .. }
                ));
                let _ = app.handle_pi_message(completion);
                assert!(app.pending_credential_sync.is_none());
            } else {
                assert!(app.model_selection.is_none(), "{policy}");
                assert!(app.pending_credential_sync.is_some(), "{policy}");
                assert!(events.try_recv().is_err(), "{policy}");
                assert!(
                    app.status_message
                        .as_deref()
                        .unwrap()
                        .contains("scope and provider")
                );
                assert!(app.handle_pi_message(PiMsg::RunPending).is_none());
                assert!(app.submit_message("draft").is_none());
                assert_eq!(app.model, "dummy/dummy-model");
            }
            assert_eq!(app.input.value(), "draft");
            assert_eq!(app.pending_inputs.len(), 1);
        }
    }

    #[test]
    fn classic_auth_recovery_uses_native_scope_aliases_and_declared_pattern_order() {
        let (_directory, mut app, _events, _auth_path, local) = auth_recovery_fixture();
        let router = test_model_entry("openrouter", "ordered-model");
        let registry = crate::models::ModelRegistry::from_entries_for_tests(vec![
            local.clone(),
            router.clone(),
        ]);
        app.config.enabled_models = Some(vec![
            "open-router/ordered-model:high".to_string(),
            "recovery-local/local-chat".to_string(),
        ]);
        let choices = app.auth_recovery_model_choices(&registry);
        assert_eq!(choices.len(), 2);
        assert!(super::model_entry_matches(&choices[0], &router));
        assert!(super::model_entry_matches(&choices[1], &local));
        app.config.disabled_providers = Some(vec![" OPEN-ROUTER ".to_string()]);
        let choices = app.auth_recovery_model_choices(&registry);
        assert_eq!(choices.len(), 1);
        assert!(super::model_entry_matches(&choices[0], &local));
    }

    #[test]
    fn classic_login_to_another_provider_recovers_only_an_unready_active_model() {
        for current_ready in [false, true] {
            let (_directory, mut app, mut events, auth_path, local) = auth_recovery_fixture();
            let mut target = test_model_entry("new-auth-provider", "new-chat");
            target.api_key = None;
            let mut auth = AuthStorage::load(auth_path.clone()).unwrap();
            if !current_ready {
                let _ = auth.remove("dummy");
                auth.save().unwrap();
            }
            {
                let mut agent = app.agent.try_lock().unwrap();
                agent.handle.session_mut().set_model_registry(
                    crate::models::ModelRegistry::from_entries_for_tests(vec![
                        app.model_entry.clone(),
                        local.clone(),
                        target.clone(),
                    ]),
                );
                agent.handle.adopt_auth_storage(auth.clone());
            }
            auth.set(
                "new-auth-provider",
                AuthCredential::ApiKey {
                    key: "new-provider-test-key".to_string(),
                },
            );
            auth.save().unwrap();
            let path = app.session.try_lock().unwrap().path.clone().unwrap();
            let bytes = std::fs::read(&path).unwrap();
            let id = app.begin_login_attempt(&auth_path).unwrap();
            app.pending_oauth = Some(PendingOAuth {
                provider: "new-auth-provider".to_string(),
                kind: PendingLoginKind::ApiKey,
                verifier: String::new(),
                oauth_config: None,
                device_code: None,
                redirect_uri: None,
            });
            assert!(
                app.handle_pi_message(PiMsg::LoginFinished {
                    attempt_id: id,
                    error: None,
                    retry: false,
                })
                .is_none()
            );
            assert!(app.login_attempt.is_none());
            if current_ready {
                assert!(app.model_selection.is_none());
                assert!(app.pending_credential_sync.is_none());
                assert!(events.try_recv().is_err());
                assert_eq!(app.model, "dummy/dummy-model");
                assert_eq!(std::fs::read(&path).unwrap(), bytes);
                app.refresh_runtime_model_choices().unwrap();
                assert!(
                    app.available_models.iter().any(|entry| {
                        super::model_entry_matches(entry, &target)
                            && entry.api_key.as_deref() == Some("new-provider-test-key")
                    }),
                    "native selectors must discover newly authenticated models"
                );
            } else {
                assert!(
                    super::model_entry_matches(
                        &app.model_selection.as_ref().unwrap().selected,
                        &target
                    ),
                    "the just-authenticated provider precedes the already-ready local fallback"
                );
                assert!(
                    runtime()
                        .block_on(app.settle_model_selection_for_test(&mut events))
                        .is_none()
                );
                assert_eq!(app.model, "new-auth-provider/new-chat");
                let reopened = runtime()
                    .block_on(Session::open(&path.display().to_string()))
                    .unwrap();
                assert_eq!(
                    reopened.effective_model_for_current_path(),
                    Some(("new-auth-provider".to_string(), "new-chat".to_string()))
                );
            }
        }
    }

    #[test]
    fn classic_credential_refresh_survives_retry_exhaustion_and_keeps_other_pause_owners() {
        for model_paused in [false, true] {
            let (_directory, mut app, mut events, auth_path, _local) = auth_recovery_fixture();
            app.pending_inputs_paused_by_model_selection = model_paused;
            app.pending_inputs_paused_by_time_cap = true;
            app.pending_inputs_paused_by_plan_control = true;
            app.pending_inputs.push_back(PendingInput::Continue);
            app.input.set_value("retained foreground draft");
            let owner = Arc::clone(&app.agent);
            let held = owner.try_lock().unwrap();
            assert!(
                app.handle_slash_logout_with_auth_path("", &auth_path)
                    .is_some()
            );
            let request_id = app.pending_credential_sync.as_ref().unwrap().id.clone();
            assert!(
                app.handle_pi_message(PiMsg::SessionEventRetry {
                    event: Box::new(PiMsg::CredentialUpdated {
                        request_id: request_id.clone()
                    }),
                    attempts_remaining: 0,
                })
                .is_none()
            );
            assert!(
                app.pending_credential_sync.is_some(),
                "retry exhaustion retains admission"
            );
            assert!(app.submit_message("retained foreground draft").is_none());
            assert!(app.handle_pi_message(PiMsg::RunPending).is_none());
            assert_eq!(app.pending_inputs.len(), 1);
            assert_eq!(app.input.value(), "retained foreground draft");
            assert_eq!(
                held.stream_options().api_key.as_deref(),
                Some("revoked-test-key")
            );
            // A newer file revision arrives while the owner is still busy.
            let mut latest = AuthStorage::load(auth_path.clone()).unwrap();
            latest.set(
                "dummy",
                AuthCredential::ApiKey {
                    key: "newest-test-key".to_string(),
                },
            );
            latest.save().unwrap();
            drop(held);
            assert!(
                app.handle_pi_message(PiMsg::CredentialUpdated {
                    request_id: request_id.clone(),
                })
                .is_some()
            );
            assert!(app.pending_credential_sync.is_none());
            assert!(app.model_selection.is_none());
            assert_eq!(app.pending_inputs_paused_by_model_selection, model_paused);
            assert!(app.pending_inputs_paused_by_time_cap);
            assert!(app.pending_inputs_paused_by_plan_control);
            assert!(app.handle_pi_message(PiMsg::RunPending).is_none());
            assert_eq!(app.pending_inputs.len(), 1);
            assert_eq!(
                app.agent
                    .try_lock()
                    .unwrap()
                    .stream_options()
                    .api_key
                    .as_deref(),
                Some("newest-test-key")
            );
            assert!(
                !app.status_message
                    .as_deref()
                    .unwrap()
                    .contains("still busy")
            );
            assert!(events.try_recv().is_err());
            let status = app.status_message.clone();
            assert!(
                app.handle_pi_message(PiMsg::CredentialUpdated { request_id })
                    .is_none()
            );
            assert_eq!(
                app.status_message, status,
                "a retired timer has no authority"
            );
            assert_eq!(app.input.value(), "retained foreground draft");
        }
    }

    #[test]
    fn classic_pending_auth_blocks_owned_inputs_until_the_latest_file_can_be_adopted() {
        let (_directory, mut app, mut events, auth_path, _local) = auth_recovery_fixture();
        let owner = Arc::clone(&app.agent);
        let held = owner.try_lock().unwrap();
        assert!(
            app.handle_slash_logout_with_auth_path("", &auth_path)
                .is_some()
        );
        let request_id = app.pending_credential_sync.as_ref().unwrap().id.clone();
        assert!(
            app.handle_pi_message(PiMsg::SessionEventRetry {
                event: Box::new(PiMsg::CredentialUpdated { request_id }),
                attempts_remaining: 0,
            })
            .is_none()
        );
        std::fs::write(&auth_path, "{invalid auth").unwrap();
        drop(held);
        let content = vec![
            ContentBlock::Text(TextContent::new("attached prompt")),
            ContentBlock::Image(crate::model::ImageContent {
                data: "aGVsbG8=".to_string(),
                mime_type: "image/png".to_string(),
            }),
        ];
        app.input.set_value("retained draft");
        let history = app.history.entries().len();
        let messages = app.messages.len();
        assert!(app.submit_message("retained draft").is_none());
        assert!(app.pending_credential_sync.is_some());
        assert!(
            app.status_message
                .as_deref()
                .unwrap()
                .contains("Could not refresh credentials")
        );
        assert_eq!(app.input.value(), "retained draft");
        assert_eq!(app.history.entries().len(), history);
        assert_eq!(app.messages.len(), messages);
        assert!(
            app.submit_content_with_display_and_keyword_source(
                content.clone(),
                "attached prompt",
                Some("original keyword source".to_string()),
            )
            .is_none()
        );
        assert!(matches!(app.pending_inputs.back(),
            Some(PendingInput::ContentWithKeywordSource { content: queued, keyword_scan_source })
                if serde_json::to_value(queued).unwrap() == serde_json::to_value(&content).unwrap()
                    && keyword_scan_source == "original keyword source"
        ));
        let queue = format!("{:?}", app.pending_inputs);
        assert!(app.handle_pi_message(PiMsg::RunPending).is_none());
        assert_eq!(format!("{:?}", app.pending_inputs), queue);
        let session_id = app.session.try_lock().unwrap().header.id.clone();
        app.fork_draft = Some(ForkDraft {
            owner_session_id: session_id,
            branch_anchor: None,
            text: "retained draft".to_string(),
            content,
        });
        assert!(app.submit_message("edited fork draft").is_none());
        assert!(app.fork_draft.is_some());
        assert_eq!(app.history.entries().len(), history);
        assert_eq!(app.messages.len(), messages);
        assert_eq!(format!("{:?}", app.pending_inputs), queue);
        app.fork_draft = None;
        // Repairing the auth file does not require another /logout. The next
        // typed prompt adopts the revocation before selecting a replacement.
        AuthStorage::empty_at(auth_path).save().unwrap();
        assert!(app.submit_message("retained draft").is_none());
        assert!(app.pending_credential_sync.is_none());
        assert!(app.model_selection.is_some());
        assert_eq!(app.input.value(), "retained draft");
        assert_eq!(app.history.entries().len(), history);
        assert_eq!(app.messages.len(), messages);
        let completion = manual_selection_completion(&mut events);
        assert!(matches!(
            &completion,
            PiMsg::ModelSelectionFinished { error: None, .. }
        ));
        let _ = app.handle_pi_message(completion);
        assert_eq!(app.model, "recovery-local/local-chat");
        assert!(
            app.agent
                .try_lock()
                .unwrap()
                .stream_options()
                .api_key
                .is_none()
        );
        assert_eq!(format!("{:?}", app.pending_inputs), queue);
    }

    #[test]
    fn classic_stale_credential_revision_and_session_cannot_claim_newer_ui() {
        let (_directory, mut app, mut events, auth_path, _local) = auth_recovery_fixture();
        let owner = Arc::clone(&app.agent);
        let held = owner.try_lock().unwrap();
        assert!(
            app.handle_slash_logout_with_auth_path("", &auth_path)
                .is_some()
        );
        let retired_id = app.pending_credential_sync.as_ref().unwrap().id.clone();
        assert!(
            app.schedule_credential_sync(
                "dummy".to_string(),
                auth_path.clone(),
                "Newest credential update.".to_string(),
            )
            .is_some()
        );
        let current_id = app.pending_credential_sync.as_ref().unwrap().id.clone();
        assert_ne!(retired_id, current_id);
        app.session_action_admission.advance_generation();
        app.status_message = Some("new session owns the display".to_string());
        app.input.set_value("new session draft");
        app.pending_inputs
            .push_back(PendingInput::Text("new session work".to_string()));
        app.pending_inputs_paused_by_model_selection = true;
        assert!(
            app.handle_pi_message(PiMsg::SessionEventRetry {
                event: Box::new(PiMsg::CredentialUpdated {
                    request_id: retired_id
                }),
                attempts_remaining: 0,
            })
            .is_none()
        );
        assert_eq!(app.pending_credential_sync.as_ref().unwrap().id, current_id);
        std::fs::write(&auth_path, "{invalid auth").unwrap();
        drop(held);
        assert!(
            app.handle_pi_message(PiMsg::CredentialUpdated {
                request_id: current_id.clone(),
            })
            .is_none()
        );
        assert!(app.pending_credential_sync.is_some());
        assert_eq!(
            app.status_message.as_deref(),
            Some("new session owns the display")
        );
        AuthStorage::empty_at(auth_path).save().unwrap();
        assert!(
            app.handle_pi_message(PiMsg::CredentialUpdated {
                request_id: current_id,
            })
            .is_none()
        );
        assert!(
            app.pending_credential_sync.is_none(),
            "revocation still reaches the new owner"
        );
        assert!(
            app.model_selection.is_none(),
            "old auth intent cannot select its model"
        );
        assert_eq!(app.model, "dummy/dummy-model");
        assert!(
            app.agent
                .try_lock()
                .unwrap()
                .stream_options()
                .api_key
                .is_none()
        );
        assert_eq!(
            app.status_message.as_deref(),
            Some("new session owns the display")
        );
        assert_eq!(app.input.value(), "new session draft");
        assert_eq!(app.pending_inputs.len(), 1);
        assert!(app.pending_inputs_paused_by_model_selection);
        assert!(events.try_recv().is_err());
    }

    #[test]
    fn classic_login_can_release_its_auth_block_without_releasing_other_queue_pauses() {
        let (_directory, mut app, mut events, auth_path, _local) = auth_recovery_fixture();
        app.config.enabled_models = Some(vec!["dummy/dummy-model".to_string()]);
        app.pending_inputs_paused_by_time_cap = true;
        app.pending_inputs.push_back(PendingInput::Continue);
        assert!(
            app.handle_slash_logout_with_auth_path("", &auth_path)
                .is_none()
        );
        assert!(app.pending_credential_sync.is_some());
        assert!(!app.pending_inputs_paused_by_model_selection);
        let mut auth = AuthStorage::load(auth_path.clone()).unwrap();
        auth.set(
            "dummy",
            AuthCredential::ApiKey {
                key: "restored-test-key".to_string(),
            },
        );
        auth.save().unwrap();
        assert!(
            app.schedule_credential_sync(
                "dummy".to_string(),
                auth_path,
                "Restored credentials for dummy.".to_string(),
            )
            .is_some()
        );
        assert!(app.pending_credential_sync.is_none());
        assert!(app.model_selection.is_none());
        assert!(!app.pending_inputs_paused_by_model_selection);
        assert!(app.pending_inputs_paused_by_time_cap);
        assert!(app.handle_pi_message(PiMsg::RunPending).is_none());
        assert_eq!(app.pending_inputs.len(), 1);
        assert_eq!(
            app.agent
                .try_lock()
                .unwrap()
                .stream_options()
                .api_key
                .as_deref(),
            Some("restored-test-key")
        );
        assert_eq!(
            app.status_message.as_deref(),
            Some("Restored credentials for dummy.")
        );
        assert!(events.try_recv().is_err());
    }

    #[test]
    fn classic_auth_picker_and_failed_manual_choice_do_not_release_turn_admission() {
        let (_directory, mut app, mut events, auth_path, _local) = auth_recovery_fixture();
        app.config.enabled_models = Some(vec!["dummy/dummy-model".to_string()]);
        app.input.set_value("retained draft");
        app.pending_inputs.push_back(PendingInput::Continue);
        assert!(
            app.handle_slash_logout_with_auth_path("", &auth_path)
                .is_none()
        );
        assert!(app.pending_credential_sync.is_some());
        assert!(app.handle_slash_model("").is_none());
        assert!(app.model_selector.is_some());
        assert!(
            app.pending_credential_sync.is_some(),
            "opening a picker is not a handoff"
        );
        assert!(
            app.available_models
                .iter()
                .find(|entry| entry.model.provider == "dummy")
                .unwrap()
                .api_key
                .is_none(),
            "picker metadata must lose its cached stored key"
        );
        assert!(
            app.handle_model_selector_key(&KeyMsg::from_type(KeyType::Esc))
                .is_none()
        );
        assert!(app.model_selector.is_none());
        assert!(app.pending_credential_sync.is_some());
        assert!(app.handle_slash_model("dummy/dummy-model").is_none());
        assert!(
            app.status_message
                .as_deref()
                .unwrap()
                .contains("Missing credentials")
        );
        assert!(app.pending_credential_sync.is_some());
        assert!(app.model_selection.is_none());
        assert!(app.handle_pi_message(PiMsg::RunPending).is_none());
        assert!(app.submit_message("retained draft").is_none());
        assert_eq!(app.input.value(), "retained draft");
        assert_eq!(app.pending_inputs.len(), 1);
        assert!(app.history.entries().is_empty());
        assert!(events.try_recv().is_err());
        // An explicit choice may repair the session outside automatic scope.
        assert!(
            app.handle_slash_model("recovery-local/local-chat")
                .is_none()
        );
        assert!(app.pending_credential_sync.is_none());
        assert!(app.model_selection.is_some());
        let completion = manual_selection_completion(&mut events);
        assert!(matches!(
            &completion,
            PiMsg::ModelSelectionFinished { error: None, .. }
        ));
        let _ = app.handle_pi_message(completion);
        assert_eq!(app.model, "recovery-local/local-chat");
        assert_eq!(app.input.value(), "retained draft");
        assert_eq!(app.pending_inputs.len(), 1);
    }

    #[test]
    fn classic_logout_keeps_valid_inline_cli_and_credential_free_active_models() {
        for kind in ["inline", "cli", "credential-free"] {
            let (_directory, mut app, mut events, auth_path, local) = auth_recovery_fixture();
            let mut current = app.model_entry.clone();
            current.api_key = (kind == "inline").then(|| "inline-test-key".to_string());
            current.auth_header = kind != "credential-free";
            app.model_entry = current.clone();
            *app.model_entry_shared.lock().unwrap() = current.clone();
            app.available_models = vec![current.clone(), local.clone()];
            {
                let mut agent = app.agent.try_lock().unwrap();
                agent.handle.session_mut().set_model_registry(
                    crate::models::ModelRegistry::from_entries_for_tests(vec![current, local]),
                );
                if kind == "cli" {
                    agent
                        .handle
                        .session_mut()
                        .set_recovery_cli_api_key(Some("cli-test-key".to_string()));
                }
            }
            let path = app.session.try_lock().unwrap().path.clone().unwrap();
            let bytes = std::fs::read(&path).unwrap();
            assert!(
                app.handle_slash_logout_with_auth_path("", &auth_path)
                    .is_none()
            );
            assert!(app.pending_credential_sync.is_none(), "{kind}");
            assert!(app.model_selection.is_none(), "{kind}");
            assert!(events.try_recv().is_err());
            assert_eq!(app.model, "dummy/dummy-model");
            let expected = match kind {
                "inline" => Some("inline-test-key"),
                "cli" => Some("cli-test-key"),
                "credential-free" => None,
                _ => unreachable!(),
            };
            assert_eq!(
                app.agent
                    .try_lock()
                    .unwrap()
                    .stream_options()
                    .api_key
                    .as_deref(),
                expected
            );
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn classic_thinking_command_commits_without_credentials_or_retiring_fallback() {
        use crate::model::ThinkingLevel;

        let (_directory, mut app, mut events, target) = manual_selection_fixture();
        let mut current = app.model_entry.clone();
        current.api_key = None;
        current.auth_header = true;
        app.model_entry = current.clone();
        *app.model_entry_shared.lock().unwrap() = current.clone();
        {
            let mut agent = app.agent.try_lock().unwrap();
            agent.handle.session_mut().set_model_registry(
                crate::models::ModelRegistry::from_entries_for_tests(vec![
                    current.clone(),
                    target.clone(),
                ]),
            );
            agent.stream_options_mut().api_key = None;
            assert!(
                agent
                    .handle
                    .session()
                    .ensure_manual_model_credentials(&current)
                    .is_err(),
                "the fixture must reject a model selection without credentials"
            );
        }
        {
            let mut session = app.session.try_lock().unwrap();
            session.append_model_change_with_role_and_failover(
                "dummy".to_string(),
                "dummy-model".to_string(),
                Some("failover".to_string()),
                Some(crate::session::ModelChangeFailover {
                    primary_provider: target.model.provider.clone(),
                    primary_model_id: target.model.id.clone(),
                    primary_thinking_level: Some("off".to_string()),
                    fallback_provider: "dummy".to_string(),
                    fallback_model_id: "dummy-model".to_string(),
                    chain_position: Some(1),
                    cooldown_deadline: Some(chrono::Utc::now().to_rfc3339()),
                    cooldown_secs: Some(0),
                    lifecycle_id: Some("classic-thinking-choice".to_string()),
                }),
            );
        }
        runtime().block_on(async {
            let mut agent = app.agent.try_lock().unwrap();
            agent.handle.session_mut().persist_session().await.unwrap();
            assert!(
                agent
                    .handle
                    .arm_prewalk(crate::prewalk::PrewalkTarget {
                        provider: target.model.provider.clone(),
                        model: target.model.id.clone(),
                        thinking: Some(ThinkingLevel::High),
                    })
                    .await
                    .unwrap()
                    .is_some()
            );
        });
        let provider = app.agent.try_lock().unwrap().provider();
        let (path, provenance) = {
            let session = app.session.try_lock().unwrap();
            (
                session.path.clone().unwrap(),
                serde_json::to_value(session.active_failover_provenance_for_current_path())
                    .unwrap(),
            )
        };
        let mut committed_entries = None;
        let mut committed_bytes = None;
        for _ in 0..2 {
            assert!(
                app.handle_slash_command(SlashCommand::Thinking, "high")
                    .is_none()
            );
            assert!(
                app.model_selection.is_some(),
                "reasoning must use the durable selection owner"
            );
            assert!(
                runtime()
                    .block_on(app.settle_model_selection_for_test(&mut events))
                    .is_none()
            );
            let reopened = runtime()
                .block_on(Session::open(&path.display().to_string()))
                .unwrap();
            assert_eq!(
                reopened
                    .effective_thinking_level_for_current_path()
                    .as_deref(),
                Some("high")
            );
            assert_eq!(
                serde_json::to_value(reopened.active_failover_provenance_for_current_path())
                    .unwrap(),
                provenance
            );
            assert_eq!(
                reopened
                    .entries_for_current_path()
                    .into_iter()
                    .filter(|entry| matches!(entry, SessionEntry::ModelChange(_)))
                    .count(),
                1,
                "changing effort must not append a manual model choice"
            );
            assert_eq!(
                reopened
                    .entries_for_current_path()
                    .into_iter()
                    .filter(|entry| matches!(entry, SessionEntry::ThinkingLevelChange(_)))
                    .count(),
                1,
                "repeating the effective level must not duplicate history"
            );
            let entries = serde_json::to_value(&reopened.entries).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            if let Some(previous) = &committed_entries {
                assert_eq!(&entries, previous);
            }
            if let Some(previous) = &committed_bytes {
                assert_eq!(&bytes, previous);
            }
            committed_entries = Some(entries);
            committed_bytes = Some(bytes);
            let agent = app.agent.try_lock().unwrap();
            assert_eq!(agent.handle.thinking_level(), Some(ThinkingLevel::High));
            assert!(agent.handle.prewalk_target().is_none());
            assert!(Arc::ptr_eq(&provider, &agent.provider()));
            assert_eq!(app.model, "dummy/dummy-model");
            assert_eq!(app.status_message.as_deref(), Some("Thinking level: high"));
        }
    }

    #[test]
    fn classic_thinking_save_failure_preserves_state_and_reports_the_real_error() {
        use crate::model::ThinkingLevel;

        for seed_thinking in [false, true] {
            let (directory, mut app, mut events, target) = manual_selection_fixture();
            if !seed_thinking {
                app.session.try_lock().unwrap().header.thinking_level = None;
            }
            runtime().block_on(async {
                let mut agent = app.agent.try_lock().unwrap();
                agent.stream_options_mut().thinking_level =
                    seed_thinking.then_some(ThinkingLevel::Off);
                agent.handle.session_mut().persist_session().await.unwrap();
                agent
                    .handle
                    .arm_prewalk(crate::prewalk::PrewalkTarget {
                        provider: target.model.provider.clone(),
                        model: target.model.id.clone(),
                        thinking: Some(ThinkingLevel::High),
                    })
                    .await
                    .unwrap();
            });
            let (provider, before_thinking, before_prewalk) = {
                let agent = app.agent.try_lock().unwrap();
                (
                    agent.provider(),
                    agent.handle.thinking_level(),
                    agent.handle.prewalk_target().cloned(),
                )
            };
            assert!(before_prewalk.is_some());
            let before = {
                let session = app.session.try_lock().unwrap();
                (
                    session.path.clone().unwrap(),
                    serde_json::to_value(&session.header).unwrap(),
                    serde_json::to_value(&session.entries).unwrap(),
                )
            };
            let original_bytes = std::fs::read(&before.0).unwrap();
            let blocked = directory.path().join("blocked-thinking-selection.jsonl");
            std::fs::create_dir(&blocked).unwrap();
            app.session.try_lock().unwrap().path = Some(blocked);
            app.input.set_value("retained draft");
            app.pending_inputs
                .push_back(PendingInput::Text("queued work".to_string()));
            assert!(
                app.handle_slash_command(SlashCommand::Thinking, "high")
                    .is_none()
            );
            let event = manual_selection_completion(&mut events);
            let failure = match &event {
                PiMsg::ModelSelectionFinished {
                    error: Some(error), ..
                } => error.clone(),
                other => panic!("expected a failed thinking save: {other:?}"),
            };
            assert!(app.handle_pi_message(event).is_none());
            let status = app.status_message.as_deref().unwrap();
            assert!(status.starts_with("Thinking change failed:"), "{status}");
            assert!(status.contains(&failure), "{status}");
            assert!(!status.contains("superseded"), "{status}");
            assert!(app.model_selection.is_none());
            assert_eq!(app.agent_state, AgentState::Idle);
            assert!(app.pending_inputs_paused_by_model_selection);
            assert!(app.handle_pi_message(PiMsg::RunPending).is_none());
            assert_eq!(app.pending_inputs.len(), 1);
            assert_eq!(app.input.value(), "retained draft");
            let agent = app.agent.try_lock().unwrap();
            assert_eq!(agent.handle.thinking_level(), before_thinking);
            assert_eq!(agent.handle.prewalk_target(), before_prewalk.as_ref());
            assert!(Arc::ptr_eq(&provider, &agent.provider()));
            assert!(
                agent
                    .handle
                    .session()
                    .ensure_provider_reentry_allowed()
                    .as_ref()
                    .is_err_and(crate::error::Error::is_session_persistence)
            );
            let session = app.session.try_lock().unwrap();
            assert_eq!(serde_json::to_value(&session.header).unwrap(), before.1);
            assert_eq!(serde_json::to_value(&session.entries).unwrap(), before.2);
            assert_eq!(std::fs::read(&before.0).unwrap(), original_bytes);
        }
    }

    #[test]
    fn classic_thinking_save_owns_the_draft_and_queue_until_commit() {
        for keep_time_cap_pause in [false, true] {
            let (_directory, mut app, mut events, _target) = manual_selection_fixture();
            let native = vec![
                crate::model::ContentBlock::Text(crate::model::TextContent::new("native input")),
                crate::model::ContentBlock::Image(crate::model::ImageContent {
                    data: "aGVsbG8=".to_string(),
                    mime_type: "image/png".to_string(),
                }),
            ];
            app.pending_inputs.extend([
                PendingInput::Text("typed input".to_string()),
                PendingInput::GeneratedText("generated input".to_string()),
                PendingInput::Content(native.clone()),
                PendingInput::Continue,
            ]);
            let path = app.session.try_lock().unwrap().path.clone().unwrap();
            let original_bytes = std::fs::read(&path).unwrap();
            let gate = app.session_action_admission.clone();
            let held = runtime()
                .block_on(gate.acquire(&Cx::for_testing()))
                .unwrap();
            assert!(
                app.handle_slash_command(SlashCommand::Thinking, "high")
                    .is_none()
            );
            assert!(app.model_selection.is_some());
            let queued = format!("{:?}", app.pending_inputs);
            assert!(app.handle_pi_message(PiMsg::RunPending).is_none());
            assert_eq!(format!("{:?}", app.pending_inputs), queued);
            assert_eq!(
                app.session
                    .try_lock()
                    .unwrap()
                    .effective_thinking_level_for_current_path()
                    .as_deref(),
                Some("off")
            );
            assert_eq!(std::fs::read(&path).unwrap(), original_bytes);
            app.input.set_value("draft retained");
            assert!(app.submit_message("draft retained").is_none());
            app.queue_input(crate::interactive::QueuedMessageKind::FollowUp);
            assert_eq!(app.input.value(), "draft retained");
            assert_eq!(format!("{:?}", app.pending_inputs), queued);
            assert!(
                app.submit_content_with_display_and_keyword_source(
                    native.clone(),
                    "native input",
                    Some("captured source".to_string()),
                )
                .is_none()
            );
            assert!(matches!(
                app.pending_inputs.back(),
                Some(PendingInput::ContentWithKeywordSource {
                    content,
                    keyword_scan_source,
                }) if serde_json::to_value(content).unwrap()
                    == serde_json::to_value(&native).unwrap()
                    && keyword_scan_source == "captured source"
            ));
            let queued = format!("{:?}", app.pending_inputs);
            app.pending_inputs_paused_by_time_cap = keep_time_cap_pause;
            drop(held);
            let event = manual_selection_completion(&mut events);
            assert!(matches!(
                &event,
                PiMsg::ModelSelectionFinished { error: None, .. }
            ));
            let next = app.handle_pi_message(event);
            assert_eq!(next.is_some(), !keep_time_cap_pause);
            assert!(!app.pending_inputs_paused_by_model_selection);
            assert_eq!(app.pending_inputs_paused_by_time_cap, keep_time_cap_pause);
            assert_eq!(format!("{:?}", app.pending_inputs), queued);
            assert_eq!(app.input.value(), "draft retained");
            assert_eq!(app.agent_state, AgentState::Idle);
            assert_eq!(app.model, "dummy/dummy-model");
            assert_eq!(app.status_message.as_deref(), Some("Thinking level: high"));
            let reopened = runtime()
                .block_on(Session::open(&path.display().to_string()))
                .unwrap();
            assert_eq!(
                reopened
                    .effective_thinking_level_for_current_path()
                    .as_deref(),
                Some("high")
            );
        }
    }

    #[test]
    fn classic_thinking_refuses_cancelled_and_quarantined_admission_without_mutation() {
        use crate::model::ThinkingLevel;

        for quarantine in [false, true] {
            let (_directory, mut app, mut events, target) = manual_selection_fixture();
            runtime().block_on(async {
                app.agent
                    .try_lock()
                    .unwrap()
                    .handle
                    .arm_prewalk(crate::prewalk::PrewalkTarget {
                        provider: target.model.provider.clone(),
                        model: target.model.id.clone(),
                        thinking: Some(ThinkingLevel::High),
                    })
                    .await
                    .unwrap();
            });
            let (before_thinking, before_prewalk) = {
                let agent = app.agent.try_lock().unwrap();
                (
                    agent.handle.thinking_level(),
                    agent.handle.prewalk_target().cloned(),
                )
            };
            let before = {
                let session = app.session.try_lock().unwrap();
                (
                    session.path.clone().unwrap(),
                    serde_json::to_value(&session.header).unwrap(),
                    serde_json::to_value(&session.entries).unwrap(),
                )
            };
            let original_bytes = std::fs::read(&before.0).unwrap();
            app.input.set_value("unsubmitted draft");
            app.pending_inputs
                .push_back(PendingInput::Text("retained input".to_string()));
            {
                let _ambient = if quarantine {
                    app.agent
                        .try_lock()
                        .unwrap()
                        .handle
                        .session()
                        .provider_admission_gate()
                        .block("prior persistence remains uncertain".to_string());
                    None
                } else {
                    let cancelled = Cx::for_testing();
                    cancelled.set_cancel_requested(true);
                    Some(Cx::set_current(Some(cancelled)))
                };
                assert!(
                    app.handle_slash_command(SlashCommand::Thinking, "high")
                        .is_none()
                );
            }
            assert!(app.model_selection.is_none());
            assert!(events.try_recv().is_err());
            assert!(
                app.status_message
                    .as_deref()
                    .unwrap()
                    .contains(if quarantine {
                        "quarantined"
                    } else {
                        "Cancelled"
                    })
            );
            assert_eq!(app.pending_inputs.len(), 1);
            assert_eq!(app.input.value(), "unsubmitted draft");
            assert_eq!(app.agent_state, AgentState::Idle);
            let agent = app.agent.try_lock().unwrap();
            assert_eq!(agent.handle.thinking_level(), before_thinking);
            assert_eq!(agent.handle.prewalk_target(), before_prewalk.as_ref());
            let session = app.session.try_lock().unwrap();
            assert_eq!(serde_json::to_value(&session.header).unwrap(), before.1);
            assert_eq!(serde_json::to_value(&session.entries).unwrap(), before.2);
            assert_eq!(std::fs::read(&before.0).unwrap(), original_bytes);
        }
    }

    #[test]
    fn classic_thinking_origin_rejection_cannot_overwrite_a_newer_foreground_owner() {
        let (_directory, mut app, mut events, _target) = manual_selection_fixture();
        let before_thinking = app.agent.try_lock().unwrap().handle.thinking_level();
        let gate = app.session_action_admission.clone();
        let held = runtime()
            .block_on(gate.acquire(&Cx::for_testing()))
            .unwrap();
        let before = {
            let session = app.session.try_lock().unwrap();
            (
                session.path.clone().unwrap(),
                serde_json::to_value(&session.header).unwrap(),
                serde_json::to_value(&session.entries).unwrap(),
            )
        };
        let original_bytes = std::fs::read(&before.0).unwrap();
        assert!(
            app.handle_slash_command(SlashCommand::Thinking, "high")
                .is_none()
        );
        assert!(app.model_selection.is_some());
        gate.advance_generation();
        app.model = "replacement/retained".to_string();
        app.status_message = Some("new session owns the display".to_string());
        app.input.set_value("new owner's draft");
        app.pending_inputs
            .push_back(PendingInput::Text("new owner's input".to_string()));
        app.pending_inputs_paused_by_model_selection = true;
        let (abort, signal) = crate::agent::AbortHandle::new();
        app.abort_handle = Some(abort);
        app.agent_state = AgentState::Processing;
        app.extension_streaming
            .store(true, std::sync::atomic::Ordering::SeqCst);
        drop(held);
        let event = manual_selection_completion(&mut events);
        assert!(matches!(
            &event,
            PiMsg::ModelSelectionFinished { error: Some(_), .. }
        ));
        let agent_owner = Arc::clone(&app.agent);
        let newer_owner = agent_owner.try_lock().unwrap();
        assert!(app.handle_pi_message(event).is_none());
        drop(newer_owner);
        assert!(app.model_selection.is_none());
        assert_eq!(app.model, "replacement/retained");
        assert_eq!(
            app.status_message.as_deref(),
            Some("new session owns the display")
        );
        assert_eq!(app.input.value(), "new owner's draft");
        assert_eq!(app.pending_inputs.len(), 1);
        assert!(app.pending_inputs_paused_by_model_selection);
        assert_eq!(app.agent_state, AgentState::Processing);
        assert!(app.abort_handle.is_some());
        assert!(!signal.is_aborted());
        assert!(
            app.extension_streaming
                .load(std::sync::atomic::Ordering::SeqCst)
        );
        assert_eq!(
            app.agent.try_lock().unwrap().handle.thinking_level(),
            before_thinking
        );
        let session = app.session.try_lock().unwrap();
        assert_eq!(serde_json::to_value(&session.header).unwrap(), before.1);
        assert_eq!(serde_json::to_value(&session.entries).unwrap(), before.2);
        assert_eq!(std::fs::read(&before.0).unwrap(), original_bytes);
    }

    #[test]
    fn classic_thinking_completion_cannot_override_newer_extension_effort() {
        use crate::model::ThinkingLevel;

        let (_directory, mut app, mut events, _target) = manual_selection_fixture();
        assert!(
            app.handle_slash_command(SlashCommand::Thinking, "high")
                .is_none()
        );
        let event = manual_selection_completion(&mut events);
        assert!(matches!(
            &event,
            PiMsg::ModelSelectionFinished { error: None, .. }
        ));
        let (model_catalog, provider_admission) = {
            let agent = app.agent.try_lock().unwrap();
            (
                agent.handle.session().extension_model_catalog(),
                agent.handle.session().provider_admission_gate(),
            )
        };
        let extension = crate::interactive::ext_session::InteractiveExtensionSession {
            session: Arc::clone(&app.session),
            model_entry: Arc::clone(&app.model_entry_shared),
            model_catalog,
            is_streaming: Arc::clone(&app.extension_streaming),
            is_compacting: Arc::clone(&app.extension_compacting),
            config: app.config.clone(),
            save_enabled: true,
            provider_admission,
            session_action_admission: app.session_action_admission.clone(),
        };
        runtime()
            .block_on(crate::extensions::ExtensionSession::set_thinking_level(
                &extension,
                "low".to_string(),
                Some(app.session_action_admission.capture_origin()),
            ))
            .unwrap();
        assert_eq!(
            app.agent.try_lock().unwrap().handle.thinking_level(),
            Some(ThinkingLevel::High),
            "the extension commits intent before the native runtime refreshes"
        );
        let path = app.session.try_lock().unwrap().path.clone().unwrap();
        let reopened = runtime()
            .block_on(Session::open(&path.display().to_string()))
            .unwrap();
        assert_eq!(
            reopened
                .effective_thinking_level_for_current_path()
                .as_deref(),
            Some("low")
        );
        app.pending_inputs
            .push_back(PendingInput::Text("queued input".to_string()));
        app.input.set_value("new foreground draft");
        let displayed = app.model.clone();
        let messages = app.messages.len();
        let (abort, signal) = crate::agent::AbortHandle::new();
        app.abort_handle = Some(abort);
        app.agent_state = AgentState::Processing;
        app.extension_streaming
            .store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(app.handle_pi_message(event).is_none());
        assert!(app.model_selection.is_none());
        assert_eq!(app.model, displayed);
        assert_eq!(app.messages.len(), messages);
        assert_eq!(app.pending_inputs.len(), 1);
        assert_eq!(app.input.value(), "new foreground draft");
        assert!(app.pending_inputs_paused_by_model_selection);
        assert!(
            app.status_message
                .as_deref()
                .unwrap()
                .contains("superseded")
        );
        assert_eq!(app.agent_state, AgentState::Processing);
        assert!(app.abort_handle.is_some());
        assert!(!signal.is_aborted());
        assert!(
            app.extension_streaming
                .load(std::sync::atomic::Ordering::SeqCst)
        );
    }

    #[test]
    fn classic_manual_selection_failure_preserves_live_and_durable_state() {
        let (directory, mut app, mut events, target) = manual_selection_fixture();
        let provider = app.agent.try_lock().unwrap().provider();
        let before = {
            let session = app.session.try_lock().unwrap();
            (
                session.path.clone().unwrap(),
                serde_json::to_value(&session.header).unwrap(),
                serde_json::to_value(&session.entries).unwrap(),
            )
        };
        let original_bytes = std::fs::read(&before.0).unwrap();
        let blocked = directory.path().join("blocked-model-selection.jsonl");
        std::fs::create_dir(&blocked).unwrap();
        app.session.try_lock().unwrap().path = Some(blocked);
        app.pending_inputs
            .push_back(PendingInput::Text("queued work".to_string()));
        app.request_manual_model_selection(&target, "command")
            .unwrap();
        let event = manual_selection_completion(&mut events);
        assert!(matches!(
            &event,
            PiMsg::ModelSelectionFinished { error: Some(_), .. }
        ));
        assert!(app.handle_pi_message(event).is_none());
        assert!(app.model_selection.is_none());
        assert_eq!(app.model, "dummy/dummy-model");
        assert_eq!(app.agent_state, AgentState::Idle);
        assert!(app.pending_inputs_paused_by_model_selection);
        assert!(!app.pending_inputs_paused_by_time_cap);
        assert!(app.handle_pi_message(PiMsg::RunPending).is_none());
        assert_eq!(app.pending_inputs.len(), 1);
        let agent = app.agent.try_lock().unwrap();
        assert!(Arc::ptr_eq(&provider, &agent.provider()));
        assert!(
            agent
                .handle
                .session()
                .ensure_provider_reentry_allowed()
                .as_ref()
                .is_err_and(crate::error::Error::is_session_persistence)
        );
        let session = app.session.try_lock().unwrap();
        assert_eq!(serde_json::to_value(&session.header).unwrap(), before.1);
        assert_eq!(serde_json::to_value(&session.entries).unwrap(), before.2);
        assert_eq!(std::fs::read(&before.0).unwrap(), original_bytes);
    }

    #[test]
    fn classic_same_model_command_retires_fallback_provenance_durably() {
        let (_directory, mut app, mut events, _target) = manual_selection_fixture();
        {
            let mut session = app.session.try_lock().unwrap();
            session.append_model_change_with_role_and_failover(
                "dummy".to_string(),
                "dummy-model".to_string(),
                Some("failover".to_string()),
                Some(crate::session::ModelChangeFailover {
                    primary_provider: "openai".to_string(),
                    primary_model_id: "manual-selection-target".to_string(),
                    primary_thinking_level: Some("off".to_string()),
                    fallback_provider: "dummy".to_string(),
                    fallback_model_id: "dummy-model".to_string(),
                    chain_position: Some(1),
                    cooldown_deadline: Some(chrono::Utc::now().to_rfc3339()),
                    cooldown_secs: Some(0),
                    lifecycle_id: Some("classic-manual-choice".to_string()),
                }),
            );
        }
        runtime().block_on(async {
            app.agent
                .try_lock()
                .unwrap()
                .handle
                .session_mut()
                .persist_session()
                .await
                .unwrap();
        });
        let provider = app.agent.try_lock().unwrap().provider();
        let path = app.session.try_lock().unwrap().path.clone().unwrap();
        for _ in 0..2 {
            let _ = app.handle_slash_model("dummy/dummy-model");
            assert!(
                app.model_selection.is_some(),
                "same-model choices must reach durable admission"
            );
            assert!(
                runtime()
                    .block_on(app.settle_model_selection_for_test(&mut events))
                    .is_none()
            );
            let reopened = runtime()
                .block_on(Session::open(&path.display().to_string()))
                .unwrap();
            assert!(
                reopened
                    .active_failover_provenance_for_current_path()
                    .is_none()
            );
            assert_eq!(
                reopened
                    .entries_for_current_path()
                    .into_iter()
                    .filter(|entry| matches!(entry, SessionEntry::ModelChange(_)))
                    .count(),
                2
            );
            assert!(Arc::ptr_eq(
                &provider,
                &app.agent.try_lock().unwrap().provider()
            ));
        }
    }

    #[test]
    fn classic_model_selection_retains_every_pending_input_until_save_finishes() {
        for keep_time_cap_pause in [false, true] {
            let (_directory, mut app, mut events, target) = manual_selection_fixture();
            let native = vec![
                crate::model::ContentBlock::Text(crate::model::TextContent::new("native input")),
                crate::model::ContentBlock::Image(crate::model::ImageContent {
                    data: "aGVsbG8=".to_string(),
                    mime_type: "image/png".to_string(),
                }),
            ];
            app.pending_inputs.extend([
                PendingInput::Text("typed input".to_string()),
                PendingInput::GeneratedText("generated input".to_string()),
                PendingInput::Content(native.clone()),
                PendingInput::Continue,
            ]);
            let gate = app.session_action_admission.clone();
            let cx = Cx::for_testing();
            let held = runtime().block_on(gate.acquire(&cx)).unwrap();
            app.request_manual_model_selection(&target, "command")
                .unwrap();
            let queued = format!("{:?}", app.pending_inputs);
            assert!(app.handle_pi_message(PiMsg::RunPending).is_none());
            assert_eq!(format!("{:?}", app.pending_inputs), queued);
            assert_eq!(app.model, "dummy/dummy-model");
            app.input.set_value("draft retained");
            assert!(app.submit_message("draft retained").is_none());
            app.queue_input(crate::interactive::QueuedMessageKind::FollowUp);
            assert_eq!(app.input.value(), "draft retained");
            assert_eq!(format!("{:?}", app.pending_inputs), queued);
            assert!(
                app.submit_content_with_display_and_keyword_source(
                    native.clone(),
                    "native input",
                    Some("captured source".to_string()),
                )
                .is_none()
            );
            assert!(matches!(
                app.pending_inputs.back(),
                Some(PendingInput::ContentWithKeywordSource {
                    content,
                    keyword_scan_source,
                }) if serde_json::to_value(content).unwrap()
                    == serde_json::to_value(&native).unwrap()
                    && keyword_scan_source == "captured source"
            ));
            assert_eq!(app.pending_inputs.len(), 5);
            assert!(app.handle_pi_message(PiMsg::RunPending).is_none());
            assert_eq!(app.pending_inputs.len(), 5);
            assert_eq!(app.agent_state, AgentState::Idle);
            app.pending_inputs_paused_by_time_cap = keep_time_cap_pause;
            app.pending_inputs_paused_by_model_selection = true;
            drop(held);
            let event = manual_selection_completion(&mut events);
            assert!(matches!(
                &event,
                PiMsg::ModelSelectionFinished { error: None, .. }
            ));
            let next = app.handle_pi_message(event);
            assert_eq!(next.is_some(), !keep_time_cap_pause);
            assert!(!app.pending_inputs_paused_by_model_selection);
            assert_eq!(app.pending_inputs_paused_by_time_cap, keep_time_cap_pause);
            assert_eq!(app.pending_inputs.len(), 5);
            assert_eq!(app.model, "openai/manual-selection-target");
        }
    }

    #[test]
    fn classic_model_selection_completion_preserves_a_newer_foreground_owner() {
        let (_directory, mut app, mut events, target) = manual_selection_fixture();
        app.request_manual_model_selection(&target, "selector")
            .unwrap();
        let request_id = app.model_selection.as_ref().unwrap().id.clone();
        assert!(
            app.handle_pi_message(PiMsg::ModelSelectionFinished {
                request_id: "another-request".to_string(),
                error: Some("stale failure".to_string()),
            })
            .is_none()
        );
        assert_eq!(app.model_selection.as_ref().unwrap().id, request_id);
        let event = manual_selection_completion(&mut events);
        runtime().block_on(async {
            app.agent
                .try_lock()
                .unwrap()
                .handle
                .set_model("dummy", "dummy-model")
                .await
                .unwrap();
        });
        let (abort, signal) = crate::agent::AbortHandle::new();
        app.abort_handle = Some(abort);
        app.agent_state = AgentState::Processing;
        app.extension_streaming
            .store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(app.handle_pi_message(event).is_none());
        assert_eq!(app.model, "dummy/dummy-model");
        assert_eq!(app.model_entry.model.id, "dummy-model");
        assert_eq!(app.agent_state, AgentState::Processing);
        assert!(app.abort_handle.is_some());
        assert!(!signal.is_aborted());
        assert!(
            app.extension_streaming
                .load(std::sync::atomic::Ordering::SeqCst)
        );
    }

    #[test]
    fn classic_model_selection_completion_cannot_override_newer_extension_intent() {
        let (_directory, mut app, mut events, target) = manual_selection_fixture();
        app.request_manual_model_selection(&target, "selector")
            .unwrap();
        let event = manual_selection_completion(&mut events);
        let (model_catalog, provider_admission) = {
            let agent = app.agent.try_lock().unwrap();
            (
                agent.handle.session().extension_model_catalog(),
                agent.handle.session().provider_admission_gate(),
            )
        };
        let extension = crate::interactive::ext_session::InteractiveExtensionSession {
            session: Arc::clone(&app.session),
            model_entry: Arc::clone(&app.model_entry_shared),
            model_catalog,
            is_streaming: Arc::clone(&app.extension_streaming),
            is_compacting: Arc::clone(&app.extension_compacting),
            config: app.config.clone(),
            save_enabled: true,
            provider_admission,
            session_action_admission: app.session_action_admission.clone(),
        };
        runtime()
            .block_on(crate::extensions::ExtensionSession::set_model(
                &extension,
                "dummy".to_string(),
                "dummy-model".to_string(),
                Some(app.session_action_admission.capture_origin()),
            ))
            .unwrap();
        // The real extension adapter commits intent without replacing the
        // native provider; that refresh belongs to the next foreground run.
        assert_eq!(
            app.agent.try_lock().unwrap().handle.model(),
            (target.model.provider.clone(), target.model.id.clone())
        );
        let path = app.session.try_lock().unwrap().path.clone().unwrap();
        let reopened = runtime()
            .block_on(Session::open(&path.display().to_string()))
            .unwrap();
        assert_eq!(
            reopened.effective_model_for_current_path(),
            Some(("dummy".to_string(), "dummy-model".to_string()))
        );
        app.pending_inputs
            .push_back(PendingInput::Text("queued input".to_string()));
        let displayed = app.model.clone();
        let messages = app.messages.len();
        let (abort, signal) = crate::agent::AbortHandle::new();
        app.abort_handle = Some(abort);
        app.agent_state = AgentState::Processing;
        app.extension_streaming
            .store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(app.handle_pi_message(event).is_none());
        assert!(app.model_selection.is_none());
        assert_eq!(app.model, displayed);
        assert_eq!(app.messages.len(), messages);
        assert_eq!(app.pending_inputs.len(), 1);
        assert!(app.pending_inputs_paused_by_model_selection);
        assert!(
            app.status_message
                .as_deref()
                .unwrap()
                .contains("superseded")
        );
        assert_eq!(app.agent_state, AgentState::Processing);
        assert!(app.abort_handle.is_some());
        assert!(!signal.is_aborted());
        assert!(
            app.extension_streaming
                .load(std::sync::atomic::Ordering::SeqCst)
        );
    }

    #[test]
    fn classic_model_selection_waiting_across_session_generation_cannot_commit() {
        let (_directory, mut app, mut events, target) = manual_selection_fixture();
        let gate = app.session_action_admission.clone();
        let cx = Cx::for_testing();
        let held = runtime().block_on(gate.acquire(&cx)).unwrap();
        let path = app.session.try_lock().unwrap().path.clone().unwrap();
        let original_bytes = std::fs::read(&path).unwrap();
        app.request_manual_model_selection(&target, "cycle")
            .unwrap();
        gate.advance_generation();
        app.model = "replacement/retained".to_string();
        app.status_message = Some("new session owns the display".to_string());
        app.pending_inputs_paused_by_model_selection = true;
        drop(held);
        let event = manual_selection_completion(&mut events);
        assert!(matches!(
            &event,
            PiMsg::ModelSelectionFinished { error: Some(_), .. }
        ));
        // A newer owner may hold the agent when this obsolete event arrives.
        // Origin rejection must happen before the handler retries those locks.
        let agent_owner = Arc::clone(&app.agent);
        let newer_owner = agent_owner.try_lock().unwrap();
        assert!(app.handle_pi_message(event).is_none());
        drop(newer_owner);
        assert!(app.model_selection.is_none());
        assert_eq!(app.model, "replacement/retained");
        assert_eq!(
            app.status_message.as_deref(),
            Some("new session owns the display")
        );
        assert!(app.pending_inputs_paused_by_model_selection);
        assert_eq!(
            app.agent.try_lock().unwrap().handle.model(),
            ("dummy".to_string(), "dummy-model".to_string())
        );
        assert_eq!(std::fs::read(&path).unwrap(), original_bytes);
    }

    #[test]
    fn classic_fast_uses_current_catalog_and_preserves_selection_across_models() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, _events) = build_bash_test_app(session, temp.path());
        app.save_enabled = false;
        let mut supported = test_model_entry("tier-relay", "supported");
        supported.compat = Some(crate::models::CompatConfig {
            service_tiers: Some(vec![crate::provider::ServiceTier::Ultrafast]),
            ..crate::models::CompatConfig::default()
        });
        let plain = test_model_entry("tier-relay", "plain");
        app.agent
            .try_lock()
            .expect("agent")
            .handle
            .session_mut()
            .set_model_registry(crate::models::ModelRegistry::from_entries_for_tests(vec![
                supported.clone(),
                plain.clone(),
            ]));

        for (entry, command, status) in [
            (&supported, "ultrafast", "service_tier=ultrafast"),
            (&supported, "on", "service_tier=ultrafast"),
            (&plain, "status", "omitted"),
            (&plain, "ultrafast", "unavailable"),
            (&supported, "status", "service_tier=ultrafast"),
        ] {
            let provider = crate::providers::create_provider(entry, None).expect("provider");
            app.switch_active_model(entry, provider, entry.api_key.as_deref(), "command")
                .expect("switch model");
            let (parsed, args) = SlashCommand::parse(&format!("/fast {command}"))
                .map(|(parsed, args)| (parsed, args.to_string()))
                .expect("registered command");
            assert_eq!(parsed, SlashCommand::Fast);
            assert!(app.handle_slash_command(parsed, &args).is_none());
            assert!(
                app.status_message
                    .as_deref()
                    .is_some_and(|text| text.contains(status))
            );
            assert_eq!(
                app.agent
                    .try_lock()
                    .expect("agent")
                    .stream_options()
                    .service_tier
                    .as_deref(),
                Some("ultrafast")
            );
        }
        assert!(
            app.handle_slash_command(SlashCommand::Fast, "off")
                .is_none()
        );
        assert_eq!(
            app.agent
                .try_lock()
                .expect("agent")
                .stream_options()
                .service_tier,
            None
        );
    }

    #[test]
    fn classic_model_switch_restores_catalog_image_capability_and_original_images() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, _events) = build_bash_test_app(session, temp.path());
        app.save_enabled = false;
        let image_message = ModelMessage::User(UserMessage {
            content: UserContent::Blocks(vec![crate::model::ContentBlock::Image(
                crate::model::ImageContent {
                    data: "aW1hZ2U=".to_string(),
                    mime_type: "image/png".to_string(),
                },
            )]),
            timestamp: 17,
        });
        let original = serde_json::to_value(&image_message).expect("native image message");
        app.agent
            .try_lock()
            .expect("agent")
            .add_message(image_message);
        let mut vision = test_model_entry("dummy", "vision-model");
        vision.model.input.push(InputType::Image);
        let text = test_model_entry("dummy", "text-model");

        for entry in [&vision, &text, &vision] {
            let provider = crate::providers::create_provider(entry, None).expect("provider");
            app.switch_active_model(entry, provider, entry.api_key.as_deref(), "command")
                .expect("switch model");
            let mut agent = app.agent.try_lock().expect("agent after switch");
            let accepts_images = entry.model.input.contains(&InputType::Image);
            assert_eq!(agent.model_accepts_images(), accepts_images);
            let request = agent.request_context_json();
            assert_eq!(
                request["messages"][0]["content"][0]["type"],
                if accepts_images { "image" } else { "text" },
            );
            assert_eq!(
                serde_json::to_value(&agent.messages()[0]).unwrap(),
                original,
                "model switching must preserve the native image for later vision turns",
            );
        }
    }

    #[test]
    fn classic_session_selection_restores_images_even_when_provider_already_matches() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, _events) = build_bash_test_app(Arc::clone(&session), temp.path());
        app.save_enabled = false;
        let mut vision = test_model_entry("dummy", "vision-model");
        vision.model.input.push(InputType::Image);
        let text = test_model_entry("dummy", "text-model");
        app.available_models = vec![vision.clone(), text.clone()];
        // Session restores resolve against the session registry that PiApp
        // seeds at construction, not the later-replaced picker list.
        app.agent
            .try_lock()
            .expect("agent")
            .handle
            .session_mut()
            .set_model_registry(crate::models::ModelRegistry::from_entries_for_tests(
                app.available_models.clone(),
            ));

        for entry in [&vision, &text, &vision] {
            {
                let mut stored = session.try_lock().expect("session");
                stored.header.provider = Some(entry.model.provider.clone());
                stored.header.model_id = Some(entry.model.id.clone());
            }
            app.sync_runtime_selection_from_session_header()
                .expect("restore session selection");
            let accepts_images = entry.model.input.contains(&InputType::Image);
            let provider = {
                let mut agent = app.agent.try_lock().expect("restored agent");
                assert_eq!(agent.provider().model_id(), entry.model.id);
                assert_eq!(agent.model_accepts_images(), accepts_images);
                agent.set_model_accepts_images(!accepts_images);
                agent.provider()
            };

            app.sync_runtime_selection_from_session_header()
                .expect("repair capability without replacing the provider");
            let agent = app.agent.try_lock().expect("reconciled agent");
            assert!(Arc::ptr_eq(&provider, &agent.provider()));
            assert_eq!(agent.model_accepts_images(), accepts_images);
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn classic_session_sync_refreshes_live_metadata_and_refuses_retired_current_models() {
        let directory = TempDir::new().unwrap();
        let extension = directory.path().join("live-model.mjs");
        std::fs::write(
            &extension,
            r"
            export default function(pi) {
                pi.registerCommand('publish-model', { handler: raw => {
                    pi.registerProvider('live-classic', JSON.parse(raw));
                }});
            }
            ",
        )
        .unwrap();
        let session = Arc::new(Mutex::new(Session::in_memory()));
        session.try_lock().unwrap().session_dir = Some(directory.path().join("sessions"));
        let (mut app, _events) = build_bash_test_app(Arc::clone(&session), directory.path());
        app.save_enabled = false;
        runtime().block_on(async {
            let manager = {
                let mut agent = app.agent.try_lock().unwrap();
                agent
                    .handle
                    .session_mut()
                    .enable_extensions(&[], directory.path(), None, &[extension])
                    .await
                    .unwrap();
                agent.handle.extension_manager().unwrap().clone()
            };
            app.extensions = Some(manager.clone());
            let mut original_provider = None;
            for revision in [1, 2] {
                let spec = serde_json::json!({
                    "api": "openai-completions",
                    "baseUrl": format!("https://revision-{revision}.example.test/v1"),
                    "apiKey": "classic-metadata-fixture-key",
                    "headers": { "x-revision": revision.to_string() },
                    "models": [{
                        "id": "chat", "name": format!("Revision {revision}"),
                        "contextWindow": if revision == 1 { 8_192 } else { 2_048 },
                        "maxTokens": if revision == 1 { 1_024 } else { 128 },
                        "reasoning": revision == 1,
                        "input": if revision == 1 { vec!["text", "image"] } else { vec!["text"] },
                    }],
                });
                {
                    let mut agent = app.agent.try_lock().unwrap();
                    agent
                        .handle
                        .session_mut()
                        .execute_extension_command(
                            "publish-model",
                            &spec.to_string(),
                            5_000,
                            |_| {},
                        )
                        .await
                        .unwrap();
                    if revision == 1 {
                        agent
                            .handle
                            .set_model("live-classic", "chat")
                            .await
                            .unwrap();
                        agent
                            .handle
                            .set_thinking_level(crate::model::ThinkingLevel::High)
                            .await
                            .unwrap();
                        original_provider = Some(agent.provider());
                    }
                }
                app.sync_runtime_selection_from_session_header().unwrap();
                let name = format!("Revision {revision}");
                assert_eq!(app.model_entry.model.name, name);
                assert_eq!(app.model_entry_shared.lock().unwrap().model.name, name);
                assert_eq!(
                    app.model_entry.model.base_url,
                    spec["baseUrl"].as_str().unwrap()
                );
                let agent = app.agent.try_lock().unwrap();
                assert_eq!(agent.model_accepts_images(), revision == 1);
                assert_eq!(
                    agent.handle.compaction_settings().context_window_tokens,
                    if revision == 1 { 8_192 } else { 2_048 }
                );
                assert_eq!(
                    agent.stream_options().max_tokens,
                    Some(if revision == 1 { 1_024 } else { 128 })
                );
                assert_eq!(
                    agent.stream_options().headers.get("x-revision"),
                    Some(&revision.to_string())
                );
                assert_eq!(
                    agent.stream_options().thinking_level,
                    Some(if revision == 1 {
                        crate::model::ThinkingLevel::High
                    } else {
                        crate::model::ThinkingLevel::Off
                    })
                );
                assert!(
                    Arc::ptr_eq(original_provider.as_ref().unwrap(), &agent.provider()),
                    "the synchronous UI does not take ownership of transport rebinding"
                );
            }
            let rebound = {
                let mut agent = app.agent.try_lock().unwrap();
                agent
                    .handle
                    .session_mut()
                    .sync_runtime_selection_from_session_header()
                    .await
                    .unwrap();
                assert!(
                    !Arc::ptr_eq(original_provider.as_ref().unwrap(), &agent.provider()),
                    "native admission must rebind the changed provider generation"
                );
                agent.provider()
            };
            let entries = session.try_lock().unwrap().entries.len();
            manager.load_js_extensions(Vec::new()).await.unwrap();
            let error = app
                .sync_runtime_selection_from_session_header()
                .unwrap_err();
            assert!(error.contains("unknown provider/model live-classic/chat"));
            assert_eq!(session.try_lock().unwrap().entries.len(), entries);
            assert_eq!(app.model_entry.model.name, "Revision 2");
            assert!(Arc::ptr_eq(
                &rebound,
                &app.agent.try_lock().unwrap().provider()
            ));
            let agent = Arc::try_unwrap(app.agent)
                .ok()
                .expect("sole InteractiveAgent owner")
                .into_inner()
                .expect("unpoisoned mutex");
            assert!(
                agent
                    .handle
                    .shutdown_owned_resources()
                    .await
                    .completed_cleanly()
            );
        });
    }

    #[test]
    fn classic_session_sync_preserves_an_unregistered_native_current_model() {
        let directory = TempDir::new().unwrap();
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, _events) = build_bash_test_app(Arc::clone(&session), directory.path());
        app.save_enabled = false;
        let provider = {
            let mut agent = app.agent.try_lock().unwrap();
            agent.handle.session_mut().set_model_registry(
                crate::models::ModelRegistry::from_entries_for_tests(Vec::new()),
            );
            agent.provider()
        };
        {
            let mut session = session.try_lock().unwrap();
            session.header.provider = Some("dummy".to_string());
            session.header.model_id = Some("dummy-model".to_string());
        }
        app.sync_runtime_selection_from_session_header().unwrap();
        assert_eq!(app.model, "dummy/dummy-model");
        assert!(Arc::ptr_eq(
            &provider,
            &app.agent.try_lock().unwrap().provider()
        ));
    }

    #[test]
    fn classic_model_commands_switch_declared_aliases_without_losing_the_route() {
        for reverse in [false, true] {
            let temp = TempDir::new().expect("tempdir");
            let session = Arc::new(Mutex::new(Session::create_with_dir(Some(
                temp.path().to_path_buf(),
            ))));
            let (mut app, mut events) = build_bash_test_app(Arc::clone(&session), temp.path());
            app.save_enabled = false;
            let mut native = test_model_entry("openrouter", "vendor/shared");
            native.model.api = "openai-completions".to_string();
            native
                .headers
                .insert("x-route".to_string(), "native".to_string());
            let mut custom = native.clone();
            custom.model.provider = "open-router".to_string();
            custom.model.base_url = "https://declared.example.test/v1".to_string();
            custom
                .headers
                .insert("x-route".to_string(), "declared".to_string());
            let mut catalog = vec![native.clone(), custom.clone()];
            if reverse {
                catalog.reverse();
            }
            app.available_models = catalog.clone();
            app.agent
                .try_lock()
                .expect("agent")
                .handle
                .session_mut()
                .set_model_registry(crate::models::ModelRegistry::from_entries_for_tests(
                    catalog,
                ));
            for target in [&native, &custom, &native] {
                let spec = format!("{}/{}", target.model.provider, target.model.id);
                let _ = app.handle_slash_model(&spec);
                assert!(
                    runtime()
                        .block_on(app.settle_model_selection_for_test(&mut events))
                        .is_none()
                );
                assert_eq!(app.model_entry.model.provider, target.model.provider);
                assert_eq!(app.model_entry.model.base_url, target.model.base_url);
                assert_eq!(app.model_entry.headers, target.headers);
                let running = {
                    let agent = app.agent.try_lock().expect("running agent");
                    assert_eq!(agent.provider().name(), target.model.provider);
                    assert_eq!(agent.provider().model_id(), target.model.id);
                    assert_eq!(agent.stream_options().headers, target.headers);
                    agent.provider()
                };
                let before = session.try_lock().expect("session").entries.len();
                let _ = app.handle_slash_model(&spec);
                assert!(
                    runtime()
                        .block_on(app.settle_model_selection_for_test(&mut events))
                        .is_none()
                );
                assert_eq!(session.try_lock().expect("session").entries.len(), before);
                assert!(Arc::ptr_eq(
                    &running,
                    &app.agent.try_lock().expect("agent").provider()
                ));
                assert_eq!(
                    session
                        .try_lock()
                        .expect("session")
                        .effective_model_for_current_path(),
                    Some((target.model.provider.clone(), target.model.id.clone())),
                );
            }
            let _ = app.handle_slash_model("plan open-router/vendor/shared");
            assert_eq!(
                app.role_model_overrides.get(&ModelRole::Plan),
                Some(&("open-router".to_string(), "vendor/shared".to_string())),
            );
            app.switch_to_role_spec("open-router/vendor/shared", "plan-role")
                .expect("switch to the declared plan model");
            assert_eq!(app.model_entry.model.provider, "open-router");
            assert_eq!(app.model_entry.headers, custom.headers);

            // A branch/extension selection must reach the same runtime route.
            session
                .try_lock()
                .expect("session")
                .append_model_change(native.model.provider.clone(), native.model.id.clone());
            app.sync_runtime_selection_from_session_header()
                .expect("restore exact provider");
            assert_eq!(app.model_entry.model.provider, "openrouter");
            assert_eq!(
                app.agent
                    .try_lock()
                    .expect("agent")
                    .stream_options()
                    .headers,
                native.headers
            );
        }
    }

    #[test]
    fn classic_explicit_resolution_keeps_providers_hidden_from_the_ready_picker() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, _events) = build_bash_test_app(Arc::clone(&session), temp.path());
        app.save_enabled = false;
        let native = test_model_entry("openrouter", "vendor/shared");
        let mut custom = test_model_entry("open-router", "vendor/shared");
        custom.api_key = None;
        custom.model.base_url = "https://unready-declared.example.test/v1".to_string();
        let mut native_only = native.clone();
        native_only.model.id = "vendor/unlisted".to_string();
        app.available_models = vec![native.clone(), native_only.clone()];
        app.agent
            .try_lock()
            .expect("agent")
            .handle
            .session_mut()
            .set_model_registry(crate::models::ModelRegistry::from_entries_for_tests(vec![
                native,
                native_only,
                custom,
            ]));
        let resolved = app
            .requested_model_entry("open-router", "vendor/shared", true)
            .expect("catalog lookup")
            .expect("unready declared entry");
        assert_eq!(resolved.model.provider, "open-router");
        assert_eq!(
            resolved.model.base_url,
            "https://unready-declared.example.test/v1"
        );
        assert!(resolved.api_key.is_none());
        let before = session.try_lock().expect("session").entries.len();
        let _ = app.handle_slash_model("open-router/vendor/unlisted");
        assert!(
            app.status_message
                .as_deref()
                .expect("diagnostic")
                .contains("Model not found")
        );
        assert_eq!(app.model_entry.model.provider, "dummy");
        assert_eq!(session.try_lock().expect("session").entries.len(), before);
        let error = app
            .switch_to_role_spec("open-router/vendor/unlisted", "plan-role")
            .expect_err("a missing role model must return an actionable failure");
        assert!(error.contains("open-router/vendor/unlisted"));
        assert!(error.contains("/model"));
        assert_eq!(app.model_entry.model.provider, "dummy");
        assert_eq!(session.try_lock().expect("session").entries.len(), before);
    }

    #[test]
    fn classic_undeclared_native_alias_is_an_idempotent_command() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::create_with_dir(Some(
            temp.path().to_path_buf(),
        ))));
        let (mut app, mut events) = build_bash_test_app(Arc::clone(&session), temp.path());
        app.save_enabled = false;
        let mut native = test_model_entry("openrouter", "vendor/shared");
        native.model.api = "openai-completions".to_string();
        app.available_models = vec![native.clone()];
        // Explicit commands resolve against the session registry that PiApp
        // seeds at construction, not the later-replaced picker list.
        app.agent
            .try_lock()
            .expect("agent")
            .handle
            .session_mut()
            .set_model_registry(crate::models::ModelRegistry::from_entries_for_tests(vec![
                native,
            ]));
        let _ = app.handle_slash_model("openrouter/vendor/shared");
        assert!(
            runtime()
                .block_on(app.settle_model_selection_for_test(&mut events))
                .is_none()
        );
        let before = session.try_lock().expect("session").entries.len();
        let running = app.agent.try_lock().expect("agent").provider();
        let _ = app.handle_slash_model("open-router/vendor/shared");
        assert!(
            runtime()
                .block_on(app.settle_model_selection_for_test(&mut events))
                .is_none()
        );
        assert_eq!(app.model_entry.model.provider, "openrouter");
        assert_eq!(session.try_lock().expect("session").entries.len(), before);
        assert!(Arc::ptr_eq(
            &running,
            &app.agent.try_lock().expect("agent").provider()
        ));
    }

    #[test]
    fn plan_session_thinking_sync_repairs_missing_header_when_model_clamps_runtime_level() {
        let mut target = test_model_entry("acme", "plain-model");
        target.model.reasoning = false;

        let plan =
            super::plan_session_thinking_sync(None, crate::model::ThinkingLevel::High, &target);

        assert_eq!(plan.effective, crate::model::ThinkingLevel::Off);
        assert!(plan.thinking_changed);
        assert!(plan.persist_needed);
    }

    #[test]
    fn plan_session_thinking_sync_repairs_invalid_header_without_fake_runtime_change() {
        let mut target = test_model_entry("acme", "plain-model");
        target.model.reasoning = false;

        let plan = super::plan_session_thinking_sync(
            Some("definitely-invalid"),
            crate::model::ThinkingLevel::Off,
            &target,
        );

        assert_eq!(plan.effective, crate::model::ThinkingLevel::Off);
        assert!(!plan.thinking_changed);
        assert!(plan.persist_needed);
    }

    #[test]
    fn classic_goal_is_discoverable_without_claiming_extension_prefixes() {
        assert_eq!(
            SlashCommand::parse("/GoAl status"),
            Some((SlashCommand::Goal, "status"))
        );
        let help_line = SlashCommand::help_text()
            .lines()
            .find(|line| line.trim_start().starts_with("/goal"))
            .expect("/goal is discoverable in classic help");
        assert!(help_line.contains("bounded goal work"));
        assert_eq!(
            parse_extension_command("/goalkeeper status"),
            Some(("goalkeeper".to_string(), "status")),
            "the goal command must not claim extension prefixes"
        );
    }

    #[test]
    fn every_listed_command_parses_back_to_itself() {
        // Catches a wrong entry in ALL or a canonical spelling the parser does
        // not actually accept. It cannot catch a variant missing from ALL —
        // see the note there.
        for command in SlashCommand::ALL {
            let spelling = command.canonical();
            let parsed = SlashCommand::parse(spelling)
                .unwrap_or_else(|| panic!("{spelling} is listed but the parser rejects it"));
            assert_eq!(
                parsed.0, *command,
                "{spelling} parses as a different command than the one that claims it"
            );
        }
    }

    #[test]
    fn no_two_commands_claim_the_same_spelling() {
        let mut spellings: Vec<&str> = SlashCommand::ALL
            .iter()
            .map(|command| command.canonical())
            .collect();
        let before = spellings.len();
        spellings.sort_unstable();
        spellings.dedup();
        assert_eq!(before, spellings.len(), "duplicate canonical spelling");
    }

    #[test]
    fn every_command_the_parser_knows_is_in_the_help_text() {
        // `/checkpoint`, `/rewind`, `/fresh` and `/retry` shipped as working
        // commands that `/help` never mentioned. The help text is the only
        // place a user who does not know a command's name can find it.
        let help = SlashCommand::help_text();
        let missing: Vec<&str> = SlashCommand::ALL
            .iter()
            .map(|command| command.canonical())
            .filter(|spelling| !help.contains(*spelling))
            .collect();
        assert!(
            missing.is_empty(),
            "the parser accepts these and /help never names them: {missing:?}"
        );
    }

    #[test]
    fn parse_ext_cmd_basic() {
        let result = parse_extension_command("/deploy");
        assert_eq!(result, Some(("deploy".to_string(), "")));
    }

    #[test]
    fn parse_ext_cmd_with_args() {
        let result = parse_extension_command("/deploy staging fast");
        assert_eq!(result, Some(("deploy".to_string(), "staging fast")));
    }

    #[test]
    fn extension_command_tokens_can_overlap_native_commands() {
        assert_eq!(
            parse_extension_command("/compact my notes"),
            Some(("compact".to_string(), "my notes"))
        );
        assert!(matches!(
            super::SlashCommand::parse("/undo 3 force"),
            Some((super::SlashCommand::Undo, "3 force"))
        ));
        assert!(matches!(
            super::SlashCommand::parse("/redo"),
            Some((super::SlashCommand::Redo, ""))
        ));
        assert!(matches!(
            super::SlashCommand::parse("/tan update the changelog"),
            Some((super::SlashCommand::Tan, "update the changelog"))
        ));
    }

    #[test]
    fn parse_ext_cmd_no_slash() {
        assert!(parse_extension_command("deploy").is_none());
        assert!(parse_extension_command("hello world").is_none());
    }

    #[test]
    fn parse_ext_cmd_empty_slash() {
        assert!(parse_extension_command("/").is_none());
        assert!(parse_extension_command("/  ").is_none());
    }

    #[test]
    fn parse_ext_cmd_whitespace_trimming() {
        let result = parse_extension_command("  /deploy  arg1  arg2  ");
        assert_eq!(result, Some(("deploy".to_string(), "arg1  arg2")));
    }

    #[test]
    fn parse_ext_cmd_single_arg() {
        let result = parse_extension_command("/greet world");
        assert_eq!(result, Some(("greet".to_string(), "world")));
    }

    #[test]
    fn parse_ext_cmd_preserves_raw_argument_spacing_and_quotes() {
        let result = parse_extension_command(r#"/deploy   --message "hello world"   --force"#);
        assert_eq!(
            result,
            Some(("deploy".to_string(), r#"--message "hello world"   --force"#))
        );
    }

    #[test]
    fn parse_bash_command_distinguishes_exclusion() {
        let (command, exclude) = parse_bash_command("! ls -la").expect("bang command");
        assert_eq!(command, "ls -la");
        assert!(!exclude);

        let (command, exclude) = parse_bash_command("!! ls -la").expect("double bang command");
        assert_eq!(command, "ls -la");
        assert!(exclude);
    }

    #[test]
    fn parse_bash_command_empty_bang() {
        assert!(parse_bash_command("!").is_none());
        assert!(parse_bash_command("!!").is_none());
        assert!(parse_bash_command("!  ").is_none());
    }

    #[test]
    fn parse_bash_command_no_bang() {
        assert!(parse_bash_command("ls -la").is_none());
        assert!(parse_bash_command("").is_none());
    }

    #[test]
    fn parse_bash_command_leading_whitespace() {
        let (cmd, exclude) = parse_bash_command("  ! echo hi").expect("should parse");
        assert_eq!(cmd, "echo hi");
        assert!(!exclude);
    }

    #[test]
    fn startup_hint_is_hidden_when_priority_provider_is_available() {
        let mut auth = empty_auth_storage();
        auth.set(
            "anthropic",
            AuthCredential::ApiKey {
                key: "test-key".to_string(),
            },
        );
        assert!(!should_show_startup_oauth_hint(&auth));
    }

    #[test]
    fn startup_hint_is_hidden_when_non_oauth_provider_is_available() {
        let mut auth = empty_auth_storage();
        auth.set(
            "openai",
            AuthCredential::ApiKey {
                key: "test-openai-key".to_string(),
            },
        );
        assert!(!should_show_startup_oauth_hint(&auth));
    }

    #[test]
    fn startup_hint_copy_no_longer_uses_front_and_center_phrase() {
        let auth = empty_auth_storage();
        let hint = super::format_startup_oauth_hint(&auth);
        assert!(hint.contains("No provider credentials were detected."));
        assert!(!hint.contains("front and center"));
    }

    #[test]
    fn builtin_login_providers_cover_legacy_oauth_registry() {
        let login_oauth: HashSet<&str> = super::BUILTIN_LOGIN_PROVIDERS
            .iter()
            .filter_map(|(provider, mode)| (*mode == "OAuth").then_some(*provider))
            .collect();

        // Legacy pi-mono OAuth provider registry (packages/ai/src/utils/oauth/index.ts)
        // includes exactly these built-ins.
        let legacy_oauth = [
            "anthropic",
            "openai-codex",
            "google-gemini-cli",
            "google-antigravity",
            "github-copilot",
        ];

        let missing: Vec<&str> = legacy_oauth
            .iter()
            .copied()
            .filter(|provider| !login_oauth.contains(provider))
            .collect();

        assert!(
            missing.is_empty(),
            "missing legacy OAuth providers in /login table: {}",
            missing.join(", ")
        );

        assert!(
            login_oauth.contains("kimi-for-coding"),
            "kimi-for-coding should remain available in /login OAuth providers"
        );
    }

    #[test]
    fn metadata_backed_api_key_prompt_supports_openai_compatible_presets() {
        let prompt = super::api_key_login_prompt("openrouter").expect("openrouter prompt");
        assert!(prompt.contains("API key login: openrouter"));
        assert!(prompt.contains("OpenRouter"));
        assert!(prompt.contains("https://openrouter.ai/api/v1"));
        assert!(prompt.contains("OPENROUTER_API_KEY"));
    }

    #[test]
    fn dedicated_login_flows_still_take_priority_over_generic_api_key_prompts() {
        assert!(super::api_key_login_prompt("anthropic").is_none());
        assert!(super::api_key_login_prompt("kimi-for-coding").is_none());
    }

    #[test]
    fn login_provider_listing_includes_metadata_backed_api_key_providers() {
        let auth = empty_auth_storage();
        let listing = super::format_login_provider_listing(&auth, &[], &[]);
        assert!(listing.contains("openrouter"));
        assert!(listing.contains("cohere"));
        assert!(listing.contains("API key"));
    }

    #[test]
    fn resolved_model_entries_keep_declared_aliases_distinct() {
        let left = test_model_entry("openrouter", "openai/gpt-4o-mini");
        let right = test_model_entry("open-router", "openai/gpt-4o-mini");
        assert!(!super::model_entry_matches(&left, &right));
        let same = test_model_entry(" OpenRouter ", "OPENAI/GPT-4O-MINI");
        assert!(super::model_entry_matches(&left, &same));
    }

    #[test]
    fn provider_ids_match_normalizes_aliases() {
        assert!(super::provider_ids_match("openrouter", "open-router"));
        assert!(super::provider_ids_match("google-gemini-cli", "gemini-cli"));
        assert!(super::provider_ids_match("kimi-for-coding", "kimi-code"));
        assert!(!super::provider_ids_match("openai", "anthropic"));
    }

    #[test]
    fn normalize_auth_provider_input_maps_kimi_code_alias() {
        assert_eq!(
            super::normalize_auth_provider_input("kimi-code"),
            "kimi-for-coding"
        );
    }

    #[test]
    fn resolve_scoped_model_entries_preserves_separately_declared_aliases() {
        let available = vec![
            test_model_entry("openrouter", "openai/gpt-4o-mini"),
            test_model_entry("open-router", "openai/gpt-4o-mini"),
        ];
        let patterns = vec!["openrouter/openai/gpt-4o-mini".to_string()];
        let resolved = super::resolve_scoped_model_entries(&patterns, &available)
            .expect("resolve scoped models");
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].model.provider, "openrouter");
        assert_eq!(resolved[0].model.id, "openai/gpt-4o-mini");
        let resolved = super::resolve_scoped_model_entries(&["*".to_string()], &available)
            .expect("both declared providers remain in the scope");
        assert_eq!(resolved.len(), 2);
    }

    #[test]
    fn save_provider_credential_canonicalizes_alias_input() {
        let mut auth = empty_auth_storage();
        super::save_provider_credential(
            &mut auth,
            "gemini",
            AuthCredential::ApiKey {
                key: "new-google-token".to_string(),
            },
        );

        assert!(auth.get("gemini").is_none());
        assert!(matches!(
            auth.get("google"),
            Some(AuthCredential::ApiKey { key }) if key == "new-google-token"
        ));
    }

    #[test]
    fn resolve_model_key_with_auth_prefers_stored_key_over_inline_key() {
        let mut auth = empty_auth_storage();
        auth.set(
            "openai",
            AuthCredential::ApiKey {
                key: "stored-auth-sample".to_string(),
            },
        );

        let mut entry = test_model_entry("openai", "gpt-4o-mini");
        entry.api_key = Some("inline-model-sample".to_string());

        assert_eq!(
            super::resolve_model_key_with_auth(&auth, &entry).as_deref(),
            Some("stored-auth-sample")
        );
    }

    #[test]
    fn resolve_model_key_with_auth_falls_back_to_inline_key() {
        let auth = empty_auth_storage();
        let mut entry = test_model_entry("openai", "gpt-4o-mini");
        entry.api_key = Some("inline-model-sample".to_string());

        assert_eq!(
            super::resolve_model_key_with_auth(&auth, &entry).as_deref(),
            Some("inline-model-sample")
        );
    }

    #[test]
    fn remove_provider_credentials_removes_alias_entries() {
        let mut auth = empty_auth_storage();
        auth.set(
            "google",
            AuthCredential::ApiKey {
                key: "google-key".to_string(),
            },
        );
        auth.set(
            "gemini",
            AuthCredential::ApiKey {
                key: "gemini-key".to_string(),
            },
        );

        assert!(super::remove_provider_credentials(&mut auth, "gemini"));
        assert!(auth.get("google").is_none());
        assert!(auth.get("gemini").is_none());
    }

    #[test]
    fn extension_oauth_config_selection_skips_non_oauth_entries() {
        let mut no_oauth = test_model_entry("ext-provider", "model-a");
        no_oauth.oauth_config = None;
        let mut with_oauth = test_model_entry("ext-provider", "model-b");
        with_oauth.oauth_config = Some(crate::models::OAuthConfig {
            auth_url: "https://example.test/oauth/authorize".to_string(),
            token_url: "https://example.test/oauth/token".to_string(),
            scopes: vec!["scope:a".to_string()],
            client_id: "client-id".to_string(),
            redirect_uri: Some("http://localhost/callback".to_string()),
        });

        let registered_extension_bindings = [ExtensionProviderBinding {
            provider: with_oauth.model.provider.clone(),
            oauth_config: with_oauth.oauth_config,
        }];
        let selected = super::extension_oauth_config_for_provider(
            &[no_oauth],
            &registered_extension_bindings,
            "ext-provider",
        );
        let selected = selected.expect("expected oauth config");
        assert_eq!(selected.auth_url, "https://example.test/oauth/authorize");
        assert_eq!(selected.token_url, "https://example.test/oauth/token");
        assert_eq!(selected.client_id, "client-id");
        assert_eq!(selected.scopes, vec!["scope:a".to_string()]);
        assert_eq!(
            selected.redirect_uri.as_deref(),
            Some("http://localhost/callback")
        );

        let auth = empty_auth_storage();
        let listing =
            super::format_login_provider_listing(&auth, &[], &registered_extension_bindings);
        assert!(listing.contains("Extension providers"));
        assert!(listing.contains("ext-provider"));
        assert!(listing.contains("OAuth"));
    }

    fn install_callback_login(
        app: &mut PiApp,
        auth_path: &Path,
    ) -> (String, u16, crate::agent::AbortSignal) {
        static NEXT_CALLBACK_TEST_PORT: std::sync::atomic::AtomicU16 =
            std::sync::atomic::AtomicU16::new(21000);
        let attempt_id = app.begin_login_attempt(auth_path).expect("login attempt");
        // Bind outside Linux's ephemeral outbound port range (32768..60999) so
        // concurrent test clients cannot steal the released port before the
        // immediate re-bind assertion in `login_cancel_command_quit_and_drop...`.
        let (server, redirect_uri) = (0..2048u16)
            .find_map(|_| {
                let raw =
                    NEXT_CALLBACK_TEST_PORT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let candidate = 20000 + (raw % 10000);
                let uri = format!("http://localhost:{candidate}/callback");
                crate::auth::start_oauth_callback_server(&uri)
                    .ok()
                    .map(|srv| (srv, uri))
            })
            .or_else(|| crate::auth::start_oauth_callback_server_random_port().ok())
            .expect("callback listener");
        let port = server.port;
        let attempt = app.login_attempt.as_mut().expect("login owner");
        let signal = attempt.control.signal();
        attempt.callback = Some(server);
        app.pending_oauth = Some(PendingOAuth {
            provider: "fixture-oauth".to_string(),
            kind: PendingLoginKind::OAuth,
            verifier: "fixture-verifier".to_string(),
            oauth_config: None,
            device_code: None,
            redirect_uri: Some(redirect_uri),
        });
        (attempt_id, port, signal)
    }

    #[test]
    fn retired_browser_callback_cannot_supply_a_new_api_key_or_oauth_attempt() {
        use std::io::{Read as _, Write as _};

        for provider in ["openai", "anthropic"] {
            let temp = TempDir::new().expect("tempdir");
            let auth_path = temp.path().join("auth.json");
            let session = Arc::new(Mutex::new(Session::in_memory()));
            let (mut app, _events) = build_bash_test_app(session, temp.path());
            let (old_id, port, old_signal) = install_callback_login(&mut app, &auth_path);
            let mut browser = std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port))
                .expect("browser connection");
            browser
                .set_read_timeout(Some(std::time::Duration::from_secs(2)))
                .expect("browser timeout");
            browser
                .write_all(b"GET /oauth/callback?code=old-code&state=old-state HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                .expect("browser redirect");
            let mut response = String::new();
            browser
                .read_to_string(&mut response)
                .expect("callback acknowledgement");
            assert!(response.starts_with("HTTP/1.1 200"));

            let _ = app.handle_slash_login_with_auth_path(provider, &auth_path);
            let new_id = app
                .login_attempt
                .as_ref()
                .expect("replacement login")
                .id
                .clone();
            assert_ne!(old_id, new_id);
            assert!(old_signal.is_aborted());
            let pending = app.pending_oauth.clone().expect("replacement prompt");
            let messages_before = app.messages.len();
            for stale_event in [
                PiMsg::OAuthCallbackPoll {
                    attempt_id: old_id.clone(),
                },
                PiMsg::OAuthCallbackReceived {
                    attempt_id: old_id.clone(),
                    callback_url: format!(
                        "http://localhost:{port}/oauth/callback?code=old-code&state=old-state"
                    ),
                },
                PiMsg::OAuthDeviceFlowStarted {
                    attempt_id: old_id.clone(),
                    provider: "stale-device".to_string(),
                    device_code: "stale-device-code".to_string(),
                    user_code: "stale-user-code".to_string(),
                    verification_uri: "https://example.test/device".to_string(),
                    expires_in: 300,
                },
                PiMsg::LoginFinished {
                    attempt_id: old_id,
                    error: Some("stale exchange failure".to_string()),
                    retry: false,
                },
            ] {
                assert!(app.handle_pi_message(stale_event).is_none());
            }
            let retained = app.pending_oauth.as_ref().expect("new prompt retained");
            assert_eq!(retained.provider, pending.provider);
            assert_eq!(retained.kind, pending.kind);
            assert_eq!(retained.verifier, pending.verifier);
            assert_eq!(app.login_attempt.as_ref().expect("new owner").id, new_id);
            assert_eq!(app.agent_state, AgentState::Idle);
            assert_eq!(app.messages.len(), messages_before);
            assert!(
                !auth_path.exists(),
                "an old callback must never be stored as an API key"
            );
        }
    }

    #[test]
    fn login_cancel_command_quit_and_drop_release_the_callback_owner() {
        for action in ["escape", "ctrl-c", "command", "new", "busy", "quit", "drop"] {
            for attempt in 0..4 {
                let temp = TempDir::new().expect("tempdir");
                let session = Arc::new(Mutex::new(Session::in_memory()));
                let (mut app, _events) = build_bash_test_app(session, temp.path());
                let (attempt_id, port, signal) =
                    install_callback_login(&mut app, &temp.path().join("auth.json"));
                app.input.set_value("private credential draft");
                match action {
                    "escape" => {
                        let _ = app
                            .handle_action(AppAction::Interrupt, &KeyMsg::from_type(KeyType::Esc));
                    }
                    "ctrl-c" => {
                        let _ =
                            app.handle_action(AppAction::Clear, &KeyMsg::from_type(KeyType::CtrlC));
                    }
                    "command" => {
                        let _ = app.submit_message("/help");
                    }
                    "new" => {
                        let _ = app.submit_message("/new");
                    }
                    "busy" => {
                        let session = Arc::clone(&app.session);
                        let _guard = session.try_lock().expect("hold source session");
                        let _ = app.handle_pi_message(PiMsg::SessionEventRetry {
                            event: Box::new(PiMsg::OAuthCallbackPoll { attempt_id }),
                            attempts_remaining: 0,
                        });
                        assert_eq!(
                            app.status_message.as_deref(),
                            Some(
                                "Login cancelled because the session remained busy; run /login again"
                            )
                        );
                    }
                    "quit" => {
                        let _ = app.quit_cmd();
                    }
                    "drop" => {}
                    _ => unreachable!(),
                }
                if action != "drop" {
                    assert!(app.pending_oauth.is_none());
                    assert!(app.login_attempt.is_none());
                    assert!(app.input.value().is_empty());
                }
                drop(app);
                assert!(signal.is_aborted(), "{action} cancels its network exchange");
                match std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port)) {
                    Ok(_rebound) => break,
                    Err(err) if err.kind() == std::io::ErrorKind::AddrInUse && attempt < 3 => {}
                    Err(err) => {
                        panic!(
                            "retiring login immediately releases callback port ({action}): {err}"
                        )
                    }
                }
            }
        }
    }

    #[test]
    fn device_login_accepts_empty_enter_and_preserves_retryable_authorization() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, mut events) = build_bash_test_app(session, temp.path());
        let id = app
            .begin_login_attempt(&temp.path().join("auth.json"))
            .expect("login owner");
        let _ = app.handle_pi_message(PiMsg::OAuthDeviceFlowStarted {
            attempt_id: id.clone(),
            provider: "fixture-device".to_string(),
            device_code: "private-device-code".to_string(),
            user_code: "public-user-code".to_string(),
            verification_uri: "https://example.test/device".to_string(),
            expires_in: 300,
        });
        assert!(app.input.value().is_empty());
        let _ = app.handle_action(AppAction::Submit, &KeyMsg::from_type(KeyType::Enter));
        assert!(app.login_attempt.as_ref().expect("login owner").submitting);
        assert_eq!(app.agent_state, AgentState::Processing);
        assert!(
            app.pending_inputs.is_empty(),
            "Enter must not queue an agent prompt"
        );
        // The fixture provider fails locally, making the exchange deterministic
        // without contacting a real OAuth service. Exercise retry delivery with
        // the same request id while retaining the original device code.
        let event = runtime().block_on(async {
            let cx = Cx::for_testing();
            asupersync::time::timeout(
                asupersync::time::wall_now(),
                std::time::Duration::from_secs(2),
                events.recv(&cx),
            )
            .await
            .expect("exchange event before timeout")
            .expect("exchange event")
        });
        assert!(matches!(event, PiMsg::LoginFinished { attempt_id, .. } if attempt_id == id));
        app.input.set_value("private retry draft");
        let _ = app.handle_pi_message(PiMsg::LoginFinished {
            attempt_id: id.clone(),
            error: Some("Authorization is still pending".to_string()),
            retry: true,
        });
        assert_eq!(app.agent_state, AgentState::Idle);
        assert!(
            !app.login_attempt
                .as_ref()
                .expect("retained owner")
                .submitting
        );
        assert_eq!(app.input.value(), "private retry draft");
        assert_eq!(
            app.pending_oauth
                .as_ref()
                .expect("retained device prompt")
                .device_code
                .as_deref(),
            Some("private-device-code")
        );
        let _ = app.handle_action(AppAction::Interrupt, &KeyMsg::from_type(KeyType::Esc));
        let _ = app.handle_pi_message(PiMsg::LoginFinished {
            attempt_id: id,
            error: None,
            retry: false,
        });
        assert!(app.pending_oauth.is_none());
        assert!(app.input.value().is_empty());
        assert_eq!(app.status_message.as_deref(), Some("Login cancelled"));
    }

    #[test]
    fn cancelled_or_replaced_login_cannot_persist_a_delayed_credential() {
        let temp = TempDir::new().expect("tempdir");
        let auth_path = temp.path().join("auth.json");
        let mut existing = AuthStorage::empty_at(auth_path.clone());
        existing.set(
            "other-provider",
            AuthCredential::ApiKey {
                key: "keep-me".to_string(),
            },
        );
        existing.save().expect("existing credential");
        let session = Arc::new(Mutex::new(Session::in_memory()));
        runtime().block_on(async {
            let cx = Cx::for_testing();
            let guard = OwnedMutexGuard::lock(Arc::clone(&session), &cx)
                .await
                .expect("hold session");
            let session_id = guard.header.id.clone();
            let attempt = LoginAttempt::new(session_id.clone(), auth_path.clone());
            let mut save = Box::pin(super::persist_login_credential(
                Arc::clone(&session),
                session_id.clone(),
                auth_path.clone(),
                "openai".to_string(),
                AuthCredential::ApiKey {
                    key: "cancelled-key".to_string(),
                },
                attempt.control.clone(),
                &cx,
            ));
            assert!(futures::poll!(save.as_mut()).is_pending());
            drop(attempt);
            assert!(!save.await.expect("cancelled save"));
            drop(guard);

            let stale = LoginAttempt::new("retired-session".to_string(), auth_path.clone());
            assert!(
                !super::persist_login_credential(
                    Arc::clone(&session),
                    stale.session_id.clone(),
                    auth_path.clone(),
                    "openai".to_string(),
                    AuthCredential::ApiKey {
                        key: "stale-session-key".to_string()
                    },
                    stale.control.clone(),
                    &cx,
                )
                .await
                .expect("stale save")
            );
            let current = LoginAttempt::new(session_id.clone(), auth_path.clone());
            assert!(
                super::persist_login_credential(
                    Arc::clone(&session),
                    session_id,
                    auth_path.clone(),
                    "openai".to_string(),
                    AuthCredential::ApiKey {
                        key: "current-key".to_string()
                    },
                    current.control.clone(),
                    &cx,
                )
                .await
                .expect("live save")
            );
        });
        let saved = AuthStorage::load(auth_path).expect("saved credentials");
        assert!(
            matches!(saved.get("openai"), Some(AuthCredential::ApiKey { key }) if key == "current-key")
        );
        assert!(
            matches!(saved.get("other-provider"), Some(AuthCredential::ApiKey { key }) if key == "keep-me")
        );
    }

    #[test]
    fn zero_model_extension_oauth_is_reachable_through_actual_login_command() {
        let temp = TempDir::new().expect("tempdir");
        let session = Arc::new(Mutex::new(Session::in_memory()));
        let (mut app, _event_rx) = build_bash_test_app(session, temp.path());
        let manager = ExtensionManager::new();
        manager.register_provider(serde_json::json!({
            "id": "Acme",
            "models": [],
            "hasStreamSimple": false,
            "oauth": {
                "authUrl": "https://auth.example.test/authorize",
                "tokenUrl": "https://auth.example.test/token",
                "clientId": "zero-model-client",
                "scopes": ["models:use"]
            }
        }));
        app.extensions = Some(manager);
        app.available_models.clear();

        let invalid_auth_path = temp.path().join("auth-as-directory");
        std::fs::create_dir_all(&invalid_auth_path).expect("create invalid auth-path directory");
        let messages_before_invalid_path = app.messages.len();
        assert!(
            app.handle_slash_login_with_auth_path("", &invalid_auth_path)
                .is_none()
        );
        assert_eq!(app.messages.len(), messages_before_invalid_path);
        assert!(
            app.status_message
                .as_deref()
                .is_some_and(|message| message.starts_with("Unable to load auth status:"))
        );

        app.status_message = None;
        let auth_path = temp.path().join("auth.json");
        assert!(
            app.handle_slash_login_with_auth_path("", &auth_path)
                .is_none()
        );
        let listing = &app.messages.last().expect("login listing message").content;
        assert!(listing.contains("Extension providers"));
        assert!(listing.contains("Acme"));
        assert!(listing.contains("OAuth"));

        assert!(
            app.handle_slash_login_with_auth_path("acme", &auth_path)
                .is_none()
        );
        let pending = app
            .pending_oauth
            .as_ref()
            .expect("extension OAuth flow should be pending");
        assert_eq!(pending.provider, "acme");
        assert!(matches!(pending.kind, PendingLoginKind::OAuth));
        let oauth = pending
            .oauth_config
            .as_ref()
            .expect("extension OAuth metadata should reach the command");
        assert_eq!(oauth.client_id, "zero-model-client");
        assert_eq!(oauth.token_url, "https://auth.example.test/token");
    }
}

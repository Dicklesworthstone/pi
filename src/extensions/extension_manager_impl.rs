//! Extension manager registration, runtime, policy, and event orchestration.

// `ExtensionManager` remains defined in the parent façade so its public type
// identity and import path stay stable. This private module owns its inherent
// implementation and therefore needs the manager's complete private state
// graph; narrower leaf modules use explicit imports instead.
use super::*;

/// Values that belong to one provider request, never to the registry cache.
struct ContextRequest {
    usage: Option<ExtensionContextUsage>,
    tools: Vec<Value>,
    system_prompt: String,
}

const EXTENSION_MAX_SAFE_TOKENS: u64 = 9_007_199_254_740_991;

/// Paging calibrates against provider usage plus the persistent tail, not an
/// estimate of the whole outgoing request. Work from the already prepared
/// branch, so restores and compactions cannot revive a cached measurement.
fn context_usage_for_branch(
    payload: &Value,
    request_usage: ExtensionContextUsage,
) -> ExtensionContextUsage {
    let Some(branch) = payload.get("sessionBranch").and_then(Value::as_array) else {
        // Standalone agents have no authoritative session projection.
        return request_usage;
    };
    let model = payload.get("model");
    let provider = model
        .and_then(|model| model.get("provider"))
        .and_then(Value::as_str)
        .filter(|provider| !provider.is_empty());
    let model_id = model
        .and_then(|model| model.get("id"))
        .and_then(Value::as_str)
        .filter(|model_id| !model_id.is_empty());
    let api = model
        .and_then(|model| model.get("api"))
        .and_then(Value::as_str)
        .filter(|api| !api.is_empty());
    let mut trailing_tokens = Some(0_u64);
    for entry in branch.iter().rev() {
        let kind = entry.get("type").and_then(Value::as_str);
        if matches!(kind, Some("compaction" | "context_edit")) {
            return request_usage.with_tokens(None);
        }
        if kind == Some("message")
            && let Some(message) = entry.get("message").filter(|value| value.is_object())
            && message.get("role").and_then(Value::as_str) == Some("assistant")
            && !matches!(
                message.get("stopReason").and_then(Value::as_str),
                Some("aborted" | "error")
            )
        {
            // Never search past a successful response from another reader for
            // an older, superficially matching usage checkpoint. Older session
            // entries may omit api, so compare it only when both sides know it.
            let message_api = message
                .get("api")
                .and_then(Value::as_str)
                .filter(|api| !api.is_empty());
            if provider.is_none()
                || model_id.is_none()
                || message.get("provider").and_then(Value::as_str) != provider
                || message.get("model").and_then(Value::as_str) != model_id
                || matches!((api, message_api), (Some(active), Some(previous)) if active != previous)
            {
                return request_usage.with_tokens(None);
            }
            match extension_reported_tokens(message) {
                Ok(Some(measured)) => {
                    let tokens = trailing_tokens
                        .and_then(|tail| measured.checked_add(tail))
                        .filter(|tokens| *tokens <= EXTENSION_MAX_SAFE_TOKENS);
                    return request_usage.with_tokens(tokens);
                }
                Err(()) => return request_usage.with_tokens(None),
                Ok(None) => {}
            }
        }
        trailing_tokens = trailing_tokens.and_then(|tail| {
            tail.checked_add(extension_entry_tokens(entry)?)
        });
    }
    // Without a successful positive measurement, the extension cannot have a
    // persistent calibration anchor. Retain the native first-request estimate.
    request_usage
}

fn extension_reported_tokens(message: &Value) -> std::result::Result<Option<u64>, ()> {
    let Some(usage) = message.get("usage").and_then(Value::as_object) else {
        return Ok(None);
    };
    let total = usage.get("totalTokens").filter(|value| !value.is_null());
    let total = match total {
        Some(value) => value.as_u64().ok_or(())?,
        None => 0,
    };
    let tokens = if total > 0 {
        total
    } else {
        let mut sum = 0_u64;
        for field in ["input", "output", "cacheRead", "cacheWrite"] {
            let Some(value) = usage.get(field).and_then(Value::as_u64) else {
                return Ok(None);
            };
            sum = sum.checked_add(value).ok_or(())?;
        }
        sum
    };
    if tokens > EXTENSION_MAX_SAFE_TOKENS {
        return Err(());
    }
    Ok((tokens > 0).then_some(tokens))
}

fn extension_utf16_chars(text: &str) -> Option<u64> {
    u64::try_from(text.encode_utf16().count()).ok()
}

fn extension_content_chars(content: Option<&Value>) -> Option<u64> {
    match content {
        None | Some(Value::Null) => Some(0),
        Some(Value::String(text)) => extension_utf16_chars(text),
        Some(Value::Array(blocks)) => blocks.iter().try_fold(0_u64, |chars, block| {
            let count = match block.get("type").and_then(Value::as_str) {
                Some("text") => extension_utf16_chars(block.get("text")?.as_str()?)?,
                Some("image") => 4_800,
                _ => 0,
            };
            chars.checked_add(count)
        }),
        _ => None,
    }
}

/// Integer JSON values have the same serialization length in serde and JS.
/// Decline fractional/oversized numbers rather than pretend a Rust rendering
/// is JSON.stringify's rendering. Depth is bounded independently of input size.
fn extension_json_chars(value: &Value) -> Option<u64> {
    fn exact_numbers(value: &Value, depth: usize) -> bool {
        if depth > 128 {
            return false;
        }
        match value {
            Value::Number(number) => number
                .as_i64()
                .is_some_and(|number| number.unsigned_abs() <= EXTENSION_MAX_SAFE_TOKENS),
            Value::Array(values) => values.iter().all(|value| exact_numbers(value, depth + 1)),
            Value::Object(values) => values.values().all(|value| exact_numbers(value, depth + 1)),
            _ => true,
        }
    }
    if !exact_numbers(value, 0) {
        return None;
    }
    extension_utf16_chars(&serde_json::to_string(value).ok()?)
}

fn extension_message_tokens(message: &Value) -> Option<u64> {
    let chars = match message.get("role").and_then(Value::as_str) {
        Some("system") => {
            let mut chars = extension_content_chars(message.get("content"))?;
            if let Some(sections) = message.get("sections").filter(|value| !value.is_null()) {
                for section in sections.as_object()?.values() {
                    if !section.is_null() {
                        chars = chars.checked_add(extension_utf16_chars(section.as_str()?)?)?;
                    }
                }
            }
            if let Some(tools) = message.get("toolsAdded").filter(|value| !value.is_null()) {
                chars = chars.checked_add(extension_json_chars(tools)?)?;
            }
            chars
        }
        Some("user" | "custom" | "toolResult") => {
            extension_content_chars(message.get("content"))?
        }
        Some("assistant") => {
            let Some(content) = message.get("content").filter(|value| !value.is_null()) else {
                return Some(0);
            };
            content.as_array()?.iter().try_fold(0_u64, |chars, block| {
                let count = match block.get("type").and_then(Value::as_str) {
                    Some("text") => extension_utf16_chars(block.get("text")?.as_str()?)?,
                    Some("thinking") => extension_utf16_chars(block.get("thinking")?.as_str()?)?,
                    Some("toolCall") => extension_utf16_chars(block.get("name")?.as_str()?)?
                        .checked_add(extension_json_chars(block.get("arguments")?)?)?,
                    _ => 0,
                };
                chars.checked_add(count)
            })?
        }
        Some("bashExecution") => extension_utf16_chars(message.get("command")?.as_str()?)?
            .checked_add(extension_utf16_chars(message.get("output")?.as_str()?)?)?,
        Some("branchSummary" | "compactionSummary") => {
            extension_utf16_chars(message.get("summary")?.as_str()?)?
        }
        _ => 0,
    };
    Some(chars.div_ceil(4))
}

fn extension_entry_tokens(entry: &Value) -> Option<u64> {
    match entry.get("type").and_then(Value::as_str) {
        Some("message") => entry
            .get("message")
            .filter(|message| message.is_object())
            .map_or(Some(0), extension_message_tokens),
        Some("custom_message") => {
            extension_content_chars(entry.get("content")).map(|chars| chars.div_ceil(4))
        }
        Some("branch_summary") => match entry.get("summary") {
            None | Some(Value::Null) => Some(0),
            Some(summary) => extension_utf16_chars(summary.as_str()?).map(|chars| chars.div_ceil(4)),
        },
        _ => Some(0),
    }
}

struct PendingExtensionUiLease {
    inner: Arc<Mutex<ExtensionManagerInner>>,
    id: String,
    token: Uuid,
}

impl Drop for PendingExtensionUiLease {
    fn drop(&mut self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let owns_entry = guard
            .pending_ui
            .get(&self.id)
            .is_some_and(|pending| pending.token == self.token);
        if owns_entry {
            guard.pending_ui.remove(&self.id);
        }
    }
}

impl ExtensionManager {
    fn validate_extension_identity_table(
        registrations: &[RegisterPayload],
        extension_ids: &[String],
        source: &str,
    ) -> Result<()> {
        if registrations.len() != extension_ids.len() {
            return Err(Error::extension(format!(
                "{source} identity table mismatch: {} principals for {} registrations",
                extension_ids.len(),
                registrations.len()
            )));
        }
        let mut seen = HashSet::with_capacity(extension_ids.len());
        for extension_id in extension_ids {
            if extension_id.trim().is_empty() {
                return Err(Error::extension(format!(
                    "{source} produced an empty authoritative extension id"
                )));
            }
            if !seen.insert(extension_id) {
                return Err(Error::extension(format!(
                    "{source} produced duplicate authoritative extension id: {extension_id}"
                )));
            }
        }
        Ok(())
    }

    fn record_extension_version(
        extension_versions: &mut HashMap<String, String>,
        extension_id: &str,
        extension_name: &str,
        version: &str,
    ) {
        extension_versions.insert(extension_id.to_string(), version.to_string());
        if extension_name != extension_id {
            extension_versions
                .entry(extension_name.to_string())
                .or_insert_with(|| version.to_string());
        }
    }

    /// Default cleanup budget for extension shutdown.
    pub const DEFAULT_CLEANUP_BUDGET: Duration = Duration::from_secs(5);

    /// Create a new extension manager.
    ///
    /// Loads persisted permission decisions from disk (if any) and seeds the
    /// in-memory policy prompt cache so that "Allow Always" / "Deny Always"
    /// choices survive across sessions.
    pub fn new() -> Self {
        let mut inner = ExtensionManagerInner::default();
        Self::load_persisted_permissions(&mut inner);
        let snapshot = Arc::new(RwLock::new(Arc::new(RegistrySnapshot::default())));
        let snapshot_version = Arc::new(AtomicU64::new(0));
        Self {
            inner: Arc::new(Mutex::new(inner)),
            runtime_owner_lifetime: Some(Arc::new(JsRuntimeOwnerLifetime::default())),
            snapshot,
            snapshot_version,
        }
    }

    /// Create a new extension manager with a specific operation budget.
    pub fn with_budget(budget: Budget) -> Self {
        let mut inner = ExtensionManagerInner {
            extension_budget: budget,
            ..Default::default()
        };
        Self::load_persisted_permissions(&mut inner);
        let snapshot = Arc::new(RwLock::new(Arc::new(RegistrySnapshot::default())));
        let snapshot_version = Arc::new(AtomicU64::new(0));
        Self {
            inner: Arc::new(Mutex::new(inner)),
            runtime_owner_lifetime: Some(Arc::new(JsRuntimeOwnerLifetime::default())),
            snapshot,
            snapshot_version,
        }
    }

    /// Load persisted permission decisions into the inner state.
    fn load_persisted_permissions(inner: &mut ExtensionManagerInner) {
        let path = Config::permissions_path();
        Self::load_persisted_permissions_from(inner, &path);
    }

    pub(super) fn load_persisted_permissions_from(inner: &mut ExtensionManagerInner, path: &Path) {
        match PermissionStore::open(path) {
            Ok(store) => {
                // Seed the in-memory cache from persisted decisions.
                inner.policy_prompt_cache = store.to_decision_cache();
                inner.permission_store = Some(store);
            }
            Err(e) => {
                tracing::warn!("Failed to load extension permissions: {e}");
                inner.permission_store = Some(PermissionStore::empty_at(path));
            }
        }
    }

    /// Clear recorded extension startup warnings before a fresh boot or `/reload`.
    pub fn clear_startup_warnings(&self) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.startup_warnings.clear();
    }

    /// Record a non-fatal startup or `session_start` hook failure so interactive
    /// frontends can surface an actionable warning banner (GH #279).
    pub fn record_startup_warning(&self, warning: impl Into<String>) {
        let warning = warning.into();
        if warning.trim().is_empty() {
            return;
        }
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !inner.startup_warnings.contains(&warning) {
            inner.startup_warnings.push(warning);
        }
    }

    /// Return recorded startup / `session_start` hook warnings.
    #[must_use]
    pub fn startup_warnings(&self) -> Vec<String> {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.startup_warnings.clone()
    }

    // ── RCU snapshot helpers ───────────────────────────────────────────

    /// Build a `RegistrySnapshot` from the current inner state.
    ///
    /// Caller must already hold the mutex on `inner`.
    fn build_snapshot_from_inner(inner: &mut ExtensionManagerInner) -> RegistrySnapshot {
        inner.snapshot_publication_revision = inner.snapshot_publication_revision.wrapping_add(1);
        // Pre-compute derived views so readers never touch the mutex.
        let all_flags = Self::precompute_all_flags(inner);
        let all_commands = Self::precompute_all_commands(inner);
        let (all_shortcuts, shortcut_key_ids) = Self::precompute_all_shortcuts(inner);
        let all_event_hooks = Self::precompute_all_event_hooks(inner);
        let all_tool_defs = Self::precompute_all_tool_defs(inner);
        let command_names = Self::precompute_command_names(inner);

        RegistrySnapshot {
            publication_revision: inner.snapshot_publication_revision,
            extension_count: inner.extensions.len(),
            hook_bitmap: inner.hook_bitmap.clone(),
            has_any_hooks: !inner.hook_bitmap.is_empty(),
            session: inner.session.clone(),
            active_tools: inner.active_tools.clone(),
            providers: inner.providers.clone(),
            provider_revision: inner.provider_revision,
            mcp_servers: inner.mcp_servers.clone(),
            flags: inner.flags.clone(),
            cwd: inner.cwd.clone(),
            project_trusted: inner.project_trusted,
            model_registry_values: inner.model_registry_values.clone(),
            current_provider: inner.current_provider.clone(),
            current_model_id: inner.current_model_id.clone(),
            current_thinking_level: inner.current_thinking_level.clone(),
            extension_models: Arc::clone(&inner.extension_models),
            current_system_prompt: inner.current_system_prompt.clone(),
            hostcall_compat_kill_switch_global: inner.hostcall_compat_kill_switch_global,
            hostcall_compat_kill_switch_extensions: inner
                .hostcall_compat_kill_switch_extensions
                .clone(),
            version: inner.ctx_generation,
            all_flags,
            all_commands,
            all_shortcuts,
            shortcut_key_ids,
            all_event_hooks,
            all_tool_defs,
            command_names,
            has_ui: inner.ui_sender.is_some() || inner.ui_handler.is_some(),
        }
    }

    /// Pre-compute the merged flag list from dynamic flags + extension payloads.
    fn precompute_all_flags(inner: &ExtensionManagerInner) -> Vec<Value> {
        let mut flags = Vec::new();
        let mut seen: HashSet<&str> = HashSet::new();
        // Dynamic flags take priority.
        for flag in &inner.flags {
            let name = flag.get("name").and_then(Value::as_str).unwrap_or_default();
            if !name.is_empty() {
                seen.insert(name);
                let description = flag
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let flag_type = flag.get("type").and_then(Value::as_str).unwrap_or("string");
                let extension_id = flag.get("extension_id").and_then(Value::as_str);
                flags.push(json!({
                    "name": name,
                    "description": description,
                    "type": flag_type,
                    "default": flag.get("default").cloned(),
                    "extension_id": extension_id,
                    "source": "extension",
                }));
            }
        }
        // Extension-payload flags (skip duplicates).
        for ext in &inner.extensions {
            for flag in &ext.flags {
                let name = flag.get("name").and_then(Value::as_str).unwrap_or_default();
                if !name.is_empty() && seen.insert(name) {
                    let description = flag
                        .get("description")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    let flag_type = flag.get("type").and_then(Value::as_str).unwrap_or("string");
                    flags.push(json!({
                        "name": name,
                        "description": description,
                        "type": flag_type,
                        "default": flag.get("default").cloned(),
                        "extension_id": ext.name,
                        "source": "extension",
                    }));
                }
            }
        }
        flags
    }

    /// Pre-compute slash command list from all extensions.
    fn precompute_all_commands(inner: &ExtensionManagerInner) -> Vec<Value> {
        let mut commands = Vec::new();
        for ext in &inner.extensions {
            for cmd in &ext.slash_commands {
                if is_non_callable_compat_inferred(cmd) {
                    continue;
                }
                let Some(name) = extract_slash_command_name(cmd) else {
                    continue;
                };
                let description = cmd.get("description").and_then(Value::as_str);
                commands.push(json!({
                    "name": name,
                    "description": description,
                    "source": "extension",
                }));
            }
        }
        commands
    }

    /// Pre-compute shortcut list and `key_id` set from all extensions.
    fn precompute_all_shortcuts(inner: &ExtensionManagerInner) -> (Vec<Value>, HashSet<String>) {
        let mut shortcuts = Vec::new();
        let mut key_ids = HashSet::new();
        for ext in &inner.extensions {
            for shortcut in &ext.shortcuts {
                let key_id = shortcut
                    .get("key_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let description = shortcut.get("description").and_then(Value::as_str);
                shortcuts.push(json!({
                    "shortcut": key_id,
                    "key_id": key_id,
                    "key": shortcut.get("key"),
                    "description": description,
                    "source": "extension",
                }));
                if !key_id.is_empty() {
                    key_ids.insert(key_id.to_lowercase());
                }
            }
        }
        (shortcuts, key_ids)
    }

    /// Pre-compute deduplicated event hook names from all extensions.
    fn precompute_all_event_hooks(inner: &ExtensionManagerInner) -> Vec<String> {
        let mut hooks = Vec::new();
        let mut seen: HashSet<&str> = HashSet::new();
        for ext in &inner.extensions {
            for hook in &ext.event_hooks {
                if seen.insert(hook.as_str()) {
                    hooks.push(hook.clone());
                }
            }
        }
        hooks
    }

    /// Pre-compute tool definitions from all extensions (flat list).
    fn precompute_all_tool_defs(inner: &ExtensionManagerInner) -> Vec<Value> {
        inner
            .extensions
            .iter()
            .flat_map(|ext| {
                ext.tools
                    .iter()
                    .filter(|tool| !is_non_callable_compat_inferred(tool))
                    .cloned()
            })
            .collect()
    }

    /// Pre-compute normalized command names for O(1) `has_command()` lookup.
    fn precompute_command_names(inner: &ExtensionManagerInner) -> HashSet<String> {
        inner
            .extensions
            .iter()
            .flat_map(|ext| ext.slash_commands.iter())
            .filter(|cmd| !is_non_callable_compat_inferred(cmd))
            .filter_map(extract_slash_command_name)
            .map(|cmd| normalize_command(&cmd))
            .collect()
    }

    /// Atomically publish a new snapshot, replacing the old one.
    ///
    /// Previous readers keep their `Arc` alive until they drop it.
    fn publish_snapshot(&self, snap: RegistrySnapshot) {
        let version = snap.version;
        let mut guard = match self.snapshot.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let advancement = snap
            .publication_revision
            .wrapping_sub(guard.publication_revision);
        if advancement == 0 || advancement > u64::MAX / 2 {
            // Snapshot construction is serialized, publication is not. A
            // paused older writer must never restore removed provider rows
            // or roll the frontend cache version backwards.
            return;
        }
        *guard = Arc::new(snap);
        self.snapshot_version.store(version, StdOrdering::Release);
    }

    /// Grab the current snapshot without touching the mutex.
    ///
    /// Cost: one `RwLock::read()` (uncontended fast-path) + `Arc::clone`.
    pub(super) fn read_snapshot(&self) -> Arc<RegistrySnapshot> {
        let guard = match self.snapshot.read() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        Arc::clone(&guard)
    }

    /// Current snapshot version (seqlock counter).
    ///
    /// Cheap atomic load — useful for staleness checks without cloning.
    pub fn snapshot_version(&self) -> u64 {
        self.snapshot_version.load(StdOrdering::Acquire)
    }

    /// Rebuild and publish the snapshot from current inner state.
    ///
    /// Call this after any mutation to fields captured in `RegistrySnapshot`.
    /// Caller must already hold the mutex.
    #[allow(dead_code)]
    fn refresh_snapshot_locked(&self, inner: &mut ExtensionManagerInner) {
        let snap = Self::build_snapshot_from_inner(inner);
        self.publish_snapshot(snap);
    }

    /// Rebuild and publish the snapshot, releasing the mutex guard before
    /// publishing to avoid prolonging lock hold time.
    fn refresh_snapshot_with_guard_release(
        &self,
        mut guard: std::sync::MutexGuard<'_, ExtensionManagerInner>,
    ) {
        let snap = Self::build_snapshot_from_inner(&mut guard);
        drop(guard);
        self.publish_snapshot(snap);
    }

    /// Set the budget for extension operations.
    pub fn set_budget(&self, budget: Budget) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.extension_budget = budget;
    }

    /// Get the current extension operation budget.
    pub fn budget(&self) -> Budget {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.extension_budget
    }

    /// Create a `Cx` for extension operations using the configured budget.
    ///
    /// If a budget with constraints is set, returns a budget-constrained Cx.
    /// Otherwise returns a standard request-scoped Cx.
    pub fn extension_cx(&self) -> Cx {
        let budget = self.budget();
        if budget.deadline.is_some() || budget.poll_quota < u32::MAX || budget.cost_quota.is_some()
        {
            Cx::for_request_with_budget(budget)
        } else {
            Cx::for_request()
        }
    }

    /// Compute the effective timeout for an operation, taking the minimum of
    /// the per-operation timeout and the remaining manager-level budget deadline.
    ///
    /// When the manager has a constrained budget (e.g. during shutdown), this
    /// ensures individual operations don't outlast the overall budget.
    pub(super) fn effective_timeout(&self, operation_timeout_ms: u64) -> u64 {
        let budget = self.budget();
        budget.deadline.map_or(operation_timeout_ms, |deadline| {
            let now = wall_now();
            let remaining_ms = deadline.as_millis().saturating_sub(now.as_millis());
            operation_timeout_ms.min(remaining_ms)
        })
    }

    fn runtime_risk_extension_key(extension_id: Option<&str>) -> String {
        extension_id.unwrap_or("<unknown>").to_string()
    }

    pub(super) fn record_hostcall_marshalling_fallback_count(
        &self,
        extension_id: Option<&str>,
        fallback_reason: Option<&str>,
    ) -> u64 {
        let ext_key = Self::runtime_risk_extension_key(extension_id);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard
            .hostcall_marshalling_fallback_counts
            .entry(ext_key)
            .or_insert(0);
        if fallback_reason.is_some() {
            *entry = entry.saturating_add(1);
        }
        let result = *entry;
        drop(guard);
        result
    }

    fn runtime_risk_push_ledger(
        guard: &mut ExtensionManagerInner,
        mut entry: RuntimeRiskLedgerEntry,
    ) -> RuntimeRiskLedgerEntry {
        let prev_hash = guard.runtime_risk_last_hash.clone();
        entry.prev_ledger_hash.clone_from(&prev_hash);
        entry.ledger_hash = runtime_risk_compute_ledger_hash(&entry, prev_hash.as_deref());

        guard.runtime_risk_last_hash = Some(entry.ledger_hash.clone());
        guard.runtime_risk_ledger.push_back(entry.clone());
        while guard.runtime_risk_ledger.len() > guard.runtime_risk_config.ledger_limit {
            let _ = guard.runtime_risk_ledger.pop_front();
        }
        entry
    }

    fn runtime_risk_push_telemetry(
        guard: &mut ExtensionManagerInner,
        entry: RuntimeHostcallTelemetryEvent,
    ) {
        guard.runtime_hostcall_telemetry.push_back(entry);
        while guard.runtime_hostcall_telemetry.len() > guard.runtime_risk_config.ledger_limit {
            let _ = guard.runtime_hostcall_telemetry.pop_front();
        }
    }

    #[allow(clippy::needless_pass_by_value)]
    pub fn set_runtime_risk_config(&self, config: RuntimeRiskConfig) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let clamped = RuntimeRiskConfig {
            enabled: config.enabled,
            enforce: config.enforce,
            alpha: config.alpha.clamp(1.0e-6, 0.5),
            window_size: config.window_size.clamp(8, 4096),
            ledger_limit: config.ledger_limit.clamp(32, 20_000),
            decision_timeout_ms: config.decision_timeout_ms.clamp(1, 2_000),
            fail_closed: config.fail_closed,
        };
        guard.runtime_risk_config = clamped;
    }

    pub fn runtime_risk_config(&self) -> RuntimeRiskConfig {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .runtime_risk_config
            .clone()
    }

    // ── SEC-7.2: Graduated enforcement rollout ──────────────────────────

    /// Get the current rollout phase.
    pub fn rollout_phase(&self) -> RolloutPhase {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .rollout_tracker
            .phase
    }

    /// Set the rollout phase explicitly (operator override).
    pub fn set_rollout_phase(&self, phase: RolloutPhase) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.rollout_tracker.set_phase(phase);
        // Sync the `enforce` flag with the phase.
        guard.runtime_risk_config.enforce = phase.is_enforcing();
    }

    /// Advance the rollout to the next phase. Returns `true` if changed.
    pub fn advance_rollout(&self) -> bool {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let advanced = guard.rollout_tracker.advance();
        if advanced {
            guard.runtime_risk_config.enforce = guard.rollout_tracker.phase.is_enforcing();
        }
        advanced
    }

    /// Record a risk decision for rollback trigger evaluation.
    /// Returns `true` if a rollback was triggered.
    pub fn record_rollout_decision(
        &self,
        latency_ms: u64,
        was_error: bool,
        was_false_positive: bool,
    ) -> bool {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let triggered =
            guard
                .rollout_tracker
                .record_decision(latency_ms, was_error, was_false_positive);
        if triggered {
            guard.runtime_risk_config.enforce = false;
        }
        triggered
    }

    /// Configure the rollback trigger thresholds.
    pub fn set_rollback_trigger(&self, trigger: &RollbackTrigger) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Validate inputs to prevent misconfiguration that could silently
        // disable rollback triggers (NaN, 0 window, negative rates).
        guard.rollout_tracker.trigger = RollbackTrigger {
            max_false_positive_rate: if trigger.max_false_positive_rate.is_nan() {
                RollbackTrigger::default().max_false_positive_rate
            } else {
                trigger.max_false_positive_rate.clamp(0.0, 1.0)
            },
            max_error_rate: if trigger.max_error_rate.is_nan() {
                RollbackTrigger::default().max_error_rate
            } else {
                trigger.max_error_rate.clamp(0.0, 1.0)
            },
            window_size: trigger.window_size.clamp(10, 10_000),
            max_latency_ms: trigger.max_latency_ms.max(1),
        };
    }

    /// Get a snapshot of the current rollout state for operator inspection.
    pub fn rollout_state(&self) -> RolloutState {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let phase = guard.rollout_tracker.phase;
        let enforce = guard.runtime_risk_config.enforce;
        let enabled = guard.runtime_risk_config.enabled;
        let last_transition_ms = guard.rollout_tracker.last_transition_ms;
        let transition_count = guard.rollout_tracker.transition_count;
        let rolled_back_from = guard.rollout_tracker.rolled_back_from;
        let window_stats = guard.rollout_tracker.window_stats();
        drop(guard);
        RolloutState {
            phase,
            enforce,
            enabled,
            last_transition_ms,
            transition_count,
            rolled_back_from,
            window_stats,
        }
    }

    // ── SEC-4.1: Per-extension resource quota check ──────────────────────

    /// Check per-extension resource quotas before dispatching a hostcall.
    /// Returns [`QuotaCheckResult::Exceeded`] if any configured limit is breached.
    ///
    /// Quota config resolution: per-extension override (from policy) > global default.
    pub(super) fn check_quota(
        &self,
        extension_id: Option<&str>,
        capability: &str,
        now_ms: i64,
        policy: &ExtensionPolicy,
    ) -> QuotaCheckResult {
        let Some(ext_id) = extension_id else {
            return QuotaCheckResult::Allowed;
        };
        let Ok(mut guard) = self.inner.lock() else {
            return QuotaCheckResult::Allowed;
        };

        // Package-specific configuration may tighten or replace the global
        // default, but cannot discard a bound on the old filename identity.
        let exact_quota = policy
            .per_extension
            .get(ext_id)
            .and_then(|ovr| ovr.quota.as_ref());
        let inherited_quota = package_extension_policy_alias(ext_id)
            .and_then(|alias| policy.per_extension.get(alias))
            .and_then(|ovr| ovr.quota.as_ref());
        let mut quota_config = exact_quota
            .cloned()
            .unwrap_or_else(|| guard.quota_config.clone());
        if let Some(inherited) = inherited_quota {
            quota_config.restrict_to(inherited);
        }

        let state = guard.quota_states.entry(ext_id.to_string()).or_default();

        let result = check_extension_quota(&quota_config, state, now_ms, capability);

        // Record breach telemetry if quota was exceeded.
        if let QuotaCheckResult::Exceeded { ref reason } = result {
            guard.quota_breach_events.push_back(QuotaBreachEvent {
                ts_ms: now_ms,
                extension_id: ext_id.to_string(),
                capability: capability.to_string(),
                reason: reason.clone(),
                quota_config_source: if exact_quota.is_some() || inherited_quota.is_some() {
                    "per_extension"
                } else {
                    "global"
                }
                .to_string(),
            });
        }

        result
    }

    /// Record subprocess spawn (increments active subprocess counter).
    pub fn record_subprocess_spawn(&self, extension_id: &str) {
        if let Ok(mut guard) = self.inner.lock() {
            let state = guard
                .quota_states
                .entry(extension_id.to_string())
                .or_default();
            state.active_subprocesses += 1;
        }
    }

    /// Record subprocess exit (decrements active subprocess counter).
    pub fn record_subprocess_exit(&self, extension_id: &str) {
        if let Ok(mut guard) = self.inner.lock() {
            let state = guard
                .quota_states
                .entry(extension_id.to_string())
                .or_default();
            state.active_subprocesses = state.active_subprocesses.saturating_sub(1);
        }
    }

    /// Record bytes written by an extension (for write quota tracking).
    pub fn record_write_bytes(&self, extension_id: &str, bytes: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            let state = guard
                .quota_states
                .entry(extension_id.to_string())
                .or_default();
            state.write_bytes_total = state.write_bytes_total.saturating_add(bytes);
        }
    }

    /// Get the current quota state for an extension (for telemetry/inspection).
    pub fn quota_state(&self, extension_id: &str) -> Option<(u64, u32, u64, u64)> {
        let guard = self.inner.lock().ok()?;
        guard.quota_states.get(extension_id).map(|s| {
            (
                s.hostcalls_total,
                s.active_subprocesses,
                s.write_bytes_total,
                s.http_requests_total,
            )
        })
    }

    /// Update the budget-controller configuration.
    #[allow(clippy::too_many_lines)]
    pub fn set_budget_controller_config(&self, config: ExtensionBudgetControllerConfig) {
        if let Ok(mut guard) = self.inner.lock() {
            let mut clamped = config;
            let default_regime_shift = RegimeShiftConfig::for_tier(clamped.tier);
            let default_safety = SafetyEnvelopeConfig::for_tier(clamped.tier);
            let default_oco = OcoTunerConfig::for_tier(clamped.tier);

            clamped.overload_window_ms = clamped.overload_window_ms.max(100);
            clamped.overload_signals_to_fallback = clamped.overload_signals_to_fallback.max(1);
            clamped.recovery_successes_to_exit = clamped.recovery_successes_to_exit.max(1);

            if !clamped.regime_shift.cusum_k.is_finite() || clamped.regime_shift.cusum_k <= 0.0 {
                clamped.regime_shift.cusum_k = default_regime_shift.cusum_k;
            }
            if !clamped.regime_shift.cusum_h.is_finite() || clamped.regime_shift.cusum_h <= 0.0 {
                clamped.regime_shift.cusum_h = default_regime_shift.cusum_h;
            }
            if !clamped.regime_shift.bocpd_lambda.is_finite()
                || clamped.regime_shift.bocpd_lambda <= 0.0
            {
                clamped.regime_shift.bocpd_lambda = default_regime_shift.bocpd_lambda;
            }
            clamped.regime_shift.bocpd_threshold =
                if clamped.regime_shift.bocpd_threshold.is_finite() {
                    clamped.regime_shift.bocpd_threshold.clamp(0.01, 0.99)
                } else {
                    default_regime_shift.bocpd_threshold
                };
            clamped.regime_shift.bocpd_max_run_length =
                clamped.regime_shift.bocpd_max_run_length.clamp(8, 10_000);

            clamped.safety_envelope.conformal_confidence =
                if clamped.safety_envelope.conformal_confidence.is_finite() {
                    clamped
                        .safety_envelope
                        .conformal_confidence
                        .clamp(0.5, 0.999)
                } else {
                    default_safety.conformal_confidence
                };
            clamped.safety_envelope.conformal_calibration_size = clamped
                .safety_envelope
                .conformal_calibration_size
                .clamp(16, 10_000);
            clamped.safety_envelope.pac_bayes_delta =
                if clamped.safety_envelope.pac_bayes_delta.is_finite() {
                    clamped.safety_envelope.pac_bayes_delta.clamp(1.0e-6, 0.5)
                } else {
                    default_safety.pac_bayes_delta
                };
            clamped.safety_envelope.pac_bayes_prior_weight =
                if clamped.safety_envelope.pac_bayes_prior_weight.is_finite() {
                    clamped
                        .safety_envelope
                        .pac_bayes_prior_weight
                        .clamp(0.01, 100.0)
                } else {
                    default_safety.pac_bayes_prior_weight
                };
            clamped.safety_envelope.safety_error_threshold =
                if clamped.safety_envelope.safety_error_threshold.is_finite() {
                    clamped
                        .safety_envelope
                        .safety_error_threshold
                        .clamp(0.0, 1.0)
                } else {
                    default_safety.safety_error_threshold
                };
            clamped.safety_envelope.min_observations =
                clamped.safety_envelope.min_observations.max(1);

            if !clamped.oco_tuner.learning_rate.is_finite()
                || clamped.oco_tuner.learning_rate <= 0.0
            {
                clamped.oco_tuner.learning_rate = default_oco.learning_rate;
            }
            clamped.oco_tuner.learning_rate = clamped.oco_tuner.learning_rate.clamp(1.0e-4, 1.0);

            if !clamped.oco_tuner.min_queue_budget.is_finite() {
                clamped.oco_tuner.min_queue_budget = default_oco.min_queue_budget;
            }
            if !clamped.oco_tuner.max_queue_budget.is_finite() {
                clamped.oco_tuner.max_queue_budget = default_oco.max_queue_budget;
            }
            if clamped.oco_tuner.min_queue_budget <= 0.0 {
                clamped.oco_tuner.min_queue_budget = default_oco.min_queue_budget;
            }
            if clamped.oco_tuner.max_queue_budget < clamped.oco_tuner.min_queue_budget {
                clamped.oco_tuner.max_queue_budget = clamped.oco_tuner.min_queue_budget;
            }

            if !clamped.oco_tuner.min_batch_budget.is_finite() {
                clamped.oco_tuner.min_batch_budget = default_oco.min_batch_budget;
            }
            if !clamped.oco_tuner.max_batch_budget.is_finite() {
                clamped.oco_tuner.max_batch_budget = default_oco.max_batch_budget;
            }
            if clamped.oco_tuner.min_batch_budget <= 0.0 {
                clamped.oco_tuner.min_batch_budget = default_oco.min_batch_budget;
            }
            if clamped.oco_tuner.max_batch_budget < clamped.oco_tuner.min_batch_budget {
                clamped.oco_tuner.max_batch_budget = clamped.oco_tuner.min_batch_budget;
            }

            if !clamped.oco_tuner.min_time_slice_ms.is_finite() {
                clamped.oco_tuner.min_time_slice_ms = default_oco.min_time_slice_ms;
            }
            if !clamped.oco_tuner.max_time_slice_ms.is_finite() {
                clamped.oco_tuner.max_time_slice_ms = default_oco.max_time_slice_ms;
            }
            if clamped.oco_tuner.min_time_slice_ms <= 0.0 {
                clamped.oco_tuner.min_time_slice_ms = default_oco.min_time_slice_ms;
            }
            if clamped.oco_tuner.max_time_slice_ms < clamped.oco_tuner.min_time_slice_ms {
                clamped.oco_tuner.max_time_slice_ms = clamped.oco_tuner.min_time_slice_ms;
            }

            clamped.oco_tuner.initial_queue_budget =
                if clamped.oco_tuner.initial_queue_budget.is_finite() {
                    clamped.oco_tuner.initial_queue_budget
                } else {
                    default_oco.initial_queue_budget
                }
                .clamp(
                    clamped.oco_tuner.min_queue_budget,
                    clamped.oco_tuner.max_queue_budget,
                );
            clamped.oco_tuner.initial_batch_budget =
                if clamped.oco_tuner.initial_batch_budget.is_finite() {
                    clamped.oco_tuner.initial_batch_budget
                } else {
                    default_oco.initial_batch_budget
                }
                .clamp(
                    clamped.oco_tuner.min_batch_budget,
                    clamped.oco_tuner.max_batch_budget,
                );
            clamped.oco_tuner.initial_time_slice_ms =
                if clamped.oco_tuner.initial_time_slice_ms.is_finite() {
                    clamped.oco_tuner.initial_time_slice_ms
                } else {
                    default_oco.initial_time_slice_ms
                }
                .clamp(
                    clamped.oco_tuner.min_time_slice_ms,
                    clamped.oco_tuner.max_time_slice_ms,
                );
            clamped.oco_tuner.rollback_loss_threshold =
                if clamped.oco_tuner.rollback_loss_threshold.is_finite() {
                    clamped.oco_tuner.rollback_loss_threshold.clamp(0.1, 10.0)
                } else {
                    default_oco.rollback_loss_threshold
                };

            if !clamped.enabled || !clamped.safety_envelope.enabled {
                for state in guard.budget_fallback_states.values_mut() {
                    state.safety_envelope.clear_veto();
                    state.service_safety_envelope.clear_veto();
                }
            }

            guard.budget_controller_config = clamped;
        }
    }

    /// Snapshot the budget-controller configuration.
    pub fn budget_controller_config(&self) -> ExtensionBudgetControllerConfig {
        self.inner
            .lock()
            .map(|guard| guard.budget_controller_config.clone())
            .unwrap_or_default()
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn record_budget_overload_signal(
        &self,
        extension_id: Option<&str>,
        reason: &str,
        queue_depth: Option<usize>,
        queue_capacity: Option<usize>,
    ) {
        let Some(ext_id) = extension_id.map(str::trim).filter(|id| !id.is_empty()) else {
            return;
        };
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        let config = guard.budget_controller_config.clone();
        if !config.enabled {
            return;
        }

        let state = guard
            .budget_fallback_states
            .entry(ext_id.to_string())
            .or_default();
        if config.oco_tuner.enabled && state.oco_tuner.is_none() {
            state.oco_tuner = Some(OcoTunerState::from_config(&config.oco_tuner));
        }
        let now_ms = runtime_risk_now_ms();
        let horizon = now_ms.saturating_sub(i64::try_from(config.overload_window_ms).unwrap_or(0));
        while state
            .overload_timestamps_ms
            .front()
            .is_some_and(|ts| *ts < horizon)
        {
            let _ = state.overload_timestamps_ms.pop_front();
        }

        // Compute inter-arrival interval BEFORE advancing last_observation_ms so
        // both regime-shift detectors and the safety envelope observe real elapsed ms
        // rather than `now_ms - now_ms == 0.0`.
        #[allow(clippy::cast_precision_loss)]
        let interval_ms = state
            .regime_shift
            .cusum
            .last_observation_ms
            .map_or(0.0, |prev| (now_ms.saturating_sub(prev)) as f64);
        state.regime_shift.cusum.last_observation_ms = Some(now_ms);

        // Feed regime-shift detectors with inter-arrival interval.
        let regime_shift_triggered = if config.regime_shift.enabled {
            let cusum_alarm = state.regime_shift.cusum.observe(
                interval_ms,
                config.regime_shift.cusum_k,
                config.regime_shift.cusum_h,
            );
            let bocpd_alarm = state.regime_shift.bocpd.observe(
                interval_ms,
                config.regime_shift.bocpd_lambda,
                config.regime_shift.bocpd_threshold,
                config.regime_shift.bocpd_max_run_length,
            );

            if cusum_alarm || bocpd_alarm {
                let source = if cusum_alarm { "cusum" } else { "bocpd" };
                state.regime_shift.triggered = true;
                state.regime_shift.trigger_source = Some(source);
                state.regime_shift.trigger_count += 1;
                true
            } else {
                false
            }
        } else {
            false
        };

        // Feed safety envelope with the true inter-arrival latency observation.
        let safety_veto = if config.safety_envelope.enabled {
            state
                .safety_envelope
                .evaluate(interval_ms, false, &config.safety_envelope)
        } else {
            false
        };

        state.overload_timestamps_ms.push_back(now_ms);
        state.healthy_success_streak = 0;
        state.last_trigger_reason = Some(reason.to_string());
        let oco_update = state
            .oco_tuner
            .as_mut()
            .filter(|_| config.oco_tuner.enabled)
            .map(|state| state.update(true, queue_depth, queue_capacity, &config.oco_tuner));
        let adaptive_threshold = state
            .oco_tuner
            .as_ref()
            .filter(|_| config.oco_tuner.enabled)
            .map_or_else(
                || config.overload_signals_to_fallback.max(1),
                |state| state.adaptive_overload_threshold(config.overload_signals_to_fallback),
            );

        let signal_count = u32::try_from(state.overload_timestamps_ms.len()).unwrap_or(u32::MAX);
        let utilization_pct = if adaptive_threshold == 0 {
            0.0
        } else {
            (f64::from(signal_count) / f64::from(adaptive_threshold)) * 100.0
        };

        // Enter fallback if the classic signal count threshold is met,
        // the regime-shift detector fires, OR the safety envelope vetoes.
        let count_trigger = signal_count >= adaptive_threshold;
        let oco_guardrail_triggered = oco_update.is_some_and(|update| update.rolled_back);
        if !state.in_fallback
            && (count_trigger || regime_shift_triggered || safety_veto || oco_guardrail_triggered)
        {
            let trigger_kind = if safety_veto && !count_trigger && !regime_shift_triggered {
                state
                    .safety_envelope
                    .veto_reason
                    .unwrap_or("safety_envelope")
            } else if oco_guardrail_triggered && !count_trigger && !regime_shift_triggered {
                "oco_guardrail"
            } else if regime_shift_triggered && !count_trigger {
                state.regime_shift.trigger_source.unwrap_or("regime_shift")
            } else {
                "count_threshold"
            };
            let oco_snapshot = state.oco_tuner.as_ref().map(OcoTunerState::snapshot);
            state.in_fallback = true;
            tracing::warn!(
                event = "host_call.budget_controller.fallback_entered",
                extension_id = %ext_id,
                budget_tier = config.tier.as_str(),
                trigger_reason = %reason,
                trigger_kind,
                overload_signal_count = signal_count,
                overload_signal_threshold = adaptive_threshold,
                overload_signal_threshold_base = config.overload_signals_to_fallback,
                overload_window_ms = config.overload_window_ms,
                recovery_successes_to_exit = config.recovery_successes_to_exit,
                queue_depth,
                queue_capacity,
                overload_utilization_pct = utilization_pct,
                regime_shift_triggered,
                safety_veto,
                oco_guardrail_triggered,
                oco_enabled = config.oco_tuner.enabled,
                oco_queue_budget = ?oco_snapshot.as_ref().map(|s| s.queue_budget),
                oco_batch_budget = ?oco_snapshot.as_ref().map(|s| s.batch_budget),
                oco_time_slice_ms = ?oco_snapshot.as_ref().map(|s| s.time_slice_ms),
                oco_cumulative_regret = ?oco_snapshot.as_ref().map(|s| s.cumulative_regret),
                oco_instantaneous_loss = ?oco_update.as_ref().map(|u| u.instantaneous_loss),
                oco_update_cumulative_regret = ?oco_update.as_ref().map(|u| u.cumulative_regret),
                oco_guardrail_rollbacks = ?oco_snapshot.as_ref().map(|s| s.guardrail_rollbacks),
                fallback_lane = "compat",
                "Budget controller entered compatibility fallback mode"
            );
            return;
        }

        let oco_snapshot = state.oco_tuner.as_ref().map(OcoTunerState::snapshot);
        tracing::debug!(
            event = "host_call.budget_controller.signal",
            extension_id = %ext_id,
            budget_tier = config.tier.as_str(),
            trigger_reason = %reason,
            overload_signal_count = signal_count,
            overload_signal_threshold = adaptive_threshold,
            overload_signal_threshold_base = config.overload_signals_to_fallback,
            overload_window_ms = config.overload_window_ms,
            queue_depth,
            queue_capacity,
            overload_utilization_pct = utilization_pct,
            fallback_active = state.in_fallback,
            regime_shift_triggered,
            safety_veto,
            oco_enabled = config.oco_tuner.enabled,
            oco_queue_budget = ?oco_snapshot.as_ref().map(|s| s.queue_budget),
            oco_batch_budget = ?oco_snapshot.as_ref().map(|s| s.batch_budget),
            oco_time_slice_ms = ?oco_snapshot.as_ref().map(|s| s.time_slice_ms),
            oco_cumulative_regret = ?oco_snapshot.as_ref().map(|s| s.cumulative_regret),
            oco_instantaneous_loss = ?oco_update.as_ref().map(|u| u.instantaneous_loss),
            oco_update_cumulative_regret = ?oco_update.as_ref().map(|u| u.cumulative_regret),
            oco_guardrail_rollbacks = ?oco_snapshot.as_ref().map(|s| s.guardrail_rollbacks),
            "Budget controller recorded overload/anomaly signal"
        );
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn record_budget_call_outcome(
        &self,
        extension_id: Option<&str>,
        success: bool,
        duration_ms: f64,
    ) {
        let Some(ext_id) = extension_id.map(str::trim).filter(|id| !id.is_empty()) else {
            return;
        };
        let duration_ms = if duration_ms.is_finite() && duration_ms >= 0.0 {
            duration_ms
        } else {
            0.0
        };
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        let config = guard.budget_controller_config.clone();
        if !config.enabled {
            return;
        }
        let state = guard
            .budget_fallback_states
            .entry(ext_id.to_string())
            .or_default();

        // Execution duration and overload inter-arrival time are independent
        // signals. Observe completed calls in both lanes so a slow successful
        // call cannot count as recovery merely because it returned no error.
        state.service_observations = state.service_observations.saturating_add(1);
        let safety_veto =
            state
                .service_safety_envelope
                .evaluate(duration_ms, success, &config.safety_envelope);
        let regime_shift_triggered = if config.regime_shift.enabled {
            let cusum_alarm = state.service_regime_shift.cusum.observe(
                duration_ms,
                config.regime_shift.cusum_k,
                config.regime_shift.cusum_h,
            );
            let bocpd_alarm = state.service_regime_shift.bocpd.observe(
                duration_ms,
                config.regime_shift.bocpd_lambda,
                config.regime_shift.bocpd_threshold,
                config.regime_shift.bocpd_max_run_length,
            );
            if cusum_alarm || bocpd_alarm {
                let source = if cusum_alarm { "cusum" } else { "bocpd" };
                state.service_regime_shift.triggered = true;
                state.service_regime_shift.trigger_source = Some(source);
                state.service_regime_shift.trigger_count =
                    state.service_regime_shift.trigger_count.saturating_add(1);
                true
            } else {
                false
            }
        } else {
            false
        };
        // The regime detector must still work when the independently
        // configurable envelope is disabled and records no observations.
        let calibrated_regime_shift = regime_shift_triggered
            && state.service_observations >= u64::from(config.safety_envelope.min_observations);

        if state.in_fallback {
            let oco_update = state
                .oco_tuner
                .as_mut()
                .filter(|_| config.oco_tuner.enabled)
                .map(|oco| oco.update(!success, None, None, &config.oco_tuner));

            if !success || safety_veto || calibrated_regime_shift {
                state.healthy_success_streak = 0;
                return;
            }

            state.healthy_success_streak = state.healthy_success_streak.saturating_add(1);
            if state.healthy_success_streak < config.recovery_successes_to_exit {
                return;
            }

            state.in_fallback = false;
            state.healthy_success_streak = 0;
            state.overload_timestamps_ms.clear();
            // Overload recovery starts a new signal window.
            state.regime_shift.cusum.reset_cumsum();
            state.regime_shift.bocpd.reset();
            state.regime_shift.triggered = false;
            state.regime_shift.trigger_source = None;
            state.safety_envelope.reset();
            // Keep the service evidence that established recovery. Discarding
            // its calibration would manufacture cold-start uncertainty and
            // repeatedly put healthy traffic back into fallback.
            state.service_regime_shift.cusum.reset_cumsum();
            state.service_regime_shift.triggered = false;
            state.service_regime_shift.trigger_source = None;
            let oco_snapshot = state.oco_tuner.as_ref().map(OcoTunerState::snapshot);
            tracing::info!(
                event = "host_call.budget_controller.recovered",
                extension_id = %ext_id,
                budget_tier = config.tier.as_str(),
                recovery_successes = config.recovery_successes_to_exit,
                duration_ms,
                oco_enabled = config.oco_tuner.enabled,
                oco_queue_budget = ?oco_snapshot.as_ref().map(|s| s.queue_budget),
                oco_batch_budget = ?oco_snapshot.as_ref().map(|s| s.batch_budget),
                oco_time_slice_ms = ?oco_snapshot.as_ref().map(|s| s.time_slice_ms),
                oco_cumulative_regret = ?oco_snapshot.as_ref().map(|s| s.cumulative_regret),
                oco_instantaneous_loss = ?oco_update.as_ref().map(|u| u.instantaneous_loss),
                oco_update_cumulative_regret = ?oco_update.as_ref().map(|u| u.cumulative_regret),
                fallback_lane = "fast",
                "Budget controller exited compatibility fallback mode"
            );
            return;
        }

        if safety_veto || calibrated_regime_shift {
            let trigger_kind = if safety_veto {
                state
                    .service_safety_envelope
                    .veto_reason
                    .unwrap_or("service_latency_safety_envelope")
            } else {
                state
                    .service_regime_shift
                    .trigger_source
                    .unwrap_or("service_latency_regime_shift")
            };
            state.in_fallback = true;
            state.healthy_success_streak = 0;
            state.last_trigger_reason = Some("service_latency_shift".to_string());
            tracing::warn!(
                event = "host_call.budget_controller.fallback_entered",
                extension_id = %ext_id,
                budget_tier = config.tier.as_str(),
                trigger_reason = "service_latency_shift",
                trigger_kind,
                duration_ms,
                safety_veto,
                regime_shift_triggered,
                fallback_lane = "compat",
                "Budget controller entered compatibility fallback mode on sustained service-latency shift"
            );
        }
    }

    /// Snapshot aggregate reactor queue depth and capacity when the opt-in
    /// reactor mesh is enabled.
    pub(super) fn reactor_queue_saturation(&self) -> (Option<usize>, Option<usize>) {
        self.reactor_telemetry().map_or((None, None), |telemetry| {
            let depth = telemetry.queue_depths.iter().sum::<usize>();
            let capacity = telemetry
                .shard_count
                .saturating_mul(telemetry.lane_capacity);
            (Some(depth), Some(capacity))
        })
    }

    /// Snapshot the overload inter-arrival regime-shift state for an extension.
    pub fn regime_shift_snapshot(&self, extension_id: &str) -> Option<RegimeShiftSnapshot> {
        let guard = self.inner.lock().ok()?;
        guard
            .budget_fallback_states
            .get(extension_id)
            .map(|state| state.regime_shift.snapshot())
    }

    /// Snapshot regime-shift detection over measured hostcall execution time.
    pub fn service_regime_shift_snapshot(&self, extension_id: &str) -> Option<RegimeShiftSnapshot> {
        let guard = self.inner.lock().ok()?;
        guard
            .budget_fallback_states
            .get(extension_id)
            .map(|state| state.service_regime_shift.snapshot())
    }

    /// Check if any extension has an active safety envelope veto.
    ///
    /// When any extension is in a vetoed state, aggressive optimization
    /// (e.g. AMAC interleaving) should be disabled to remain conservative.
    #[must_use]
    pub fn any_safety_envelope_vetoing(&self) -> bool {
        let Ok(guard) = self.inner.lock() else {
            return false;
        };
        guard
            .budget_fallback_states
            .values()
            .any(|state| state.safety_envelope.vetoing || state.service_safety_envelope.vetoing)
    }

    /// Snapshot the overload-signal safety envelope for an extension.
    pub fn safety_envelope_snapshot(&self, extension_id: &str) -> Option<SafetyEnvelopeSnapshot> {
        let guard = self.inner.lock().ok()?;
        let config = &guard.budget_controller_config;
        guard
            .budget_fallback_states
            .get(extension_id)
            .map(|state| state.safety_envelope.snapshot(&config.safety_envelope))
    }

    /// Snapshot the independent execution-time and outcome safety envelope.
    pub fn service_safety_envelope_snapshot(
        &self,
        extension_id: &str,
    ) -> Option<SafetyEnvelopeSnapshot> {
        let guard = self.inner.lock().ok()?;
        let config = &guard.budget_controller_config;
        guard.budget_fallback_states.get(extension_id).map(|state| {
            state
                .service_safety_envelope
                .snapshot(&config.safety_envelope)
        })
    }

    /// Snapshot OCO tuner state for an extension.
    pub fn oco_tuner_snapshot(&self, extension_id: &str) -> Option<OcoTunerSnapshot> {
        let guard = self.inner.lock().ok()?;
        guard
            .budget_fallback_states
            .get(extension_id)
            .and_then(|state| state.oco_tuner.as_ref().map(OcoTunerState::snapshot))
    }

    #[cfg(test)]
    pub(super) fn budget_fallback_state_snapshot(
        &self,
        extension_id: &str,
    ) -> Option<(bool, u32, usize, Option<String>)> {
        let guard = self.inner.lock().ok()?;
        guard.budget_fallback_states.get(extension_id).map(|state| {
            (
                state.in_fallback,
                state.healthy_success_streak,
                state.overload_timestamps_ms.len(),
                state.last_trigger_reason.clone(),
            )
        })
    }

    /// Update the global quota configuration.
    pub fn set_quota_config(&self, config: ExtensionQuotaConfig) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.quota_config = config;
        }
    }

    /// Drain and return all quota breach telemetry events.
    pub fn drain_quota_breach_events(&self) -> Vec<QuotaBreachEvent> {
        self.inner.lock().ok().map_or_else(Vec::new, |mut guard| {
            guard.quota_breach_events.drain(..).collect()
        })
    }

    /// Get the count of recorded quota breach events (for inspection).
    pub fn quota_breach_count(&self) -> usize {
        self.inner
            .lock()
            .ok()
            .map_or(0, |guard| guard.quota_breach_events.len())
    }

    /// Reset quota counters for a specific extension (e.g. on extension reload).
    /// The sliding window timestamps and monotonic counters are cleared.
    pub fn reset_quota_state(&self, extension_id: &str) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.quota_states.remove(extension_id);
        }
    }

    // ── Replay trace integration ────────────────────────────────────

    /// Enable replay trace recording with the given budget/config.
    pub fn enable_replay(&self, config: crate::extension_replay::ReplayLaneConfig) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.replay_config = Some(config);
        }
    }

    /// Disable replay trace recording.
    pub fn disable_replay(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.replay_config = None;
        }
    }

    /// Store a completed replay trace bundle from a dispatch cycle.
    pub fn store_replay_bundle(&self, bundle: crate::extension_replay::ReplayTraceBundle) {
        if let Ok(mut guard) = self.inner.lock() {
            // Keep at most 64 recent bundles to bound memory.
            while guard.replay_bundles.len() >= 64 {
                guard.replay_bundles.pop_front();
            }
            guard.replay_bundles.push_back(bundle);
        }
    }

    /// Drain and return all stored replay trace bundles.
    pub fn drain_replay_bundles(&self) -> Vec<crate::extension_replay::ReplayTraceBundle> {
        self.inner.lock().ok().map_or_else(Vec::new, |mut guard| {
            guard.replay_bundles.drain(..).collect()
        })
    }

    /// Get the current replay lane config (if enabled).
    #[must_use]
    pub fn replay_config(&self) -> Option<crate::extension_replay::ReplayLaneConfig> {
        self.inner
            .lock()
            .ok()
            .and_then(|guard| guard.replay_config.clone())
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::significant_drop_tightening,
        clippy::cast_precision_loss,
        clippy::suboptimal_flops
    )]
    pub(super) fn evaluate_runtime_risk(
        &self,
        extension_id: Option<&str>,
        _call_id: &str,
        capability: &str,
        method: &str,
        params_hash: &str,
        meta: RuntimeRiskCallMetadata<'_>,
        policy_reason: &str,
    ) -> Option<RuntimeRiskDecision> {
        let started = Instant::now();
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let config = guard.runtime_risk_config.clone();
        if !config.enabled {
            return None;
        }

        let ext_key = Self::runtime_risk_extension_key(extension_id);
        let state = guard.runtime_risk_states.entry(ext_key).or_default();

        let now_ms = runtime_risk_now_ms();
        let sequence_context = runtime_hostcall_sequence_context(state, now_ms);
        let argument_signals = runtime_hostcall_argument_signals(
            capability,
            method,
            meta.params,
            meta.resource_target_class,
        );
        let base = runtime_risk_clamp01(
            runtime_risk_base_score(capability, method, policy_reason)
                + argument_signals.risk_delta,
        );
        let recent_mean = if state.recent_scores.is_empty() {
            0.0
        } else {
            state.recent_scores.iter().sum::<f64>() / state.recent_scores.len() as f64
        };

        let feature_started = Instant::now();
        let features = runtime_hostcall_extract_features(
            base,
            recent_mean,
            &sequence_context,
            capability,
            policy_reason,
            meta.timeout_ms,
        );
        let feature_extraction_latency_us =
            u64::try_from(feature_started.elapsed().as_micros()).unwrap_or(u64::MAX);
        let feature_budget_exceeded =
            feature_extraction_latency_us > RUNTIME_HOSTCALL_FEATURE_BUDGET_US;

        if state.quarantined {
            let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            let mut triggers = vec!["quarantined".to_string()];
            if feature_budget_exceeded {
                triggers.push("feature_budget_exceeded".to_string());
            }
            let posterior = RuntimeRiskPosterior {
                safe_fast: 0.0,
                suspicious: 0.0,
                unsafe_: 1.0,
            };
            let expected_loss = RuntimeRiskExpectedLoss {
                allow: 120.0,
                harden: 35.0,
                deny: 2.0,
                terminate: 1.0,
            };
            let (explanation_level, explanation_summary, top_contributors, budget_state) =
                runtime_risk_build_explanation(
                    RuntimeRiskAction::Terminate,
                    1.0,
                    &posterior,
                    &expected_loss,
                    &features,
                    &triggers,
                    None,
                    RUNTIME_RISK_EXPLANATION_TERM_BUDGET,
                    RUNTIME_RISK_EXPLANATION_TIME_BUDGET_MS,
                );
            return Some(RuntimeRiskDecision {
                action: RuntimeRiskAction::Terminate,
                reason: "quarantined".to_string(),
                capability: capability.to_string(),
                method: method.to_string(),
                params_hash: params_hash.to_string(),
                args_shape_hash: meta.args_shape_hash.to_string(),
                resource_target_class: meta.resource_target_class.to_string(),
                policy_profile: meta.policy_profile.to_string(),
                timeout_ms: meta.timeout_ms,
                risk_score: 1.0,
                posterior,
                expected_loss,
                e_process: f64::INFINITY,
                e_threshold: 1.0 / config.alpha,
                conformal_residual: 1.0,
                conformal_quantile: state.previous_residual_quantile,
                drift_detected: true,
                triggers,
                explanation_schema: RUNTIME_RISK_EXPLANATION_SCHEMA_VERSION.to_string(),
                explanation_level,
                explanation_summary,
                top_contributors,
                budget_state,
                fallback_reason: None,
                elapsed_ms,
                state_label: RuntimeRiskStateLabel::Unsafe,
                sequence_context,
                features,
                feature_extraction_latency_us,
                feature_budget_exceeded,
            });
        }

        let mut risk_score = runtime_risk_clamp01((0.50 * base) + (0.30 * recent_mean));
        risk_score = runtime_risk_clamp01(
            risk_score
                + (0.12 * features.recent_error_rate)
                + (0.08 * features.burst_density_1s)
                + (0.05 * features.prior_failure_streak_norm),
        );
        if runtime_risk_is_dangerous(capability)
            && matches!(state.last_decision, Some(RuntimeRiskAction::Harden))
        {
            let escalation_bonus = if argument_signals.risk_delta >= 0.18 {
                0.10
            } else {
                0.02
            };
            risk_score = runtime_risk_clamp01(risk_score + escalation_bonus);
        }

        state.recent_scores.push_back(risk_score);
        while state.recent_scores.len() > config.window_size {
            let _ = state.recent_scores.pop_front();
        }

        // Soft Bayesian evidence update.
        let safe_evidence = (1.0 - risk_score).max(0.05);
        let suspicious_evidence = (risk_score * 0.9).max(0.01);
        let unsafe_evidence = if runtime_risk_is_dangerous(capability) {
            (risk_score * 0.8).max(0.01)
        } else {
            (risk_score * 0.35).max(0.01)
        };

        state.alpha_safe += safe_evidence;
        state.alpha_suspicious += suspicious_evidence;
        state.alpha_unsafe += unsafe_evidence;

        let denom = state.alpha_safe + state.alpha_suspicious + state.alpha_unsafe;
        let posterior = RuntimeRiskPosterior {
            safe_fast: runtime_risk_clamp01(state.alpha_safe / denom),
            suspicious: runtime_risk_clamp01(state.alpha_suspicious / denom),
            unsafe_: runtime_risk_clamp01(state.alpha_unsafe / denom),
        };

        // Anytime-valid sequential evidence (likelihood-ratio style e-process).
        let x = if risk_score >= 0.65 { 1.0 } else { 0.0 };
        let p0: f64 = 0.10;
        let p1: f64 = 0.45;
        let log_lr = if x > 0.5 {
            f64::ln(p1 / p0)
        } else {
            f64::ln((1.0 - p1) / (1.0 - p0))
        };
        state.log_e_process = (state.log_e_process + log_lr).clamp(-120.0, 120.0);
        let e_process = state.log_e_process.exp();
        let e_threshold = 1.0 / config.alpha;
        let e_process_breach = e_process >= e_threshold;

        // BOCPD-lite drift: compare first/second half moving means.
        let mut drift_detected = false;
        if state.recent_scores.len() >= config.window_size / 2 {
            let len = state.recent_scores.len();
            let split = len / 2;
            if split > 0 {
                let first_mean = state.recent_scores.iter().take(split).sum::<f64>() / split as f64;
                let second_mean =
                    state.recent_scores.iter().skip(split).sum::<f64>() / (len - split) as f64;
                drift_detected = (second_mean - first_mean).abs() >= 0.22;
            }
        }

        let conformal_residual = (risk_score - recent_mean).abs();
        let conformal_quantile = if state.residual_window.is_empty() {
            state.previous_residual_quantile
        } else {
            runtime_risk_quantile(
                state.residual_window.iter().copied().collect(),
                1.0 - config.alpha,
            )
        };
        if conformal_quantile > 0.0 && conformal_residual > conformal_quantile * 1.5 {
            drift_detected = true;
        }

        let (mut action, expected_loss, mut triggers, state_label) =
            runtime_risk_choose_action(&posterior, e_process_breach, drift_detected);

        if state.consecutive_unsafe >= 3 && posterior.unsafe_ >= 0.45 {
            action = RuntimeRiskAction::Terminate;
            triggers.push("unsafe_streak".to_string());
        }
        if feature_budget_exceeded {
            triggers.push("feature_budget_exceeded".to_string());
        }

        // SEC-3.3: Deterministic reason codes for specific feature anomalies.
        if features.burst_density_1s >= 0.5 {
            triggers.push("burst_rate_anomaly".to_string());
        }
        if features.recent_error_rate >= 0.4 {
            triggers.push("high_error_rate".to_string());
        }
        if features.prior_failure_streak_norm >= 0.25 {
            triggers.push("consecutive_failure_escalation".to_string());
        }
        if argument_signals.has(ARG_FLAG_SUSPICIOUS_EXEC) {
            triggers.push("suspicious_exec_detail".to_string());
        }
        if argument_signals.has(ARG_FLAG_DCG_PATTERN_HIT) {
            triggers.push("dcg_rule_hit".to_string());
        }
        if argument_signals.has(ARG_FLAG_DCG_HEREDOC_HIT) {
            triggers.push("dcg_heredoc_hit".to_string());
        }
        if argument_signals.has(ARG_FLAG_SENSITIVE_PATH) {
            triggers.push("sensitive_path_target".to_string());
        }
        if argument_signals.has(ARG_FLAG_PUBLIC_NETWORK) {
            triggers.push("public_network_target".to_string());
        }
        if argument_signals.has(ARG_FLAG_SECRET_ENV_ACCESS) {
            triggers.push("secret_env_access".to_string());
        }
        if runtime_risk_is_dangerous(capability)
            && matches!(state.last_decision, Some(RuntimeRiskAction::Harden))
        {
            triggers.push("dangerous_capability_escalation".to_string());
        }
        if let Some(ref prev_cap) = state.last_capability
            && prev_cap != capability
            && runtime_risk_is_dangerous(capability)
            && !runtime_risk_is_dangerous(prev_cap)
        {
            triggers.push("unseen_capability_transition".to_string());
        }
        if (meta.resource_target_class.starts_with("filesystem.")
            || meta.resource_target_class.starts_with("subprocess.")
            || meta.resource_target_class.starts_with("network.")
            || meta.resource_target_class.starts_with("credential."))
            && features.dangerous_capability > 0.5
        {
            triggers.push("sensitive_target_mismatch".to_string());
        }

        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let mut fallback_reason = None;
        if elapsed_ms > config.decision_timeout_ms {
            fallback_reason = Some("decision_timeout".to_string());
            action = if config.fail_closed {
                RuntimeRiskAction::Harden
            } else {
                RuntimeRiskAction::Allow
            };
            triggers.push("decision_timeout".to_string());
        }

        let (explanation_level, explanation_summary, top_contributors, budget_state) =
            runtime_risk_build_explanation(
                action,
                risk_score,
                &posterior,
                &expected_loss,
                &features,
                &triggers,
                fallback_reason.as_deref(),
                RUNTIME_RISK_EXPLANATION_TERM_BUDGET,
                RUNTIME_RISK_EXPLANATION_TIME_BUDGET_MS,
            );

        state.last_decision = Some(action);

        Some(RuntimeRiskDecision {
            action,
            reason: "runtime_risk".to_string(),
            capability: capability.to_string(),
            method: method.to_string(),
            params_hash: params_hash.to_string(),
            args_shape_hash: meta.args_shape_hash.to_string(),
            resource_target_class: meta.resource_target_class.to_string(),
            policy_profile: meta.policy_profile.to_string(),
            timeout_ms: meta.timeout_ms,
            risk_score,
            posterior,
            expected_loss,
            e_process,
            e_threshold,
            conformal_residual,
            conformal_quantile,
            drift_detected,
            triggers,
            explanation_schema: RUNTIME_RISK_EXPLANATION_SCHEMA_VERSION.to_string(),
            explanation_level,
            explanation_summary,
            top_contributors,
            budget_state,
            fallback_reason,
            elapsed_ms,
            state_label,
            sequence_context,
            features,
            feature_extraction_latency_us,
            feature_budget_exceeded,
        })
    }

    #[allow(
        clippy::too_many_lines,
        clippy::significant_drop_tightening,
        clippy::too_many_arguments
    )]
    pub(super) fn record_runtime_risk_outcome(
        &self,
        extension_id: Option<&str>,
        call_id: &str,
        policy_reason: &str,
        decision: &RuntimeRiskDecision,
        outcome_error_code: Option<&str>,
        duration_ms: u64,
        lane_execution: Option<&HostcallLaneExecution>,
        marshalling: &HostcallMarshallingTelemetry,
    ) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard.runtime_risk_config.enabled {
            return;
        }
        let window_size = guard.runtime_risk_config.window_size;
        let alpha = guard.runtime_risk_config.alpha;

        let ext_key = Self::runtime_risk_extension_key(extension_id);
        let (telemetry, entry) = {
            let Some(state) = guard.runtime_risk_states.get_mut(&ext_key) else {
                return;
            };

            let realized_risk = if outcome_error_code.is_some() {
                1.0
            } else {
                0.0
            };
            let predicted =
                runtime_risk_clamp01(decision.posterior.suspicious + decision.posterior.unsafe_);
            let residual = (predicted - realized_risk).abs();

            state.residual_window.push_back(residual);
            while state.residual_window.len() > window_size {
                let _ = state.residual_window.pop_front();
            }
            state.previous_residual_quantile =
                runtime_risk_quantile(state.residual_window.iter().copied().collect(), 1.0 - alpha);

            let denied_dangerous = outcome_error_code.is_some_and(|code| code == "denied")
                && runtime_risk_is_dangerous(&decision.capability);
            if decision.posterior.unsafe_ >= 0.55
                || matches!(decision.action, RuntimeRiskAction::Terminate)
                || denied_dangerous
            {
                state.consecutive_unsafe = state.consecutive_unsafe.saturating_add(1);
            } else {
                state.consecutive_unsafe = 0;
            }
            if state.consecutive_unsafe >= 3 {
                state.quarantined = true;
            }

            // Outcome-conditioned Bayesian reinforcement.
            if let Some(code) = outcome_error_code {
                if code == "denied" || code == "timeout" || code == "io" {
                    state.alpha_unsafe += 0.9;
                    state.alpha_suspicious += 0.4;
                } else {
                    state.alpha_suspicious += 0.35;
                }
            } else {
                state.alpha_safe += 0.6;
            }

            let ts_ms = runtime_risk_now_ms();
            let is_error = outcome_error_code.is_some();
            let sequence_window = window_size.max(RUNTIME_HOSTCALL_SEQUENCE_WINDOW);
            state.sequence_counter = state.sequence_counter.saturating_add(1);
            state.recent_call_timestamps_ms.push_back(ts_ms);
            while state.recent_call_timestamps_ms.len() > sequence_window {
                let _ = state.recent_call_timestamps_ms.pop_front();
            }
            state.recent_outcome_errors.push_back(is_error);
            while state.recent_outcome_errors.len() > sequence_window {
                let _ = state.recent_outcome_errors.pop_front();
            }
            state.consecutive_failures = if is_error {
                state.consecutive_failures.saturating_add(1)
            } else {
                0
            };
            state.last_capability = Some(decision.capability.clone());
            state.last_method = Some(decision.method.clone());
            state.last_resource_target_class = Some(decision.resource_target_class.clone());
            let (
                lane,
                lane_decision_reason,
                lane_fallback_reason,
                lane_matrix_key,
                lane_dispatch_latency_ms,
            ) = lane_execution.map_or_else(
                || {
                    let method = decision.method.trim().to_ascii_lowercase();
                    let capability = decision.capability.trim().to_ascii_lowercase();
                    let capability_class = hostcall_capability_class_from_capability(&capability);
                    let lane_reason = if outcome_error_code.is_some() {
                        "no_dispatch_runtime_risk"
                    } else {
                        "missing_lane_execution_metadata"
                    };
                    let lane_reason_owned = lane_reason.to_string();
                    (
                        if outcome_error_code.is_some() {
                            "compat".to_string()
                        } else {
                            "unknown".to_string()
                        },
                        lane_reason_owned.clone(),
                        Some(lane_reason_owned),
                        format!("{method}|fallback|{capability_class}"),
                        0,
                    )
                },
                |meta| {
                    (
                        meta.lane.as_str().to_string(),
                        meta.decision_reason.clone(),
                        meta.fallback_reason.clone(),
                        meta.matrix_key.to_string(),
                        meta.dispatch_latency_ms,
                    )
                },
            );
            let lane_latency_share_bps = lane_dispatch_latency_ms
                .saturating_mul(10_000)
                .checked_div(duration_ms)
                .unwrap_or(0)
                .min(10_000);

            let telemetry = RuntimeHostcallTelemetryEvent {
                schema: RUNTIME_HOSTCALL_TELEMETRY_SCHEMA_VERSION.to_string(),
                ts_ms,
                extension_id: ext_key.clone(),
                call_id: call_id.to_string(),
                capability: decision.capability.clone(),
                method: decision.method.clone(),
                params_hash: decision.params_hash.clone(),
                args_shape_hash: decision.args_shape_hash.clone(),
                resource_target_class: decision.resource_target_class.clone(),
                policy_reason: policy_reason.to_string(),
                policy_profile: decision.policy_profile.clone(),
                risk_score: decision.risk_score,
                timeout_ms: decision.timeout_ms,
                latency_ms: duration_ms,
                lane,
                lane_decision_reason,
                lane_fallback_reason,
                lane_matrix_key,
                lane_dispatch_latency_ms,
                lane_latency_share_bps,
                marshalling_path: marshalling.path.clone(),
                marshalling_latency_us: marshalling.latency_us,
                marshalling_fallback_reason: marshalling.fallback_reason.clone(),
                marshalling_fallback_count: marshalling.fallback_count,
                marshalling_superinstruction_trace_signature: marshalling
                    .superinstruction_trace_signature
                    .clone(),
                marshalling_superinstruction_plan_id: marshalling.superinstruction_plan_id.clone(),
                marshalling_superinstruction_expected_cost_delta: marshalling
                    .superinstruction_expected_cost_delta,
                marshalling_superinstruction_observed_cost_delta: marshalling
                    .superinstruction_observed_cost_delta,
                marshalling_superinstruction_deopt_reason: marshalling
                    .superinstruction_deopt_reason
                    .clone(),
                marshalling_superinstruction_jit_hit: marshalling.superinstruction_jit_hit,
                marshalling_superinstruction_jit_cost_delta: marshalling
                    .superinstruction_jit_cost_delta,
                outcome: if is_error {
                    "error".to_string()
                } else {
                    "success".to_string()
                },
                outcome_error_code: outcome_error_code.map(ToString::to_string),
                selected_action: RuntimeRiskActionValue::from(decision.action),
                reason_codes: decision.triggers.clone(),
                explanation_level: decision.explanation_level,
                explanation_summary: decision.explanation_summary.clone(),
                top_contributors: decision.top_contributors.clone(),
                budget_state: decision.budget_state.clone(),
                sequence: decision.sequence_context.clone(),
                features: decision.features.clone(),
                extraction_latency_us: decision.feature_extraction_latency_us,
                extraction_budget_us: RUNTIME_HOSTCALL_FEATURE_BUDGET_US,
                extraction_budget_exceeded: decision.feature_budget_exceeded,
                redaction_summary: "params redacted via hash-only telemetry".to_string(),
            };

            let entry = RuntimeRiskLedgerEntry {
                ts_ms,
                extension_id: ext_key.clone(),
                call_id: call_id.to_string(),
                capability: decision.capability.clone(),
                method: decision.method.clone(),
                params_hash: decision.params_hash.clone(),
                policy_reason: policy_reason.to_string(),
                risk_score: decision.risk_score,
                posterior: decision.posterior.clone(),
                expected_loss: decision.expected_loss.clone(),
                selected_action: decision.action,
                derived_state: decision.state_label,
                triggers: decision.triggers.clone(),
                fallback_reason: decision.fallback_reason.clone(),
                e_process: decision.e_process,
                e_threshold: decision.e_threshold,
                conformal_residual: residual,
                conformal_quantile: state.previous_residual_quantile,
                drift_detected: decision.drift_detected,
                outcome_error_code: outcome_error_code.map(ToString::to_string),
                explanation_schema: decision.explanation_schema.clone(),
                explanation_level: decision.explanation_level,
                explanation_summary: decision.explanation_summary.clone(),
                top_contributors: decision.top_contributors.clone(),
                budget_state: decision.budget_state.clone(),
                ledger_hash: String::new(),
                prev_ledger_hash: None,
            };
            (telemetry, entry)
        };

        Self::runtime_risk_push_telemetry(&mut guard, telemetry);

        let entry = Self::runtime_risk_push_ledger(&mut guard, entry);
        let top_contributor_codes = entry
            .top_contributors
            .iter()
            .map(|contributor| contributor.code.clone())
            .collect::<Vec<_>>();

        if matches!(
            decision.action,
            RuntimeRiskAction::Deny | RuntimeRiskAction::Terminate | RuntimeRiskAction::Harden
        ) {
            tracing::warn!(
                event = "runtime_risk.decision",
                extension_id = %entry.extension_id,
                call_id = %entry.call_id,
                capability = %entry.capability,
                method = %entry.method,
                selected_action = ?entry.selected_action,
                state = ?entry.derived_state,
                risk_score = entry.risk_score,
                e_process = entry.e_process,
                e_threshold = entry.e_threshold,
                conformal_residual = entry.conformal_residual,
                conformal_quantile = entry.conformal_quantile,
                triggers = ?entry.triggers,
                fallback_reason = ?entry.fallback_reason,
                explanation_level = ?entry.explanation_level,
                explanation_budget_exhausted = entry.budget_state.exhausted,
                explanation_terms = entry.budget_state.terms_emitted,
                top_contributors = ?top_contributor_codes,
                outcome_error_code = ?entry.outcome_error_code,
                ledger_hash = %entry.ledger_hash,
                "Runtime risk controller applied defensive action"
            );
        } else {
            tracing::info!(
                event = "runtime_risk.decision",
                extension_id = %entry.extension_id,
                call_id = %entry.call_id,
                capability = %entry.capability,
                method = %entry.method,
                selected_action = ?entry.selected_action,
                state = ?entry.derived_state,
                risk_score = entry.risk_score,
                e_process = entry.e_process,
                e_threshold = entry.e_threshold,
                conformal_residual = entry.conformal_residual,
                conformal_quantile = entry.conformal_quantile,
                triggers = ?entry.triggers,
                explanation_level = ?entry.explanation_level,
                explanation_budget_exhausted = entry.budget_state.exhausted,
                explanation_terms = entry.budget_state.terms_emitted,
                top_contributors = ?top_contributor_codes,
                ledger_hash = %entry.ledger_hash,
                "Runtime risk controller allowed hostcall"
            );
        }
    }

    pub fn runtime_risk_ledger_artifact(&self) -> RuntimeRiskLedgerArtifact {
        let entries = {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .runtime_risk_ledger
                .iter()
                .map(RuntimeRiskLedgerArtifactEntry::from)
                .collect::<Vec<_>>()
        };
        let head_ledger_hash = entries.first().map(|entry| entry.ledger_hash.clone());
        let tail_ledger_hash = entries.last().map(|entry| entry.ledger_hash.clone());
        let data_hash = runtime_risk_ledger_data_hash(&entries);
        RuntimeRiskLedgerArtifact {
            schema: RUNTIME_RISK_LEDGER_SCHEMA_VERSION.to_string(),
            generated_at_ms: runtime_risk_now_ms(),
            entry_count: entries.len(),
            head_ledger_hash,
            tail_ledger_hash,
            data_hash,
            entries,
        }
    }

    pub fn runtime_hostcall_telemetry_artifact(&self) -> RuntimeHostcallTelemetryArtifact {
        let entries = {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .runtime_hostcall_telemetry
                .iter()
                .cloned()
                .collect::<Vec<_>>()
        };
        RuntimeHostcallTelemetryArtifact {
            schema: RUNTIME_HOSTCALL_TELEMETRY_SCHEMA_VERSION.to_string(),
            generated_at_ms: runtime_risk_now_ms(),
            entry_count: entries.len(),
            entries,
        }
    }

    pub fn runtime_risk_verify_ledger(&self) -> RuntimeRiskLedgerVerificationReport {
        let artifact = self.runtime_risk_ledger_artifact();
        verify_runtime_risk_ledger_artifact(&artifact)
    }

    pub fn runtime_risk_replay_ledger(&self) -> Result<RuntimeRiskReplayArtifact> {
        let artifact = self.runtime_risk_ledger_artifact();
        replay_runtime_risk_ledger_artifact(&artifact)
    }

    pub fn runtime_risk_calibrate_ledger(
        &self,
        config: &RuntimeRiskCalibrationConfig,
    ) -> Result<RuntimeRiskCalibrationReport> {
        let artifact = self.runtime_risk_ledger_artifact();
        calibrate_runtime_risk_from_ledger(&artifact, config)
    }

    /// Build a baseline model for the given extension from the current ledger.
    pub fn build_baseline(&self, extension_id: &str) -> Result<RuntimeRiskBaselineModel> {
        let artifact = self.runtime_risk_ledger_artifact();
        build_baseline_from_ledger(&artifact, extension_id)
    }

    #[cfg(test)]
    pub(super) fn runtime_risk_ledger_snapshot(&self) -> Vec<RuntimeRiskLedgerEntry> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .runtime_risk_ledger
            .iter()
            .cloned()
            .collect()
    }

    #[cfg(test)]
    pub(super) fn runtime_hostcall_telemetry_snapshot(&self) -> Vec<RuntimeHostcallTelemetryEvent> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .runtime_hostcall_telemetry
            .iter()
            .cloned()
            .collect()
    }

    // -----------------------------------------------------------------------
    // SEC-4.3: Exec mediation + secret broker ledger accumulation & export
    // -----------------------------------------------------------------------

    /// Record an exec mediation decision into the SEC-4.3 ledger.
    pub fn record_exec_mediation(&self, entry: ExecMediationLedgerEntry) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.exec_mediation_ledger.push_back(entry);
        // Cap at same limit as runtime-risk ledger.
        while guard.exec_mediation_ledger.len() > guard.runtime_risk_config.ledger_limit {
            let _ = guard.exec_mediation_ledger.pop_front();
        }
        drop(guard);
    }

    /// Record a secret broker decision into the SEC-4.3 ledger.
    pub fn record_secret_broker(&self, entry: SecretBrokerLedgerEntry) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.secret_broker_ledger.push_back(entry);
        while guard.secret_broker_ledger.len() > guard.runtime_risk_config.ledger_limit {
            let _ = guard.secret_broker_ledger.pop_front();
        }
        drop(guard);
    }

    /// Export the exec mediation ledger as a structured artifact.
    pub fn exec_mediation_artifact(&self) -> ExecMediationArtifact {
        let entries: Vec<_> = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .exec_mediation_ledger
            .iter()
            .cloned()
            .collect();
        ExecMediationArtifact {
            schema: "pi.ext.exec_mediation_ledger.v1".to_string(),
            generated_at_ms: runtime_risk_now_ms(),
            entry_count: entries.len(),
            entries,
        }
    }

    /// Export the secret broker ledger as a structured artifact.
    pub fn secret_broker_artifact(&self) -> SecretBrokerArtifact {
        let entries: Vec<_> = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .secret_broker_ledger
            .iter()
            .cloned()
            .collect();
        SecretBrokerArtifact {
            schema: "pi.ext.secret_broker_ledger.v1".to_string(),
            generated_at_ms: runtime_risk_now_ms(),
            entry_count: entries.len(),
            entries,
        }
    }

    /// Snapshot of exec mediation entries (test helper).
    #[cfg(test)]
    fn exec_mediation_snapshot(&self) -> Vec<ExecMediationLedgerEntry> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .exec_mediation_ledger
            .iter()
            .cloned()
            .collect()
    }

    /// Snapshot of secret broker entries (test helper).
    #[cfg(test)]
    fn secret_broker_snapshot(&self) -> Vec<SecretBrokerLedgerEntry> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .secret_broker_ledger
            .iter()
            .cloned()
            .collect()
    }

    // ------------------------------------------------------------------
    // SEC-5.1: Security alert recording and export
    // ------------------------------------------------------------------

    /// Record a security alert into the SEC-5.1 alert stream.
    pub fn record_security_alert(&self, mut alert: SecurityAlert) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.security_alert_seq += 1;
        alert.sequence_id = guard.security_alert_seq;
        guard.security_alerts.push_back(alert);
        while guard.security_alerts.len() > guard.runtime_risk_config.ledger_limit {
            let _ = guard.security_alerts.pop_front();
        }
        drop(guard);
    }

    /// Export the security alert stream as a structured artifact.
    pub fn security_alert_artifact(&self) -> SecurityAlertArtifact {
        let alerts: Vec<_> = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .security_alerts
            .iter()
            .cloned()
            .collect();
        let mut category_counts = SecurityAlertCategoryCounts::default();
        let mut severity_counts = SecurityAlertSeverityCounts::default();
        for a in &alerts {
            category_counts.increment(a.category);
            severity_counts.increment(a.severity);
        }
        SecurityAlertArtifact {
            schema: SECURITY_ALERT_SCHEMA_VERSION.to_string(),
            generated_at_ms: runtime_risk_now_ms(),
            alert_count: alerts.len(),
            category_counts,
            severity_counts,
            alerts,
        }
    }

    /// Return the current count of recorded security alerts.
    pub fn security_alert_count(&self) -> usize {
        self.inner
            .lock()
            .ok()
            .map_or(0, |guard| guard.security_alerts.len())
    }

    /// Snapshot of security alerts (test helper).
    #[cfg(test)]
    pub(super) fn security_alert_snapshot(&self) -> Vec<SecurityAlert> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .security_alerts
            .iter()
            .cloned()
            .collect()
    }

    // ------------------------------------------------------------------
    // Hostcall lane emergency controls
    // ------------------------------------------------------------------

    /// Enable or disable the global hostcall compatibility-lane kill-switch.
    ///
    /// When enabled, all hostcalls that would normally use the fast lane are
    /// deterministically routed through the compatibility lane.
    #[allow(clippy::significant_drop_tightening)]
    pub fn set_hostcall_compat_kill_switch_global(&self, enabled: bool) {
        let Ok(mut guard) = self.inner.lock() else {
            tracing::error!(
                event = "host_call.compat_kill_switch.global.lock_poisoned",
                enabled,
                "Cannot set global kill-switch: lock poisoned"
            );
            return;
        };
        guard.hostcall_compat_kill_switch_global = enabled;
        self.refresh_snapshot_with_guard_release(guard);

        if enabled {
            tracing::warn!(
                event = "host_call.compat_kill_switch.global",
                enabled,
                "Enabled global hostcall compatibility-lane kill-switch"
            );
        } else {
            tracing::info!(
                event = "host_call.compat_kill_switch.global",
                enabled,
                "Disabled global hostcall compatibility-lane kill-switch"
            );
        }
    }

    /// Enable or disable per-extension hostcall compatibility-lane kill-switch.
    ///
    /// When enabled for `extension_id`, fast-lane-eligible hostcalls from that
    /// extension are routed through the compatibility lane.
    #[allow(clippy::significant_drop_tightening)]
    pub fn set_hostcall_compat_kill_switch_for_extension(&self, extension_id: &str, enabled: bool) {
        let extension_id = extension_id.trim();
        if extension_id.is_empty() {
            return;
        }

        let Ok(mut guard) = self.inner.lock() else {
            tracing::error!(
                event = "host_call.compat_kill_switch.extension.lock_poisoned",
                %extension_id,
                enabled,
                "Cannot set per-extension kill-switch: lock poisoned"
            );
            return;
        };
        if enabled {
            guard
                .hostcall_compat_kill_switch_extensions
                .insert(extension_id.to_string());
        } else {
            guard
                .hostcall_compat_kill_switch_extensions
                .remove(extension_id);
        }
        self.refresh_snapshot_with_guard_release(guard);

        if enabled {
            tracing::warn!(
                event = "host_call.compat_kill_switch.extension",
                extension_id = %extension_id,
                enabled,
                "Enabled per-extension hostcall compatibility-lane kill-switch"
            );
        } else {
            tracing::info!(
                event = "host_call.compat_kill_switch.extension",
                extension_id = %extension_id,
                enabled,
                "Disabled per-extension hostcall compatibility-lane kill-switch"
            );
        }
    }

    pub fn hostcall_compat_kill_switch_global(&self) -> bool {
        self.inner
            .lock()
            .is_ok_and(|guard| guard.hostcall_compat_kill_switch_global)
    }

    pub fn hostcall_compat_kill_switch_for_extension(&self, extension_id: &str) -> bool {
        self.inner.lock().is_ok_and(|guard| {
            guard
                .hostcall_compat_kill_switch_extensions
                .contains(extension_id)
        })
    }

    pub(super) fn hostcall_compat_kill_switch_reason(
        &self,
        extension_id: Option<&str>,
    ) -> Option<&'static str> {
        let guard = self.inner.lock().ok()?;
        let forced_global = guard.hostcall_compat_kill_switch_global;
        let forced_extension = extension_id
            .is_some_and(|id| guard.hostcall_compat_kill_switch_extensions.contains(id));
        let forced_budget = extension_id.is_some_and(|id| {
            guard.budget_controller_config.enabled
                && guard
                    .budget_fallback_states
                    .get(id)
                    .is_some_and(|state| state.in_fallback)
        });
        drop(guard);

        if forced_global {
            return Some("forced_compat_global_kill_switch");
        }
        if forced_extension {
            return Some("forced_compat_extension_kill_switch");
        }
        if forced_budget {
            return Some("forced_compat_budget_controller");
        }
        None
    }

    // ------------------------------------------------------------------
    // Hostcall Reactor Mesh (bd-3ar8v.4.20)
    // ------------------------------------------------------------------

    /// Enable the hostcall reactor mesh with the given configuration.
    ///
    /// Fast-lane opcodes will be routed through per-shard SPSC lanes
    /// for reduced cross-core contention.
    pub fn enable_hostcall_reactor(&self, config: HostcallReactorConfig) {
        let configured_shard_count = config.shard_count;
        let lane_capacity = config.lane_capacity;
        let reactor = HostcallReactorMesh::new(config);
        let shard_count = reactor.shard_count();
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if shard_count == 0 {
            guard.hostcall_reactor = None;
            drop(guard);
            tracing::warn!(
                event = "hostcall_reactor.invalid_config",
                configured_shard_count = configured_shard_count,
                lane_capacity = lane_capacity,
                "Invalid hostcall reactor config leaves reactor disabled"
            );
            return;
        }
        guard.hostcall_reactor = Some(reactor);
        drop(guard);
        tracing::info!(
            event = "hostcall_reactor.enabled",
            shard_count,
            "Hostcall reactor mesh enabled"
        );
    }

    /// Disable the hostcall reactor mesh.
    pub fn disable_hostcall_reactor(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.hostcall_reactor = None;
        drop(guard);
        tracing::info!(
            event = "hostcall_reactor.disabled",
            "Hostcall reactor mesh disabled"
        );
    }

    /// Check if the reactor mesh is enabled.
    #[must_use]
    pub fn hostcall_reactor_enabled(&self) -> bool {
        if !HostcallReactorMesh::any_active() {
            return false;
        }
        self.inner
            .lock()
            .is_ok_and(|guard| guard.hostcall_reactor.is_some())
    }

    /// Submit a fast-lane hostcall to the reactor mesh for shard-local dispatch.
    ///
    /// Returns `None` if the reactor is not enabled (caller should dispatch directly).
    /// Returns `Some(Ok(request))` on successful submission.
    /// Returns `Some(Err(backpressure))` if the target shard lane is full.
    pub(crate) fn reactor_submit(
        &self,
        call_id: String,
        opcode: CommonHostcallOpcode,
        params: Value,
    ) -> Option<std::result::Result<HostcallReactorRequest, HostcallReactorBackpressure>> {
        if !HostcallReactorMesh::any_active() {
            return None;
        }
        let mut guard = self.inner.lock().ok()?;
        let reactor = guard.hostcall_reactor.as_mut()?;
        let result = reactor.submit(call_id, opcode, params);
        drop(guard);
        Some(result)
    }

    /// Submit a fast-lane hostcall without allocating or locking when no reactor is active.
    ///
    /// Checks the process-wide RAII active counter first, and even when another
    /// manager has a reactor enabled, confirms `self.inner.hostcall_reactor.is_some()`
    /// before cloning `call_id` or stripping `"op"` from `params`.
    pub(crate) fn reactor_submit_lazy(
        &self,
        call_id: &str,
        opcode: CommonHostcallOpcode,
        params: &Value,
    ) -> Option<std::result::Result<HostcallReactorRequest, HostcallReactorBackpressure>> {
        if !HostcallReactorMesh::any_active() {
            return None;
        }
        let mut guard = self.inner.lock().ok()?;
        let reactor = guard.hostcall_reactor.as_mut()?;
        let result = reactor.submit(
            call_id.to_string(),
            opcode,
            params_without_key(params, "op"),
        );
        drop(guard);
        Some(result)
    }

    /// Record completion for a fast-lane hostcall that was dispatched directly.
    pub(crate) fn reactor_record_completion(&self, shard_id: usize, global_seq: u64) -> bool {
        if !HostcallReactorMesh::any_active() {
            return false;
        }
        self.inner
            .lock()
            .ok()
            .and_then(|mut guard| {
                guard
                    .hostcall_reactor
                    .as_mut()
                    .map(|r| r.record_completion(shard_id, global_seq))
            })
            .unwrap_or(false)
    }

    /// Re-enable the reactor with sizing derived from host parallelism and current telemetry.
    ///
    /// Returns the applied configuration, or `None` if no reactor is currently enabled.
    #[must_use]
    pub fn retune_hostcall_reactor_from_telemetry(&self) -> Option<HostcallReactorConfig> {
        let telemetry = self.reactor_telemetry()?;
        let config = HostcallReactorConfig::auto_sized_for(
            std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get),
            Some(&telemetry),
        );
        self.enable_hostcall_reactor(config.clone());
        Some(config)
    }

    /// Drain pending requests from a specific reactor shard.
    pub fn reactor_drain_shard(
        &self,
        shard_id: usize,
        budget: usize,
    ) -> Vec<HostcallReactorRequest> {
        if !HostcallReactorMesh::any_active() {
            return Vec::new();
        }
        self.inner
            .lock()
            .ok()
            .and_then(|mut guard| {
                guard
                    .hostcall_reactor
                    .as_mut()
                    .map(|r| r.drain_shard(shard_id, budget))
            })
            .unwrap_or_default()
    }

    /// Drain pending requests in deterministic global sequence order.
    pub fn reactor_drain_global(&self, budget: usize) -> Vec<HostcallReactorRequest> {
        if !HostcallReactorMesh::any_active() {
            return Vec::new();
        }
        self.inner
            .lock()
            .ok()
            .and_then(|mut guard| {
                guard
                    .hostcall_reactor
                    .as_mut()
                    .map(|r| r.drain_global_order(budget))
            })
            .unwrap_or_default()
    }

    /// Get reactor mesh telemetry snapshot.
    #[must_use]
    pub fn reactor_telemetry(&self) -> Option<HostcallReactorTelemetry> {
        if !HostcallReactorMesh::any_active() {
            return None;
        }
        self.inner.lock().ok().and_then(|guard| {
            guard
                .hostcall_reactor
                .as_ref()
                .map(HostcallReactorMesh::telemetry)
        })
    }

    // ------------------------------------------------------------------
    // SEC-5.2: Kill-switch and trust onboarding
    // ------------------------------------------------------------------

    /// Activate the kill-switch for an extension.
    ///
    /// Immediately sets the extension's trust state to `Killed` and
    /// quarantines it in the runtime risk controller so all future
    /// hostcalls are rejected.  Emits a Critical security alert and
    /// records an audit entry.
    pub fn kill_switch(
        &self,
        extension_id: &str,
        reason: &str,
        operator: &str,
    ) -> KillSwitchResult {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous = guard
            .trust_states
            .get(extension_id)
            .copied()
            .unwrap_or(ExtensionTrustState::Pending);

        if previous == ExtensionTrustState::Killed {
            return KillSwitchResult {
                success: false,
                previous_state: previous,
                new_state: ExtensionTrustState::Killed,
                message: format!("Extension `{extension_id}` is already killed"),
            };
        }

        // Set trust state.
        guard
            .trust_states
            .insert(extension_id.to_string(), ExtensionTrustState::Killed);

        // Quarantine in runtime risk controller.
        let risk_state = guard
            .runtime_risk_states
            .entry(extension_id.to_string())
            .or_default();
        risk_state.quarantined = true;

        // Record audit entry.
        let entry = KillSwitchAuditEntry {
            ts_ms: runtime_risk_now_ms(),
            extension_id: extension_id.to_string(),
            activated: true,
            reason: reason.to_string(),
            operator: operator.to_string(),
            previous_state: previous,
            new_state: ExtensionTrustState::Killed,
        };
        guard.kill_switch_audit.push_back(entry);
        while guard.kill_switch_audit.len() > guard.runtime_risk_config.ledger_limit {
            let _ = guard.kill_switch_audit.pop_front();
        }

        // Emit security alert.
        guard.security_alert_seq += 1;
        let seq = guard.security_alert_seq;
        let mut alert = SecurityAlert::from_quarantine(extension_id, reason, 1.0);
        alert.sequence_id = seq;
        alert.summary =
            format!("Kill-switch activated for `{extension_id}` by {operator}: {reason}");
        alert.policy_source = "kill_switch".to_string();
        guard.security_alerts.push_back(alert);
        while guard.security_alerts.len() > guard.runtime_risk_config.ledger_limit {
            let _ = guard.security_alerts.pop_front();
        }

        drop(guard);

        tracing::error!(
            extension_id = %extension_id,
            operator = %operator,
            reason = %reason,
            "KILL-SWITCH activated"
        );

        KillSwitchResult {
            success: true,
            previous_state: previous,
            new_state: ExtensionTrustState::Killed,
            message: format!("Kill-switch activated for `{extension_id}`"),
        }
    }

    /// Lift the kill-switch for an extension.
    ///
    /// Requires explicit acknowledgment.  Moves the trust state back to
    /// `Acknowledged` and clears the quarantine flag.  Records an audit
    /// entry and emits an Info-level security alert.
    pub fn lift_kill_switch(
        &self,
        extension_id: &str,
        reason: &str,
        operator: &str,
    ) -> KillSwitchResult {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous = guard
            .trust_states
            .get(extension_id)
            .copied()
            .unwrap_or(ExtensionTrustState::Pending);

        if previous != ExtensionTrustState::Killed {
            return KillSwitchResult {
                success: false,
                previous_state: previous,
                new_state: previous,
                message: format!("Extension `{extension_id}` is not killed (state: {previous})"),
            };
        }

        // Restore trust state.
        guard
            .trust_states
            .insert(extension_id.to_string(), ExtensionTrustState::Acknowledged);

        // Clear quarantine in runtime risk controller.
        if let Some(risk_state) = guard.runtime_risk_states.get_mut(extension_id) {
            risk_state.quarantined = false;
            risk_state.consecutive_unsafe = 0;
        }

        // Record audit entry.
        let entry = KillSwitchAuditEntry {
            ts_ms: runtime_risk_now_ms(),
            extension_id: extension_id.to_string(),
            activated: false,
            reason: reason.to_string(),
            operator: operator.to_string(),
            previous_state: ExtensionTrustState::Killed,
            new_state: ExtensionTrustState::Acknowledged,
        };
        guard.kill_switch_audit.push_back(entry);
        while guard.kill_switch_audit.len() > guard.runtime_risk_config.ledger_limit {
            let _ = guard.kill_switch_audit.pop_front();
        }

        // Emit info alert.
        guard.security_alert_seq += 1;
        let seq = guard.security_alert_seq;
        guard.security_alerts.push_back(SecurityAlert {
            schema: SECURITY_ALERT_SCHEMA_VERSION.to_string(),
            ts_ms: runtime_risk_now_ms(),
            sequence_id: seq,
            extension_id: extension_id.to_string(),
            category: SecurityAlertCategory::Quarantine,
            severity: SecurityAlertSeverity::Info,
            capability: String::new(),
            method: String::new(),
            reason_codes: vec!["kill_switch_lifted".to_string()],
            summary: format!("Kill-switch lifted for `{extension_id}` by {operator}: {reason}"),
            policy_source: "kill_switch".to_string(),
            action: SecurityAlertAction::Allow,
            remediation: String::new(),
            risk_score: 0.0,
            risk_state: None,
            context_hash: String::new(),
        });
        while guard.security_alerts.len() > guard.runtime_risk_config.ledger_limit {
            let _ = guard.security_alerts.pop_front();
        }

        drop(guard);

        tracing::info!(
            extension_id = %extension_id,
            operator = %operator,
            reason = %reason,
            "Kill-switch lifted"
        );

        KillSwitchResult {
            success: true,
            previous_state: ExtensionTrustState::Killed,
            new_state: ExtensionTrustState::Acknowledged,
            message: format!("Kill-switch lifted for `{extension_id}`"),
        }
    }

    /// Check whether an extension is currently killed.
    pub fn is_killed(&self, extension_id: &str) -> bool {
        self.inner.lock().is_ok_and(|guard| {
            guard
                .trust_states
                .get(extension_id)
                .copied()
                .unwrap_or(ExtensionTrustState::Pending)
                == ExtensionTrustState::Killed
        })
    }

    /// Get the trust state for an extension.
    pub fn trust_state(&self, extension_id: &str) -> ExtensionTrustState {
        self.inner
            .lock()
            .ok()
            .and_then(|guard| guard.trust_states.get(extension_id).copied())
            .unwrap_or(ExtensionTrustState::Pending)
    }

    /// Record a trust onboarding decision.
    ///
    /// If `accepted` is `true`, the extension moves to `Acknowledged`.
    /// If `accepted` is `false`, the extension is killed (rejected).
    pub fn record_trust_onboarding(
        &self,
        extension_id: &str,
        risk_level: &str,
        accepted: bool,
        operator: &str,
    ) -> ExtensionTrustState {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let resulting_state = if accepted {
            ExtensionTrustState::Acknowledged
        } else {
            ExtensionTrustState::Killed
        };

        guard
            .trust_states
            .insert(extension_id.to_string(), resulting_state);

        // If rejected, also quarantine.
        if !accepted {
            let risk_state = guard
                .runtime_risk_states
                .entry(extension_id.to_string())
                .or_default();
            risk_state.quarantined = true;
        }

        let decision = TrustOnboardingDecision {
            ts_ms: runtime_risk_now_ms(),
            extension_id: extension_id.to_string(),
            acknowledged_risk_level: risk_level.to_string(),
            accepted,
            operator: operator.to_string(),
            resulting_state,
        };
        guard.trust_onboarding_log.push_back(decision);
        while guard.trust_onboarding_log.len() > guard.runtime_risk_config.ledger_limit {
            let _ = guard.trust_onboarding_log.pop_front();
        }

        drop(guard);

        if accepted {
            tracing::info!(
                extension_id = %extension_id,
                risk_level = %risk_level,
                operator = %operator,
                "Trust onboarding: extension accepted"
            );
        } else {
            tracing::warn!(
                extension_id = %extension_id,
                risk_level = %risk_level,
                operator = %operator,
                "Trust onboarding: extension rejected"
            );
        }

        resulting_state
    }

    /// Promote an extension to `Trusted` state.
    ///
    /// Only extensions currently in `Acknowledged` state can be promoted.
    pub fn promote_trust(&self, extension_id: &str) -> ExtensionTrustState {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let current = guard
            .trust_states
            .get(extension_id)
            .copied()
            .unwrap_or(ExtensionTrustState::Pending);
        if current == ExtensionTrustState::Acknowledged {
            guard
                .trust_states
                .insert(extension_id.to_string(), ExtensionTrustState::Trusted);
            ExtensionTrustState::Trusted
        } else {
            current
        }
    }

    /// Return the kill-switch audit trail.
    pub fn kill_switch_audit_log(&self) -> Vec<KillSwitchAuditEntry> {
        self.inner
            .lock()
            .ok()
            .map(|guard| guard.kill_switch_audit.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Return the trust onboarding decision log.
    pub fn trust_onboarding_decisions(&self) -> Vec<TrustOnboardingDecision> {
        self.inner
            .lock()
            .ok()
            .map(|guard| guard.trust_onboarding_log.iter().cloned().collect())
            .unwrap_or_default()
    }

    // ------------------------------------------------------------------
    // SEC-5.3: Incident Evidence Bundle export
    // ------------------------------------------------------------------
    /// Export a complete incident evidence bundle combining all security
    /// artifacts with optional filtering and redaction.
    ///
    /// Delegates to [`build_incident_evidence_bundle`] after collecting
    /// all sub-artifacts from the manager.
    pub fn export_incident_bundle(
        &self,
        filter: &IncidentBundleFilter,
        redaction: &IncidentBundleRedactionPolicy,
    ) -> IncidentEvidenceBundle {
        let risk_ledger = self.runtime_risk_ledger_artifact();
        let exec_mediation = self.exec_mediation_artifact();
        let secret_broker = self.secret_broker_artifact();
        let hostcall_telemetry = self.runtime_hostcall_telemetry_artifact();
        let security_alerts = self.security_alert_artifact();
        let quota_breaches = self.drain_quota_breach_events();
        let now_ms = runtime_risk_now_ms();

        build_incident_evidence_bundle(
            &risk_ledger,
            &security_alerts,
            &hostcall_telemetry,
            &exec_mediation,
            &secret_broker,
            &quota_breaches,
            filter,
            redaction,
            now_ms,
        )
    }

    /// Shut down the extension runtime with a cleanup budget.
    ///
    /// Sends a graceful shutdown to the configured extension runtime thread and waits up to
    /// `budget` for it to exit.  Returns `true` if the runtime exited
    /// within the budget and no replacement remained at completion.
    pub async fn shutdown(&self, budget: Duration) -> bool {
        self.shutdown_runtime(self.runtime(), budget).await
    }

    /// Stop a captured runtime, preserving a replacement installed while
    /// shutdown hooks or actor cleanup were running.
    pub(super) async fn shutdown_runtime(
        &self,
        runtime: Option<ExtensionRuntimeHandle>,
        budget: Duration,
    ) -> bool {
        if let Some(runtime) = runtime {
            if !runtime.shutdown(budget).await {
                // An unconfirmed exit must stay observable and retryable.
                return false;
            }
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard
                .runtime
                .as_ref()
                .is_some_and(|current| current.same_runtime(&runtime))
            {
                guard.runtime = None;
            }
            // Confirming the old actor cannot certify a live replacement.
            guard.runtime.is_none()
        } else {
            self.runtime().is_none()
        }
    }

    pub fn set_ui_sender(&self, sender: mpsc::Sender<ExtensionUiRequest>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.ui_sender = Some(sender);
        self.refresh_snapshot_with_guard_release(guard);
    }

    /// Terminally detach the channel UI and cancel every response-bearing
    /// request admitted through it. Admission and detachment share the manager
    /// mutex, so a request is either published with a reachable pending sender
    /// or rejected after closure; it cannot insert behind this drain.
    pub fn close_ui_sender_and_cancel_pending(&self) -> usize {
        let pending = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.ui_sender = None;
            let pending = std::mem::take(&mut guard.pending_ui);
            self.refresh_snapshot_with_guard_release(guard);
            pending
        };
        let count = pending.len();
        let cx = Cx::for_request();
        for (id, pending) in pending {
            let _ = pending.sender.send(
                &cx,
                ExtensionUiResponse {
                    id,
                    value: None,
                    cancelled: true,
                },
            );
        }
        count
    }

    /// Install a direct UI handler bridge (SDK embedders).
    ///
    /// The handler is consulted by [`Self::request_ui`] before any channel
    /// sender installed via [`Self::set_ui_sender`]. When neither is
    /// configured, `request_ui` keeps its fail-closed error behavior.
    pub fn set_ui_handler(
        &self,
        handler: Arc<dyn crate::extension_dispatcher::ExtensionUiHandler>,
    ) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.ui_handler = Some(handler);
        self.refresh_snapshot_with_guard_release(guard);
    }

    /// Remove any direct UI handler bridge.
    pub fn clear_ui_handler(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.ui_handler = None;
        self.refresh_snapshot_with_guard_release(guard);
    }

    /// Control whether policy prompt decisions are persisted to disk.
    ///
    /// `true` (the default) keeps the existing behavior: decisions are
    /// written to the permission store and survive across sessions. `false`
    /// scopes decisions to this session's in-memory cache only. A
    /// per-decision `persist` override supplied through
    /// [`Self::cache_policy_prompt_decision_scoped`] takes precedence.
    pub fn set_policy_prompt_persistence(&self, persist: bool) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.session_scoped_prompt_decisions = !persist;
    }

    /// Whether policy prompt decisions currently default to disk persistence.
    pub fn policy_prompt_persistence(&self) -> bool {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        !guard.session_scoped_prompt_decisions
    }

    pub fn set_runtime(&self, mut runtime: ExtensionRuntimeHandle) {
        if let ExtensionRuntimeHandle::Js(js) = &mut runtime
            && let (Some(manager_owner), Some(handle_owner)) = (
                self.runtime_owner_lifetime.as_ref(),
                js.runtime_owner_lifetime.as_ref(),
            )
            && Arc::ptr_eq(manager_owner, handle_owner)
        {
            // This manager already owns the actor. Its internal handle must
            // not create a second lifetime reachable from a pending hostcall.
            // A handle belonging to another manager remains an external owner.
            js.runtime_owner_lifetime = None;
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.runtime = Some(runtime);
        drop(guard);
    }

    pub fn set_js_runtime(&self, runtime: JsExtensionRuntimeHandle) {
        self.set_runtime(ExtensionRuntimeHandle::Js(runtime));
    }

    pub fn set_native_runtime(&self, runtime: NativeRustExtensionRuntimeHandle) {
        self.set_runtime(ExtensionRuntimeHandle::NativeRust(runtime));
    }

    pub fn set_cwd(&self, cwd: String) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.cwd.as_deref() != Some(cwd.as_str()) {
            guard.project_trusted = false;
        }
        guard.cwd = Some(cwd);
        guard.ctx_generation = guard.ctx_generation.wrapping_add(1);
        self.refresh_snapshot_with_guard_release(guard);
    }

    /// Update the project admission observed by subsequent extension hooks.
    pub fn set_project_trusted(&self, trusted: bool) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.project_trusted = trusted && guard.cwd.is_some();
        guard.ctx_generation = guard.ctx_generation.wrapping_add(1);
        self.refresh_snapshot_with_guard_release(guard);
    }

    pub fn set_model_registry_values(&self, values: HashMap<String, String>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.model_registry_values = values;
        guard.ctx_generation = guard.ctx_generation.wrapping_add(1);
        self.refresh_snapshot_with_guard_release(guard);
    }

    pub(crate) fn handle(&self) -> ExtensionManagerHandle {
        ExtensionManagerHandle::new(self)
    }

    pub fn set_host_actions(&self, actions: Arc<dyn ExtensionHostActions>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.host_actions = Some(actions);
    }

    pub fn runtime(&self) -> Option<ExtensionRuntimeHandle> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut runtime = guard.runtime.clone();
        if let Some(ExtensionRuntimeHandle::Js(js)) = &mut runtime
            && js.runtime_owner_lifetime.is_none()
        {
            // Application callers can retain the handle after dropping the
            // manager. Actor-internal manager views carry no lifetime to add.
            js.runtime_owner_lifetime = self.runtime_owner_lifetime.clone();
        }
        runtime
    }

    /// Runtime view for wrappers mounted into the actor's own shared registry.
    /// The application manager already owns a same-owner actor; attaching a
    /// public lifetime here would form actor -> registry -> wrapper -> actor.
    /// `set_runtime` retains foreign-owner handles deliberately, so preserve
    /// their stored ownership rather than stripping every handle's lifetime.
    pub(crate) fn runtime_for_tools(&self) -> Option<ExtensionRuntimeHandle> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .runtime
            .clone()
    }

    pub fn js_runtime(&self) -> Option<JsExtensionRuntimeHandle> {
        match self.runtime() {
            Some(ExtensionRuntimeHandle::Js(runtime)) => Some(runtime),
            _ => None,
        }
    }

    pub fn native_runtime(&self) -> Option<NativeRustExtensionRuntimeHandle> {
        match self.runtime() {
            Some(ExtensionRuntimeHandle::NativeRust(runtime)) => Some(runtime),
            _ => None,
        }
    }

    pub(super) fn host_actions(&self) -> Option<Arc<dyn ExtensionHostActions>> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.host_actions.clone()
    }

    #[allow(clippy::significant_drop_tightening)]
    pub fn cached_policy_prompt_decision(
        &self,
        extension_id: &str,
        capability: &str,
    ) -> Option<bool> {
        let (decision, inherited, extension_version) = {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let decision = guard
                .policy_prompt_cache
                .get(extension_id)
                .and_then(|by_cap| by_cap.get(capability))
                .cloned();
            let inherited = package_extension_policy_alias(extension_id)
                .and_then(|alias| guard.policy_prompt_cache.get(alias))
                .and_then(|by_cap| by_cap.get(capability))
                .filter(|decision| !decision.allow)
                .cloned();
            let extension_version = guard.extension_versions.get(extension_id).cloned();
            drop(guard);
            (decision, inherited, extension_version)
        };
        let applies = |decision: &PersistedDecision| {
            decision.version_range.as_ref().is_none_or(|range| {
                extension_version
                    .as_ref()
                    .is_some_and(|version| check_version_constraint(version, range))
            })
        };
        // A saved filename denial remains restrictive for both newly named
        // packages, while a saved filename allow never crosses that boundary.
        // Version-scoped decisions retain their original applicability rules.
        if inherited.as_ref().is_some_and(applies) {
            return Some(false);
        }
        decision.filter(applies).map(|decision| decision.allow)
    }

    /// Cache using the manager's default persistence scope.
    ///
    /// The in-memory fallback is installed before a durable write is attempted;
    /// an error means the requested persistent scope was not achieved.
    pub fn cache_policy_prompt_decision(
        &self,
        extension_id: &str,
        capability: &str,
        allow: bool,
    ) -> Result<()> {
        self.cache_policy_prompt_decision_scoped(extension_id, capability, allow, None)
    }

    /// Cache a policy prompt decision with explicit persistence scope.
    ///
    /// The decision is always cached in memory for the current session.
    /// `persist` controls whether it is also written to the permission store:
    /// `None` defers to the manager-level default (see
    /// [`Self::set_policy_prompt_persistence`], persistent unless changed),
    /// `Some(true)` forces a durable record, and `Some(false)` keeps the
    /// decision session-scoped. If a requested durable write fails, the
    /// session cache remains installed and the error reports that downgrade.
    // Guard scope is deliberate; tightening drops would change lock-hold semantics.
    #[allow(clippy::significant_drop_tightening)]
    pub fn cache_policy_prompt_decision_scoped(
        &self,
        extension_id: &str,
        capability: &str,
        allow: bool,
        persist: Option<bool>,
    ) -> Result<()> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let version_range = guard
            .extension_versions
            .get(extension_id)
            .map(|version| format!("^{version}"));

        let decision = PersistedDecision {
            capability: capability.to_string(),
            allow,
            decided_at: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
            expires_at: None,
            version_range: version_range.clone(),
        };

        guard
            .policy_prompt_cache
            .entry(extension_id.to_string())
            .or_default()
            .insert(capability.to_string(), decision);

        // Persist to disk so the decision survives across sessions, unless
        // the decision (or the manager) is scoped to this session only.
        let persist_effective = persist.unwrap_or(!guard.session_scoped_prompt_decisions);
        if !persist_effective {
            return Ok(());
        }
        let store = guard.permission_store.as_mut().ok_or_else(|| {
            Error::extension("Permission store unavailable for persistent capability decision")
        })?;
        let result = if let Some(range) = version_range {
            store.record_with_version(extension_id, capability, allow, &range)
        } else {
            store.record(extension_id, capability, allow)
        };
        result.map_err(|error| {
            Error::extension(format!(
                "Failed to persist permission decision for {extension_id}/{capability}: {error}"
            ))
        })
    }

    /// Revoke all persisted permission decisions for an extension.
    pub fn revoke_extension_permissions(&self, extension_id: &str) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.policy_prompt_cache.remove(extension_id);
        if let Some(ref mut store) = guard.permission_store
            && let Err(e) = store.revoke_extension(extension_id)
        {
            tracing::warn!("Failed to revoke extension permissions: {e}");
        }
    }

    /// Reset all persisted permission decisions.
    pub fn reset_all_permissions(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.policy_prompt_cache.clear();
        if let Some(ref mut store) = guard.permission_store
            && let Err(e) = store.reset()
        {
            tracing::warn!("Failed to reset all permissions: {e}");
        }
    }

    /// List all persisted permission decisions.
    pub fn list_permissions(&self) -> HashMap<String, HashMap<String, PersistedDecision>> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.policy_prompt_cache.clone()
    }

    /// Lock-free: reads from the RCU snapshot.
    pub fn active_tools(&self) -> Option<Vec<String>> {
        self.read_snapshot().active_tools.clone()
    }

    fn extension_roots(&self) -> Vec<PathBuf> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.extension_roots.clone()
    }

    fn resolve_resource_paths(
        cwd: &Path,
        roots: &[PathBuf],
        raw_paths: Vec<String>,
    ) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();

        for raw in raw_paths {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }

            let candidate = PathBuf::from(trimmed);
            let resolved = if candidate.is_absolute() {
                candidate
            } else {
                let mut resolved = None;
                for root in roots {
                    let joined = root.join(&candidate);
                    if joined.exists() {
                        resolved = Some(joined);
                        break;
                    }
                }
                resolved.unwrap_or_else(|| cwd.join(&candidate))
            };

            let key = safe_canonicalize(&resolved);
            if seen.insert(key) {
                out.push(resolved);
            }
        }

        out
    }

    #[allow(clippy::significant_drop_tightening, clippy::too_many_lines)]
    pub async fn load_js_extensions(&self, specs: Vec<JsExtensionLoadSpec>) -> Result<()> {
        box_send_future(async move {
            let runtime = self
                .runtime()
                .ok_or_else(|| Error::extension("Extension runtime not configured"))?;

            let entry_paths = specs
                .iter()
                .map(|spec| spec.entry_path.clone())
                .collect::<Vec<_>>();
            let extension_roots = collect_extension_roots_from_paths(&entry_paths);

            let compat_hints_by_extension = if runtime.compat_scan_mode() {
                Some(build_compat_registration_hints(&specs))
            } else {
                None
            };

            let provider_generation = Uuid::new_v4();
            let snapshots = runtime
                .load_js_extensions_snapshots(specs, provider_generation)
                .await?;

            let mut payloads = Vec::new();
            let mut extension_ids = Vec::new();
            let mut extension_versions = HashMap::new();
            let mut active_tools: Option<Vec<String>> = None;
            let mut all_providers = Vec::new();
            let mut all_mcp_servers = Vec::new();
            let mut all_flags = Vec::new();
            for snapshot in snapshots {
                let JsExtensionSnapshot {
                    id,
                    name,
                    version,
                    api_version,
                    mut tools,
                    tool_revisions: _,
                    mut slash_commands,
                    providers,
                    mcp_servers,
                    shortcuts,
                    message_renderers: _,
                    flags,
                    event_hooks,
                    active_tools: ext_active_tools,
                } = snapshot;
                if let Some(hints_by_extension) = compat_hints_by_extension.as_ref()
                    && let Some(hints) = hints_by_extension.get(&id)
                {
                    apply_compat_registration_hints(
                        &id,
                        if name.is_empty() { &id } else { &name },
                        &mut tools,
                        &mut slash_commands,
                        hints,
                    );
                }
                all_providers.extend(providers.into_iter().map(|mut provider| {
                    if let Some(obj) = provider.as_object_mut() {
                        obj.insert("extension_id".to_string(), Value::String(id.clone()));
                    }
                    provider
                }));
                all_mcp_servers.extend(mcp_servers.into_iter().map(|mut server| {
                    // The owning id is part of the MCP trust identity, so it is
                    // always stamped from the snapshot and never taken from the
                    // spec: a descriptor claiming another extension's id would
                    // otherwise inherit that extension's acknowledgement.
                    if let Some(obj) = server.as_object_mut() {
                        obj.insert("extension_id".to_string(), Value::String(id.clone()));
                    }
                    server
                }));
                let extension_name = if name.is_empty() {
                    id.clone()
                } else {
                    name.clone()
                };
                Self::record_extension_version(
                    &mut extension_versions,
                    &id,
                    &extension_name,
                    &version,
                );
                all_flags.extend(flags.iter().cloned().map(|mut flag| {
                    if let Some(obj) = flag.as_object_mut() {
                        obj.entry("extension_id".to_string())
                            .or_insert_with(|| Value::String(id.clone()));
                    }
                    flag
                }));
                if let Some(list) = ext_active_tools {
                    active_tools = Some(list);
                }
                extension_ids.push(id);
                payloads.push(RegisterPayload {
                    name: extension_name,
                    version,
                    api_version: if api_version.is_empty() {
                        PROTOCOL_VERSION.to_string()
                    } else {
                        api_version
                    },
                    capabilities: Vec::new(),
                    capability_manifest: None,
                    tools,
                    slash_commands,
                    shortcuts,
                    flags,
                    event_hooks,
                });
            }

            Self::validate_extension_identity_table(&payloads, &extension_ids, "QuickJS load")?;
            {
                let mut guard = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if guard.js_provider_generation != Some(provider_generation)
                    || !matches!((&guard.runtime, &runtime),
                        (Some(ExtensionRuntimeHandle::Js(current)), ExtensionRuntimeHandle::Js(loaded))
                            if Weak::ptr_eq(&current.actor_lifecycle, &loaded.actor_lifecycle)
                                && loaded.actor_lifecycle.upgrade().is_some_and(|actor| !actor.is_stopped()))
                {
                    return Err(Error::extension(
                        "JS extension load was superseded before catalog installation",
                    ));
                }
                guard.extensions = payloads;
                guard.extension_ids = extension_ids;
                guard.extension_roots = extension_roots;
                guard.extension_versions = extension_versions;
                guard.active_tools = active_tools;
                guard.providers = all_providers;
                guard.provider_revision = guard.provider_revision.wrapping_add(1);
                guard.js_provider_catalog_ready = true;
                guard.mcp_servers = all_mcp_servers;
                guard.flags = all_flags;
                // Rebuild hook_bitmap from the freshly-loaded extensions so that
                // dispatch_tool_result / dispatch_event can find registered hooks.
                guard.hook_bitmap.clear();
                let hooks: Vec<String> = guard
                    .extensions
                    .iter()
                    .flat_map(|ext| ext.event_hooks.iter().cloned())
                    .collect();
                for hook in hooks {
                    guard.hook_bitmap.insert(hook);
                }
                let active_extension_ids = guard
                    .extension_versions
                    .keys()
                    .cloned()
                    .collect::<HashSet<_>>();
                guard
                    .runtime_risk_states
                    .retain(|ext_id, _| active_extension_ids.contains(ext_id));
                self.refresh_snapshot_with_guard_release(guard);
            }
            // Release the accepted generation's queued background work and
            // reconcile its provider snapshot before the load is reported ready.
            runtime.pump_once().await?;
            Ok(())
        })
        .await
    }

    #[allow(clippy::significant_drop_tightening, clippy::too_many_lines)]
    pub async fn load_native_extensions(
        &self,
        specs: Vec<NativeRustExtensionLoadSpec>,
    ) -> Result<()> {
        let runtime = self
            .runtime()
            .ok_or_else(|| Error::extension("Extension runtime not configured"))?;

        let entry_paths = specs
            .iter()
            .map(|spec| spec.entry_path.clone())
            .collect::<Vec<_>>();
        let extension_roots = collect_extension_roots_from_paths(&entry_paths);

        let snapshots = runtime.load_native_extensions_snapshots(specs).await?;
        let mut payloads = Vec::new();
        let mut extension_ids = Vec::new();
        let mut extension_versions = HashMap::new();
        let mut active_tools: Option<Vec<String>> = None;
        let mut all_providers = Vec::new();
        let mut all_mcp_servers = Vec::new();
        let mut all_flags = Vec::new();

        for snapshot in snapshots {
            let JsExtensionSnapshot {
                id,
                name,
                version,
                api_version,
                tools,
                tool_revisions: _,
                slash_commands,
                providers,
                mcp_servers,
                shortcuts,
                message_renderers: _,
                flags,
                event_hooks,
                active_tools: ext_active_tools,
            } = snapshot;
            all_providers.extend(providers.into_iter().map(|mut provider| {
                if let Some(obj) = provider.as_object_mut() {
                    obj.insert("extension_id".to_string(), Value::String(id.clone()));
                }
                provider
            }));
            all_mcp_servers.extend(mcp_servers.into_iter().map(|mut server| {
                // The owning id is part of the MCP trust identity, so it is
                // always stamped from the snapshot and never taken from the
                // spec: a descriptor claiming another extension's id would
                // otherwise inherit that extension's acknowledgement.
                if let Some(obj) = server.as_object_mut() {
                    obj.insert("extension_id".to_string(), Value::String(id.clone()));
                }
                server
            }));
            let extension_name = if name.is_empty() {
                id.clone()
            } else {
                name.clone()
            };
            Self::record_extension_version(&mut extension_versions, &id, &extension_name, &version);
            all_flags.extend(flags.iter().cloned().map(|mut flag| {
                if let Some(obj) = flag.as_object_mut() {
                    obj.entry("extension_id".to_string())
                        .or_insert_with(|| Value::String(id.clone()));
                }
                flag
            }));
            if let Some(list) = ext_active_tools {
                active_tools = Some(list);
            }

            extension_ids.push(id);
            payloads.push(RegisterPayload {
                name: extension_name,
                version,
                api_version: if api_version.is_empty() {
                    PROTOCOL_VERSION.to_string()
                } else {
                    api_version
                },
                capabilities: Vec::new(),
                capability_manifest: None,
                tools,
                slash_commands,
                shortcuts,
                flags,
                event_hooks,
            });
        }

        Self::validate_extension_identity_table(&payloads, &extension_ids, "native-rust load")?;
        {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.extensions = payloads;
            guard.extension_ids = extension_ids;
            guard.extension_roots = extension_roots;
            guard.extension_versions = extension_versions;
            guard.active_tools = active_tools;
            guard.providers = all_providers;
            guard.provider_revision = guard.provider_revision.wrapping_add(1);
            guard.js_provider_generation = None;
            guard.js_provider_catalog_ready = false;
            guard.mcp_servers = all_mcp_servers;
            guard.flags = all_flags;
            guard.hook_bitmap.clear();
            let hooks: Vec<String> = guard
                .extensions
                .iter()
                .flat_map(|ext| ext.event_hooks.iter().cloned())
                .collect();
            for hook in hooks {
                guard.hook_bitmap.insert(hook);
            }
            let active_extension_ids = guard
                .extension_versions
                .keys()
                .cloned()
                .collect::<HashSet<_>>();
            guard
                .runtime_risk_states
                .retain(|ext_id, _| active_extension_ids.contains(ext_id));
            self.refresh_snapshot_with_guard_release(guard);
        }
        Ok(())
    }

    #[cfg(feature = "wasm-host")]
    pub async fn load_wasm_extensions(
        &self,
        host: &WasmExtensionHost,
        specs: Vec<WasmExtensionLoadSpec>,
        tools: crate::tools::SharedToolRegistry,
    ) -> Result<()> {
        box_send_future(async move {
            let entry_paths = specs
                .iter()
                .map(|spec| spec.entry_path.clone())
                .collect::<Vec<_>>();
            let extension_roots = collect_extension_roots_from_paths(&entry_paths);

            let mut wasm_handles = Vec::new();
            let mut registrations = Vec::new();
            let mut registration_ids = Vec::new();

            for spec in specs {
                let extension_id = spec.manifest.extension_id.clone();
                let extension = host.load_from_path(&spec.entry_path)?;
                let mut instance = host
                    .instantiate_with(
                        &extension,
                        tools.clone(),
                        Some(self.handle()),
                        &extension_id,
                    )
                    .await?;

                let registration_json = instance.init(&spec.manifest_json).await?;
                let mut registration: RegisterPayload = serde_json::from_str(&registration_json)
                    .map_err(|err| {
                        Error::extension(format!(
                            "WASM init returned invalid registration payload: {err}"
                        ))
                    })?;
                if registration.capability_manifest.is_none() {
                    registration
                        .capability_manifest
                        .clone_from(&spec.manifest.capability_manifest);
                }
                validate_register(&registration)?;

                wasm_handles.push(WasmExtensionHandle::new(instance, registration.clone()));
                registrations.push(registration);
                registration_ids.push(extension_id);
            }

            Self::validate_extension_identity_table(
                &registrations,
                &registration_ids,
                "WASM load",
            )?;
            {
                let mut guard = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                Self::validate_extension_identity_table(
                    &guard.extensions,
                    &guard.extension_ids,
                    "existing manager state",
                )?;
                if registration_ids
                    .iter()
                    .any(|extension_id| guard.extension_ids.contains(extension_id))
                {
                    return Err(Error::extension(
                        "WASM load would duplicate an authoritative extension id",
                    ));
                }
                if !extension_roots.is_empty() {
                    let mut seen = HashSet::new();
                    for root in &guard.extension_roots {
                        seen.insert(safe_canonicalize(root));
                    }
                    for root in extension_roots {
                        let key = safe_canonicalize(&root);
                        if seen.insert(key) {
                            guard.extension_roots.push(root);
                        }
                    }
                }
                for (registration, extension_id) in registrations.iter().zip(&registration_ids) {
                    Self::record_extension_version(
                        &mut guard.extension_versions,
                        extension_id,
                        &registration.name,
                        &registration.version,
                    );
                    for hook in &registration.event_hooks {
                        guard.hook_bitmap.insert(hook.clone());
                    }
                }
                guard.extensions.extend(registrations);
                guard.extension_ids.extend(registration_ids);
                guard.wasm_extensions.extend(wasm_handles);
                self.refresh_snapshot_with_guard_release(guard);
            }
            Ok(())
        })
        .await
    }

    #[cfg(feature = "wasm-host")]
    pub fn wasm_extensions(&self) -> Vec<WasmExtensionHandle> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.wasm_extensions.clone()
    }

    #[allow(clippy::significant_drop_tightening)]
    pub(crate) fn set_session_action_origin_source(&self, source: SessionActionOriginSource) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.session_action_origin_source = Some(source);
    }

    #[allow(clippy::significant_drop_tightening)]
    pub fn set_session(&self, session: Arc<dyn ExtensionSession>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.session = Some(session);
        guard.ctx_generation = guard.ctx_generation.wrapping_add(1);
        self.refresh_snapshot_with_guard_release(guard);
    }

    /// Lock-free: reads from the RCU snapshot.
    pub fn session_handle(&self) -> Option<Arc<dyn ExtensionSession>> {
        self.read_snapshot().session.clone()
    }

    #[allow(clippy::significant_drop_tightening)]
    pub fn set_active_tools(&self, tools: Vec<String>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.active_tools = Some(tools);
        guard.ctx_generation = guard.ctx_generation.wrapping_add(1);
        self.refresh_snapshot_with_guard_release(guard);
    }

    /// Lock-free: reads from the RCU snapshot.
    pub fn current_model(&self) -> (Option<String>, Option<String>) {
        let snap = self.read_snapshot();
        (snap.current_provider.clone(), snap.current_model_id.clone())
    }

    #[allow(clippy::significant_drop_tightening)]
    pub fn set_current_model(&self, provider: Option<String>, model_id: Option<String>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.current_provider == provider && guard.current_model_id == model_id {
            return;
        }
        guard.current_provider = provider;
        guard.current_model_id = model_id;
        guard.ctx_generation = guard.ctx_generation.wrapping_add(1);
        self.refresh_snapshot_with_guard_release(guard);
    }

    /// Lock-free: reads from the RCU snapshot.
    pub fn current_thinking_level(&self) -> Option<String> {
        self.read_snapshot().current_thinking_level.clone()
    }

    pub fn set_current_thinking_level(&self, level: Option<String>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.current_thinking_level == level {
            return;
        }
        guard.current_thinking_level = level;
        guard.ctx_generation = guard.ctx_generation.wrapping_add(1);
        self.refresh_snapshot_with_guard_release(guard);
    }

    /// Publish the whitelisted model catalog consumed by
    /// `ctx.modelRegistry.find()` in the JS bridge (gh #167).
    ///
    /// The caller must serialize entries through a credential-free projection
    /// (see `pi_ai_model_entry_value` in `agent.rs`); this setter stores the
    /// values verbatim and bumps the ctx generation so cached payloads are
    /// rebuilt with the new catalog.
    pub fn set_extension_models(&self, models: Vec<Value>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *guard.extension_models == models {
            return;
        }
        guard.extension_models = Arc::new(models);
        guard.ctx_generation = guard.ctx_generation.wrapping_add(1);
        self.refresh_snapshot_with_guard_release(guard);
    }

    /// Publish the current effective system prompt so extensions can call
    /// `ctx.getSystemPrompt()` before the first `before_agent_start`
    /// dispatch (gh #167). Later `before_agent_start` payloads keep it fresh
    /// per prompt inside the JS bridge.
    pub fn set_system_prompt(&self, system_prompt: Option<String>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.current_system_prompt = system_prompt;
        guard.ctx_generation = guard.ctx_generation.wrapping_add(1);
        self.refresh_snapshot_with_guard_release(guard);
    }

    /// Collect tool definitions from all registered extensions.
    ///
    /// Uses the pre-computed snapshot (RCU) instead of locking the mutex.
    pub fn extension_tool_defs(&self) -> Vec<Value> {
        self.read_snapshot().all_tool_defs.clone()
    }

    /// Whether any extensions are currently loaded into this manager.
    pub fn has_loaded_extensions(&self) -> bool {
        self.read_snapshot().extension_count > 0
    }

    pub fn register(&self, payload: RegisterPayload) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let extension_id = payload.name.clone();
        // Update the hook bitmap with any new event hooks.
        for hook in &payload.event_hooks {
            guard.hook_bitmap.insert(hook.clone());
        }
        guard
            .extension_versions
            .insert(payload.name.clone(), payload.version.clone());
        guard.extensions.push(payload);
        guard.extension_ids.push(extension_id);
        self.refresh_snapshot_with_guard_release(guard);
    }

    pub fn has_command(&self, name: &str) -> bool {
        let needle = normalize_command(name);
        self.read_snapshot().command_names.contains(&needle)
    }

    /// Resolve the command as registered. The JavaScript handler map uses
    /// case-sensitive keys, even though interactive lookup accepts folded names.
    pub(crate) fn resolve_command_name(&self, name: &str) -> Option<String> {
        let name = js_command_route_name(name);
        let snapshot = self.read_snapshot();
        if name.is_empty() || !snapshot.command_names.contains(&name.to_ascii_lowercase()) {
            return None;
        }
        let mut names = snapshot
            .all_commands
            .iter()
            .filter_map(|command| command.get("name")?.as_str().map(js_command_route_name));
        names
            .clone()
            .find(|registered| *registered == name)
            .or_else(|| names.find(|registered| registered.eq_ignore_ascii_case(name)))
            .map(str::to_owned)
    }

    pub fn has_callable_command(&self, name: &str) -> bool {
        self.has_command(name) && (self.runtime().is_some() || self.has_wasm_command(name))
    }

    #[cfg(feature = "wasm-host")]
    fn has_wasm_command(&self, name: &str) -> bool {
        self.find_wasm_slash_handler(name).is_some()
    }

    #[cfg(not(feature = "wasm-host"))]
    #[allow(clippy::unused_self)]
    const fn has_wasm_command(&self, _name: &str) -> bool {
        false
    }

    #[cfg(feature = "wasm-host")]
    fn find_wasm_slash_handler(&self, command_name: &str) -> Option<WasmExtensionHandle> {
        let needle = normalize_command(command_name);
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .wasm_extensions
            .iter()
            .rev()
            .find(|handle| {
                handle
                    .registration()
                    .slash_commands
                    .iter()
                    .filter(|cmd| !is_non_callable_compat_inferred(cmd))
                    .filter_map(extract_slash_command_name)
                    .any(|cmd| normalize_command(&cmd) == needle)
            })
            .cloned()
    }

    /// Dynamically register a slash command at runtime (from a hostcall).
    pub fn register_command(&self, name: &str, description: Option<&str>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = json!({
            "name": name,
            "description": description,
        });
        if let Some(ext) = guard.extensions.first_mut() {
            ext.slash_commands.push(entry);
        } else {
            guard
                .extension_versions
                .insert("__dynamic__".to_string(), "1.0.0".to_string());
            guard.extensions.push(RegisterPayload {
                name: "__dynamic__".to_string(),
                version: "1.0.0".to_string(),
                api_version: PROTOCOL_VERSION.to_string(),
                capabilities: Vec::new(),
                capability_manifest: None,
                tools: Vec::new(),
                slash_commands: vec![entry],
                shortcuts: Vec::new(),
                flags: Vec::new(),
                event_hooks: Vec::new(),
            });
            guard.extension_ids.push("__dynamic__".to_string());
        }
        self.refresh_snapshot_with_guard_release(guard);
    }

    fn extension_index_for_owner(
        inner: &ExtensionManagerInner,
        extension_id: &str,
    ) -> Result<usize> {
        if inner.extension_ids.len() != inner.extensions.len() {
            return Err(Error::extension(format!(
                "Extension identity table invariant violated: {} principals for {} registrations",
                inner.extension_ids.len(),
                inner.extensions.len()
            )));
        }
        inner
            .extension_ids
            .iter()
            .position(|candidate| candidate == extension_id)
            .ok_or_else(|| {
                Error::extension(format!(
                    "Unknown authoritative extension owner: {extension_id}"
                ))
            })
    }

    /// Register a slash command against its authoritative runtime principal.
    pub(super) fn register_command_for_extension(
        &self,
        extension_id: &str,
        name: &str,
        description: Option<&str>,
    ) -> Result<()> {
        let normalized_name = js_command_route_name(name);
        let entry = json!({
            "name": normalized_name,
            "description": description,
            "extension_id": extension_id,
        });
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let target_index = Self::extension_index_for_owner(&guard, extension_id)
            .map_err(|err| Error::extension(format!("registerCommand: {err}")))?;
        for (index, extension) in guard.extensions.iter().enumerate() {
            if index == target_index {
                continue;
            }
            if extension.slash_commands.iter().any(|command| {
                !is_non_callable_compat_inferred(command)
                    && extract_slash_command_name(command)
                        .is_some_and(|existing| js_command_route_name(&existing) == normalized_name)
            }) {
                return Err(Error::extension(format!(
                    "registerCommand: command name collision: {normalized_name}"
                )));
            }
        }
        let target = &mut guard.extensions[target_index];
        target.slash_commands.retain(|command| {
            extract_slash_command_name(command)
                .is_none_or(|existing| js_command_route_name(&existing) != normalized_name)
        });
        target.slash_commands.push(entry);
        let snapshot = Self::build_snapshot_from_inner(&mut guard);
        drop(guard);
        self.publish_snapshot(snapshot);
        Ok(())
    }

    /// Dynamically register a provider at runtime (from a hostcall).
    pub fn register_provider(&self, payload: Value) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.providers.push(payload);
        guard.provider_revision = guard.provider_revision.wrapping_add(1);
        self.refresh_snapshot_with_guard_release(guard);
    }

    /// Register a provider against its authoritative runtime principal.
    pub(super) fn register_provider_for_extension(
        &self,
        extension_id: &str,
        mut payload: Value,
    ) -> Result<()> {
        let provider_id = payload
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_string();
        let payload_is_object = payload.as_object_mut().is_some_and(|object| {
            object.insert(
                "extension_id".to_string(),
                Value::String(extension_id.to_string()),
            );
            true
        });
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _target_index = Self::extension_index_for_owner(&guard, extension_id)
            .map_err(|err| Error::extension(format!("registerProvider: {err}")))?;
        if guard.providers.iter().any(|provider| {
            provider.get("id").and_then(Value::as_str) == Some(provider_id.as_str())
                && provider
                    .get("extension_id")
                    .and_then(Value::as_str)
                    .is_some_and(|owner| owner != extension_id)
        }) {
            return Err(Error::extension(format!(
                "registerProvider: provider id collision: {provider_id}"
            )));
        }
        if !payload_is_object {
            return Err(Error::extension(
                "registerProvider: provider spec must be an object",
            ));
        }
        let mut providers = guard.providers.clone();
        providers.retain(|provider| {
            provider.get("id").and_then(Value::as_str) != Some(provider_id.as_str())
                || provider.get("extension_id").and_then(Value::as_str) != Some(extension_id)
        });
        providers.push(payload);
        if providers == guard.providers {
            return Ok(());
        }
        let bindings = crate::models::extension_provider_bindings(&providers)?;
        let entries = Self::model_entries_from_provider_specs(&providers);
        crate::models::ModelRegistry::default().merge_extension_registry(&bindings, entries)?;
        guard.providers = providers;
        guard.provider_revision = guard.provider_revision.wrapping_add(1);
        let snapshot = Self::build_snapshot_from_inner(&mut guard);
        drop(guard);
        self.publish_snapshot(snapshot);
        Ok(())
    }

    /// Publish only a loaded runtime principal's accepted provider delta.
    /// Hostcall-only providers and registrations belonging to other owners
    /// remain intact. Cold candidates cannot claim a principal before load.
    pub(super) fn replace_runtime_provider_specs(
        &self,
        extension_id: &str,
        actor: &Weak<JsActorLifecycle>,
        provider_generation: Option<Uuid>,
        previous: &[Value],
        replacements: &[Value],
    ) -> Result<bool> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !matches!(&guard.runtime, Some(ExtensionRuntimeHandle::Js(runtime))
            if Weak::ptr_eq(&runtime.actor_lifecycle, actor))
            || provider_generation.is_none()
            || guard.js_provider_generation != provider_generation
            || !guard.js_provider_catalog_ready
            || Self::extension_index_for_owner(&guard, extension_id).is_err()
            || (!replacements.is_empty() && actor.upgrade().is_none_or(|actor| actor.is_stopped()))
        {
            return Ok(false);
        }
        let replaced_ids = previous
            .iter()
            .chain(replacements)
            .filter_map(|spec| spec.get("id").and_then(Value::as_str))
            .collect::<HashSet<_>>();
        let mut providers = guard
            .providers
            .iter()
            .filter(|provider| {
                provider.get("extension_id").and_then(Value::as_str) != Some(extension_id)
                    || provider
                        .get("id")
                        .and_then(Value::as_str)
                        .is_none_or(|id| !replaced_ids.contains(id))
            })
            .cloned()
            .collect::<Vec<_>>();
        for replacement in replacements {
            let mut replacement = replacement.clone();
            let object = replacement.as_object_mut().ok_or_else(|| {
                Error::extension("registerProvider: provider spec must be an object")
            })?;
            object.insert(
                "extension_id".to_string(),
                Value::String(extension_id.to_string()),
            );
            providers.push(replacement);
        }
        if providers == guard.providers {
            return Ok(true);
        }
        // Validate the complete replacement before making any rows visible.
        // This also rejects normalized cross-owner collisions and duplicate
        // model IDs that the raw JavaScript route index does not normalize.
        let bindings = crate::models::extension_provider_bindings(&providers)?;
        let entries = Self::model_entries_from_provider_specs(&providers);
        crate::models::ModelRegistry::default().merge_extension_registry(&bindings, entries)?;
        guard.providers = providers;
        guard.provider_revision = guard.provider_revision.wrapping_add(1);
        let snapshot = Self::build_snapshot_from_inner(&mut guard);
        drop(guard);
        self.publish_snapshot(snapshot);
        Ok(true)
    }

    /// Fence a cold replacement before its realms can run background work.
    /// The caller installs the load snapshot before enabling this generation;
    /// an older load completion cannot overwrite a newer candidate's catalog.
    pub(super) fn begin_runtime_provider_generation(
        &self,
        actor: &Weak<JsActorLifecycle>,
        provider_generation: Uuid,
    ) -> bool {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !matches!(&guard.runtime, Some(ExtensionRuntimeHandle::Js(runtime))
            if Weak::ptr_eq(&runtime.actor_lifecycle, actor))
        {
            return false;
        }
        guard.js_provider_generation = Some(provider_generation);
        guard.js_provider_catalog_ready = false;
        let owners = guard.extension_ids.iter().cloned().collect::<HashSet<_>>();
        let previous_len = guard.providers.len();
        guard.providers.retain(|provider| {
            provider
                .get("extension_id")
                .and_then(Value::as_str)
                .is_none_or(|owner| !owners.contains(owner))
        });
        if guard.providers.len() != previous_len {
            guard.provider_revision = guard.provider_revision.wrapping_add(1);
            self.refresh_snapshot_with_guard_release(guard);
        }
        true
    }

    pub(super) fn runtime_provider_generation_ready(
        &self,
        actor: &Weak<JsActorLifecycle>,
        provider_generation: Option<Uuid>,
    ) -> bool {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        provider_generation.is_some()
            && guard.js_provider_generation == provider_generation
            && guard.js_provider_catalog_ready
            && matches!(&guard.runtime, Some(ExtensionRuntimeHandle::Js(runtime))
                if Weak::ptr_eq(&runtime.actor_lifecycle, actor))
    }

    /// Publish one accepted realm's MCP definitions without replacing host or
    /// peer registrations. The actor and load generation own the delta; the
    /// guest-provided spec never supplies its own principal.
    pub(super) fn replace_runtime_mcp_specs(
        &self,
        extension_id: &str,
        actor: &Weak<JsActorLifecycle>,
        provider_generation: Option<Uuid>,
        previous: &[Value],
        replacements: &[Value],
    ) -> Result<bool> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !matches!(&guard.runtime, Some(ExtensionRuntimeHandle::Js(runtime))
            if Weak::ptr_eq(&runtime.actor_lifecycle, actor))
            || provider_generation.is_none()
            || guard.js_provider_generation != provider_generation
            || !guard.js_provider_catalog_ready
            || Self::extension_index_for_owner(&guard, extension_id).is_err()
            || (!replacements.is_empty() && actor.upgrade().is_none_or(|actor| actor.is_stopped()))
        {
            return Ok(false);
        }

        let owned_spec = |spec: &Value| -> Result<Value> {
            let mut spec = spec.clone();
            let object = spec.as_object_mut().ok_or_else(|| {
                Error::extension("registerMcpServer: server spec must be an object")
            })?;
            // Validate the trimmed identity without rewriting the definition:
            // retirement must also match the raw spec installed at startup.
            object
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .ok_or_else(|| Error::extension("registerMcpServer: name is required"))?;
            object.insert(
                "extension_id".to_string(),
                Value::String(extension_id.to_string()),
            );
            Ok(spec)
        };
        let previous = previous
            .iter()
            .map(&owned_spec)
            .collect::<Result<Vec<_>>>()?;
        let replacements = replacements
            .iter()
            .map(owned_spec)
            .collect::<Result<Vec<_>>>()?;
        // A host may have replaced an owned row since the last publication.
        // Retire only the exact accepted definition, never a name alone.
        let mut servers = guard
            .mcp_servers
            .iter()
            .filter(|server| !previous.contains(server))
            .cloned()
            .collect::<Vec<_>>();
        let mut names = servers
            .iter()
            .filter_map(|server| server.get("name").and_then(Value::as_str))
            .map(|name| name.trim().to_string())
            .collect::<HashSet<_>>();
        for replacement in replacements {
            let name = replacement
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .ok_or_else(|| Error::extension("registerMcpServer: name is required"))?;
            if !names.insert(name.to_string()) {
                return Err(Error::extension(format!(
                    "registerMcpServer: server name collision: {name}"
                )));
            }
            servers.push(replacement);
        }
        if servers == guard.mcp_servers {
            return Ok(true);
        }
        guard.mcp_servers = servers;
        self.refresh_snapshot_with_guard_release(guard);
        Ok(true)
    }

    pub(super) fn replace_runtime_command_specs(
        &self,
        extension_id: &str,
        actor: &Weak<JsActorLifecycle>,
        provider_generation: Option<Uuid>,
        previous: &[Value],
        replacements: &[Value],
    ) -> Result<bool> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !matches!(&guard.runtime, Some(ExtensionRuntimeHandle::Js(runtime))
            if Weak::ptr_eq(&runtime.actor_lifecycle, actor))
            || provider_generation.is_none()
            || guard.js_provider_generation != provider_generation
            || !guard.js_provider_catalog_ready
            || (!replacements.is_empty() && actor.upgrade().is_none_or(|actor| actor.is_stopped()))
        {
            return Ok(false);
        }
        let Ok(target_index) = Self::extension_index_for_owner(&guard, extension_id) else {
            return Ok(false);
        };
        let mut seen = HashSet::new();
        for spec in replacements {
            let Some(name) = extract_slash_command_name(spec)
                .map(|name| js_command_route_name(&name).to_string())
                .filter(|name| !name.is_empty())
            else {
                return Err(Error::extension("registerCommand: name is required"));
            };
            if !seen.insert(name.clone()) {
                return Err(Error::extension(format!(
                    "registerCommand: command name collision: {name}"
                )));
            }
            for (index, extension) in guard.extensions.iter().enumerate() {
                if index == target_index {
                    continue;
                }
                if extension.slash_commands.iter().any(|command| {
                    !is_non_callable_compat_inferred(command)
                        && extract_slash_command_name(command)
                            .is_some_and(|existing| js_command_route_name(&existing) == name)
                }) {
                    return Err(Error::extension(format!(
                        "registerCommand: command name collision: {name}"
                    )));
                }
            }
        }
        let target = &mut guard.extensions[target_index];
        // A host may have replaced an owned command since the last publication.
        // Retire only the exact accepted definitions, never a name alone.
        let mut commands = target
            .slash_commands
            .iter()
            .filter(|cmd| !previous.contains(cmd))
            .cloned()
            .collect::<Vec<_>>();
        for replacement in replacements {
            if let Some(name) = extract_slash_command_name(replacement) {
                let normalized = js_command_route_name(&name);
                if commands.iter().any(|existing| {
                    !is_non_callable_compat_inferred(existing)
                        && extract_slash_command_name(existing)
                            .is_some_and(|other| js_command_route_name(&other) == normalized)
                }) {
                    return Err(Error::extension(format!(
                        "registerCommand: command name collision: {normalized}"
                    )));
                }
                // Live runtime registration supersedes any static-scan compat stub.
                commands.retain(|existing| {
                    !is_non_callable_compat_inferred(existing)
                        || extract_slash_command_name(existing)
                            .is_none_or(|other| js_command_route_name(&other) != normalized)
                });
            }
            commands.push(replacement.clone());
        }
        if commands == target.slash_commands {
            return Ok(true);
        }
        target.slash_commands = commands;
        self.refresh_snapshot_with_guard_release(guard);
        Ok(true)
    }

    /// Dynamically register an MCP server from native host code.
    pub fn register_mcp_server(&self, mut spec: Value) {
        let name = spec
            .get("name")
            .and_then(Value::as_str)
            .map_or("", str::trim);
        if name.is_empty() {
            tracing::warn!(
                event = "pi.extensions.mcp_invalid_spec",
                "Skipping MCP server registration with missing name"
            );
            return;
        }
        let name = name.to_string();
        if let Some(obj) = spec.as_object_mut()
            && obj.get("name").and_then(Value::as_str) != Some(name.as_str())
        {
            obj.insert("name".to_string(), Value::String(name.clone()));
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.mcp_servers.retain(|s| {
            s.get("name")
                .and_then(Value::as_str)
                .is_none_or(|existing| existing != name.as_str())
        });
        guard.mcp_servers.push(spec);
        self.refresh_snapshot_with_guard_release(guard);
    }

    /// Dynamically register a flag at runtime (from a hostcall).
    pub fn register_flag(&self, spec: Value) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let name = spec.get("name").and_then(Value::as_str).unwrap_or_default();
        // Deduplicate: replace existing flag with the same name.
        guard
            .flags
            .retain(|f| f.get("name").and_then(Value::as_str).unwrap_or_default() != name);
        guard.flags.push(spec);
        self.refresh_snapshot_with_guard_release(guard);
    }

    /// Register a flag against its authoritative runtime principal.
    pub(super) fn register_flag_for_extension(
        &self,
        extension_id: &str,
        mut spec: Value,
    ) -> Result<()> {
        let flag_name = spec
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_string();
        let spec_is_object = spec.as_object_mut().is_some_and(|object| {
            object.insert(
                "extension_id".to_string(),
                Value::String(extension_id.to_string()),
            );
            true
        });
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _target_index = Self::extension_index_for_owner(&guard, extension_id)
            .map_err(|err| Error::extension(format!("registerFlag: {err}")))?;
        if guard.flags.iter().any(|flag| {
            flag.get("name").and_then(Value::as_str) == Some(flag_name.as_str())
                && flag
                    .get("extension_id")
                    .and_then(Value::as_str)
                    .is_some_and(|owner| owner != extension_id)
        }) {
            return Err(Error::extension(format!(
                "registerFlag: flag name collision: {flag_name}"
            )));
        }
        if !spec_is_object {
            return Err(Error::extension(
                "registerFlag: flag spec must be an object",
            ));
        }
        guard.flags.retain(|flag| {
            flag.get("name").and_then(Value::as_str) != Some(flag_name.as_str())
                || flag.get("extension_id").and_then(Value::as_str) != Some(extension_id)
        });
        guard.flags.push(spec);
        let snapshot = Self::build_snapshot_from_inner(&mut guard);
        drop(guard);
        self.publish_snapshot(snapshot);
        Ok(())
    }

    /// Execute an extension slash command via the JS runtime.
    pub async fn execute_command(
        &self,
        command_name: &str,
        args: &str,
        timeout_ms: u64,
    ) -> Result<Value> {
        self.execute_command_with_abort(command_name, args, timeout_ms, None)
            .await
    }

    /// Run a command against the current session, with cancellation owned by
    /// the caller until the runtime has stopped any admitted handler.
    pub async fn execute_command_with_abort(
        &self,
        command_name: &str,
        args: &str,
        timeout_ms: u64,
        abort: Option<crate::agent::AbortSignal>,
    ) -> Result<Value> {
        self.execute_interaction_with_abort(
            ExtensionInteraction::Command {
                name: command_name.to_string(),
                args: args.to_string(),
            },
            timeout_ms,
            abort,
        )
        .await
    }

    pub(crate) async fn execute_interaction_with_abort(
        &self,
        interaction: ExtensionInteraction,
        timeout_ms: u64,
        abort: Option<crate::agent::AbortSignal>,
    ) -> Result<Value> {
        #[cfg(feature = "wasm-host")]
        if let ExtensionInteraction::Command { name, args } = &interaction
            && let Some(wasm_handle) = self.find_wasm_slash_handler(name)
        {
            return self
                .execute_wasm_command_with_abort(&wasm_handle, name, args, timeout_ms, abort)
                .await;
        }
        let timeout_ms = self.effective_timeout(timeout_ms);
        let runtime = self
            .runtime()
            .ok_or_else(|| Error::extension("Extension runtime not configured"))?;
        // Handlers can run after ordinary session appends without a registry
        // change. Build their context afresh instead of reusing the lifecycle
        // cache, whose generation tracks registry mutations.
        if let Some(actions) = self.host_actions() {
            actions.refresh_model_catalog()?;
        }
        let snapshot = self.read_snapshot();
        let context = Self::build_ctx_payload(&snapshot);
        let context = if let Some(abort) = &abort {
            let cancelled = abort.wait();
            futures::pin_mut!(context, cancelled);
            match futures::future::select(cancelled, context).await {
                futures::future::Either::Left(_) => return Err(Error::Aborted),
                futures::future::Either::Right((context, _)) => context,
            }
        } else {
            context.await
        }?;
        drop(snapshot);
        runtime
            .execute_interaction_with_abort(interaction, Arc::new(context), timeout_ms, abort)
            .await
    }

    #[cfg(feature = "wasm-host")]
    async fn execute_wasm_command_with_abort(
        &self,
        wasm_handle: &WasmExtensionHandle,
        command_name: &str,
        args: &str,
        timeout_ms: u64,
        abort: Option<crate::agent::AbortSignal>,
    ) -> Result<Value> {
        let timeout_ms = self.effective_timeout(timeout_ms);
        if let Some(actions) = self.host_actions() {
            actions.refresh_model_catalog()?;
        }
        let snapshot = self.read_snapshot();
        let context = Self::build_ctx_payload(&snapshot);
        let context = if let Some(abort) = &abort {
            let cancelled = abort.wait();
            futures::pin_mut!(context, cancelled);
            match futures::future::select(cancelled, context).await {
                futures::future::Either::Left(_) => return Err(Error::Aborted),
                futures::future::Either::Right((context, _)) => context,
            }
        } else {
            context.await
        }?;
        drop(snapshot);

        let normalized_name = normalize_command(command_name);
        let parsed_args = Self::split_slash_args(args);
        let input_payload = json!({
            "command": normalized_name,
            "raw_args": args,
            "args": parsed_args,
            "context": context,
        });

        let slash_fut = wasm_handle.handle_slash(&normalized_name, &parsed_args, &input_payload);
        let slash_with_abort = async {
            if let Some(abort) = &abort {
                let cancelled = abort.wait();
                futures::pin_mut!(slash_fut, cancelled);
                match futures::future::select(cancelled, slash_fut).await {
                    futures::future::Either::Left(_) => Err(Error::Aborted),
                    futures::future::Either::Right((result, _)) => result,
                }
            } else {
                slash_fut.await
            }
        };

        let response_json = if timeout_ms > 0 {
            match timeout(
                wall_now(),
                Duration::from_millis(timeout_ms),
                Box::pin(slash_with_abort),
            )
            .await
            {
                Ok(result) => result?,
                Err(_) => {
                    return Err(Error::extension(format!(
                        "WASM command '/{normalized_name}' timed out after {timeout_ms}ms"
                    )));
                }
            }
        } else {
            slash_with_abort.await?
        };

        let trimmed = response_json.trim();
        if trimmed.is_empty() {
            return Ok(Value::Null);
        }
        Ok(serde_json::from_str::<Value>(trimmed).unwrap_or(Value::String(response_json)))
    }

    #[cfg(feature = "wasm-host")]
    fn split_slash_args(raw: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut current = String::new();
        let mut quote: Option<char> = None;
        let mut escaped = false;
        let mut in_token = false;

        for ch in raw.chars() {
            if escaped {
                current.push(ch);
                escaped = false;
                in_token = true;
                continue;
            }
            if ch == '\\' && quote != Some('\'') {
                escaped = true;
                in_token = true;
                continue;
            }
            if let Some(q) = quote {
                if ch == q {
                    quote = None;
                } else {
                    current.push(ch);
                }
                in_token = true;
                continue;
            }
            if ch == '"' || ch == '\'' {
                quote = Some(ch);
                in_token = true;
                continue;
            }
            if ch.is_whitespace() {
                if in_token {
                    out.push(std::mem::take(&mut current));
                    in_token = false;
                }
            } else {
                current.push(ch);
                in_token = true;
            }
        }
        if escaped {
            current.push('\\');
        }
        if in_token {
            out.push(current);
        }
        out
    }

    /// Render a displayed custom message with its registered extension renderer.
    ///
    /// Missing renderers are an ordinary fallback condition: the caller should
    /// display the message's original content. Renderer failures remain errors
    /// so surfaces can fall back while still recording a diagnostic.
    pub async fn render_custom_message(
        &self,
        message: &crate::model::CustomMessage,
        expanded: bool,
        width: u16,
        timeout_ms: u64,
    ) -> Result<Option<String>> {
        let interaction = ExtensionInteraction::MessageRenderer {
            custom_type: message.custom_type.clone(),
            message: serde_json::to_value(message).map_err(|error| {
                Error::extension(format!("Failed to serialize custom message: {error}"))
            })?,
            expanded,
            width,
        };
        match self
            .execute_interaction_with_abort(interaction, timeout_ms, None)
            .await
        {
            Ok(Value::String(rendered)) if !rendered.is_empty() => Ok(Some(rendered)),
            Ok(Value::String(_) | Value::Null) => Ok(None),
            Ok(other) => Ok(other
                .as_str()
                .filter(|text| !text.is_empty())
                .map(ToString::to_string)),
            Err(error)
                if error
                    .to_string()
                    .contains("Unknown JS extension message renderer:") =>
            {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Return extension-registered providers as raw JSON specs.
    ///
    /// Uses the pre-computed snapshot (RCU) instead of locking the mutex.
    pub fn extension_providers(&self) -> Vec<Value> {
        self.read_snapshot().providers.clone()
    }

    /// Return extension-registered MCP server specs as raw JSON.
    ///
    /// Uses the pre-computed snapshot (RCU) instead of locking the mutex.
    pub fn extension_mcp_servers(&self) -> Vec<Value> {
        self.read_snapshot().mcp_servers.clone()
    }

    /// Return true if an extension provider is backed by a JS `streamSimple` handler.
    pub fn provider_has_stream_simple(&self, provider_id: &str) -> bool {
        let needle = provider_id.trim();
        if needle.is_empty() {
            return false;
        }

        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.providers.iter().any(|provider_spec| {
            provider_spec
                .get("id")
                .and_then(Value::as_str)
                .is_some_and(|id| id == needle)
                && provider_spec
                    .get("hasStreamSimple")
                    .and_then(Value::as_bool)
                    .or_else(|| provider_spec.get("streamSimple").and_then(Value::as_bool))
                    .unwrap_or(false)
        })
    }

    /// Convert extension-registered providers into model entries suitable for
    /// merging into the `ModelRegistry`.
    #[allow(clippy::too_many_lines)]
    pub fn extension_model_entries(&self) -> Vec<crate::models::ModelEntry> {
        Self::model_entries_from_provider_specs(&self.read_snapshot().providers)
    }

    /// Read one provider generation for both registry projection and transport
    /// selection. Unchanged catalogs do no schema parsing or credential lookup.
    pub(crate) fn extension_provider_catalog(
        &self,
        known_revision: Option<u64>,
    ) -> Result<Option<ExtensionProviderCatalog>> {
        let snap = self.read_snapshot();
        if known_revision == Some(snap.provider_revision) {
            return Ok(None);
        }
        let bindings = crate::models::extension_provider_bindings(&snap.providers)?;
        let entries = Self::model_entries_from_provider_specs(&snap.providers);
        let stream_provider_ids = snap
            .providers
            .iter()
            .filter(|spec| {
                spec.get("hasStreamSimple")
                    .and_then(Value::as_bool)
                    .or_else(|| spec.get("streamSimple").and_then(Value::as_bool))
                    .unwrap_or(false)
            })
            .filter_map(|spec| spec.get("id").and_then(Value::as_str).map(str::to_string))
            .collect();
        Ok(Some(ExtensionProviderCatalog {
            revision: snap.provider_revision,
            bindings,
            entries,
            stream_provider_ids,
        }))
    }

    #[allow(clippy::too_many_lines)]
    fn model_entries_from_provider_specs(specs: &[Value]) -> Vec<crate::models::ModelEntry> {
        use crate::models::{CompatConfig, merge_compat};
        use crate::provider::{InputType, Model, ModelCost};
        use std::collections::HashMap;

        let mut entries = Vec::new();

        for provider_spec in specs {
            let provider_id = provider_spec
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            if provider_id.is_empty() {
                continue;
            }
            let base_url = provider_spec
                .get("baseUrl")
                .or_else(|| provider_spec.get("base_url"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let api_key_ref = provider_spec
                .get("apiKey")
                .or_else(|| provider_spec.get("api_key"))
                .and_then(Value::as_str)
                .unwrap_or_default();
            let api = provider_spec
                .get("api")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let parse_compat = |spec: &Value| {
                spec.get("compat")
                    .filter(|value| !value.is_null())
                    .and_then(
                        |value| match serde_json::from_value::<CompatConfig>(value.clone()) {
                            Ok(compat) => Some(compat),
                            Err(error) => {
                                tracing::warn!(
                                    provider = %provider_id,
                                    %error,
                                    "Invalid extension provider compatibility settings"
                                );
                                None
                            }
                        },
                    )
            };
            let provider_compat = parse_compat(provider_spec);

            // Resolve API key (supports env var names).
            let resolved_key = if api_key_ref.is_empty() {
                None
            } else {
                std::env::var(api_key_ref)
                    .ok()
                    .filter(|v| !v.is_empty())
                    .or_else(|| Some(api_key_ref.to_string()))
            };

            // Extract OAuth config if present.
            let oauth_config = provider_spec
                .get("oauth")
                .and_then(Value::as_object)
                .and_then(|oauth| {
                    let auth_url = oauth.get("authUrl")?.as_str()?.to_string();
                    let token_url = oauth.get("tokenUrl")?.as_str()?.to_string();
                    let client_id = oauth.get("clientId")?.as_str()?.to_string();
                    let scopes = oauth
                        .get("scopes")
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(Value::as_str)
                                .map(ToString::to_string)
                                .collect()
                        })
                        .unwrap_or_default();
                    let redirect_uri = oauth
                        .get("redirectUri")
                        .and_then(Value::as_str)
                        .map(ToString::to_string);
                    Some(crate::models::OAuthConfig {
                        auth_url,
                        token_url,
                        client_id,
                        scopes,
                        redirect_uri,
                    })
                });

            // Extract provider-level headers if present.
            let mut provider_headers = HashMap::new();
            if let Some(headers_obj) = provider_spec.get("headers").and_then(Value::as_object) {
                for (k, v) in headers_obj {
                    if let Some(s) = v.as_str() {
                        provider_headers.insert(k.clone(), s.to_string());
                    }
                }
            }

            let models = provider_spec
                .get("models")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();

            for model_spec in &models {
                let model_id = model_spec
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                if model_id.is_empty() {
                    continue;
                }
                let model_name = model_spec
                    .get("name")
                    .and_then(Value::as_str)
                    .map_or_else(|| model_id.clone(), ToString::to_string);
                let model_api = model_spec
                    .get("api")
                    .and_then(Value::as_str)
                    .map_or_else(|| api.clone(), ToString::to_string);
                let reasoning = model_spec
                    .get("reasoning")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let model_compat = parse_compat(model_spec);
                let mut compat = merge_compat(provider_compat.as_ref(), model_compat.as_ref());
                if let Some(map) = model_spec
                    .get("thinkingLevelMap")
                    .or_else(|| model_spec.get("thinking_level_map"))
                    .filter(|value| !value.is_null())
                {
                    match serde_json::from_value::<HashMap<String, Option<String>>>(map.clone()) {
                        Ok(map) => {
                            compat
                                .get_or_insert_with(CompatConfig::default)
                                .thinking_level_map = Some(map);
                        }
                        Err(error) => tracing::warn!(
                            provider = %provider_id,
                            model = %model_id,
                            %error,
                            "Invalid extension model thinkingLevelMap"
                        ),
                    }
                }
                #[allow(clippy::cast_possible_truncation)]
                let context_window = model_spec
                    .get("contextWindow")
                    .or_else(|| model_spec.get("context_window"))
                    .and_then(Value::as_u64)
                    .unwrap_or(128_000) as u32;
                #[allow(clippy::cast_possible_truncation)]
                let max_tokens = model_spec
                    .get("maxTokens")
                    .or_else(|| model_spec.get("max_tokens"))
                    .and_then(Value::as_u64)
                    .unwrap_or(16_384) as u32;

                let input = model_spec
                    .get("input")
                    .and_then(Value::as_array)
                    .map_or_else(
                        || vec![InputType::Text],
                        |arr| {
                            arr.iter()
                                .filter_map(Value::as_str)
                                .filter_map(|s| {
                                    let parsed = InputType::parse(s);
                                    if parsed.is_none() {
                                        tracing::warn!(
                                            provider = %provider_id,
                                            model = %model_id,
                                            input = %s,
                                            "Extension-registered model declares an unknown input type (known: text, image, video, audio)"
                                        );
                                    }
                                    parsed
                                })
                                .collect::<Vec<_>>()
                        },
                    );

                let mut model_headers = provider_headers.clone();
                if let Some(headers_obj) = model_spec.get("headers").and_then(Value::as_object) {
                    for (k, v) in headers_obj {
                        if let Some(s) = v.as_str() {
                            model_headers.insert(k.clone(), s.to_string());
                        }
                    }
                }

                let cost = model_spec.get("cost").and_then(Value::as_object).map_or(
                    ModelCost {
                        audio: None,
                        input: 0.0,
                        output: 0.0,
                        cache_read: 0.0,
                        cache_write: 0.0,
                    },
                    |c| ModelCost {
                        audio: c.get("audio").and_then(|audio| {
                            serde_json::from_value::<crate::provider::AudioModelCost>(audio.clone())
                                .ok()
                        }),
                        input: c.get("input").and_then(Value::as_f64).unwrap_or(0.0),
                        output: c.get("output").and_then(Value::as_f64).unwrap_or(0.0),
                        cache_read: c
                            .get("cacheRead")
                            .or_else(|| c.get("cache_read"))
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0),
                        cache_write: c
                            .get("cacheWrite")
                            .or_else(|| c.get("cache_write"))
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0),
                    },
                );

                entries.push(crate::models::ModelEntry {
                    model: Model {
                        id: model_id,
                        name: model_name,
                        api: model_api,
                        provider: provider_id.clone(),
                        base_url: base_url.clone(),
                        reasoning,
                        input,
                        cost,
                        context_window,
                        max_tokens,
                        headers: model_headers.clone(),
                    },
                    api_key: resolved_key.clone(),
                    headers: model_headers,
                    auth_header: true,
                    compat,
                    oauth_config: oauth_config.clone(),
                });
            }
        }
        entries
    }

    pub fn list_commands(&self) -> Vec<Value> {
        self.read_snapshot().all_commands.clone()
    }

    pub fn has_shortcut(&self, key_id: &str) -> bool {
        let needle = key_id.to_lowercase();
        self.read_snapshot().shortcut_key_ids.contains(&needle)
    }

    pub fn list_shortcuts(&self) -> Vec<Value> {
        self.read_snapshot().all_shortcuts.clone()
    }

    pub fn list_flags(&self) -> Vec<Value> {
        self.read_snapshot().all_flags.clone()
    }

    /// List all event hook names registered by all loaded extensions.
    pub fn list_event_hooks(&self) -> Vec<String> {
        self.read_snapshot().all_event_hooks.clone()
    }

    /// Execute an extension shortcut via the JS runtime.
    pub async fn execute_shortcut(
        &self,
        key_id: &str,
        ctx_payload: Value,
        timeout_ms: u64,
    ) -> Result<Value> {
        let timeout_ms = self.effective_timeout(timeout_ms);
        let runtime = self
            .runtime()
            .ok_or_else(|| Error::extension("Extension runtime not configured"))?;
        runtime
            .execute_shortcut(key_id.to_string(), Arc::new(ctx_payload), timeout_ms)
            .await
    }

    /// Set a flag value in the JS runtime for a specific extension.
    pub async fn set_flag_value(
        &self,
        extension_id: &str,
        flag_name: &str,
        value: Value,
    ) -> Result<()> {
        let runtime = self
            .runtime()
            .ok_or_else(|| Error::extension("Extension runtime not configured"))?;
        runtime
            .set_flag_value(extension_id.to_string(), flag_name.to_string(), value)
            .await
    }

    // Guard scope is deliberate; tightening drops would change lock-hold semantics.
    // option_if_let_else: both branches await, so combinator closures cannot apply.
    #[allow(
        clippy::significant_drop_tightening,
        clippy::too_many_lines,
        clippy::option_if_let_else
    )]
    pub async fn request_ui(
        &self,
        mut request: ExtensionUiRequest,
    ) -> Result<Option<ExtensionUiResponse>> {
        let cx = Cx::for_request();
        if request.id.trim().is_empty() {
            request.id = Uuid::new_v4().to_string();
        }
        request.bind_deadline(Instant::now());

        let (ui_handler, expects_response) = {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (guard.ui_handler.clone(), request.expects_response())
        };

        // Direct handler bridge (SDK embedders) takes precedence over the
        // channel-based TUI/RPC surface. Preserve the channel path's
        // semantics: honor the request's effective timeout (fail with the
        // same timeout error instead of hanging on a stalled handler) and
        // never surface a response for notification-style requests.
        if let Some(handler) = ui_handler {
            let remaining = request.remaining_timeout(Instant::now());
            let request_id = request.id.clone();
            let timeout_response = request
                .is_capability_prompt()
                .then(|| request.auto_deny_response());
            let response = if let Some(remaining) = remaining {
                match timeout(wall_now(), remaining, handler.request_ui(request)).await {
                    Ok(response) => response,
                    Err(_) => timeout_response.map_or_else(
                        || Err(Error::extension("Extension UI request timed out")),
                        |response| Ok(Some(response)),
                    ),
                }
            } else {
                handler.request_ui(request).await
            };
            if !expects_response {
                return response.map(|_| None);
            }
            return match response? {
                Some(response) if response.id == request_id => Ok(Some(response)),
                Some(response) => Err(Error::extension(format!(
                    "Extension UI handler response ID mismatch: expected {request_id}, got {}",
                    response.id
                ))),
                None => Err(Error::extension(
                    "Extension UI handler dropped a response-bearing request",
                )),
            };
        }

        if !expects_response {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let ui_sender = guard
                .ui_sender
                .as_ref()
                .ok_or_else(|| Error::extension("Extension UI sender not configured"))?;
            ui_sender
                .try_send(request)
                .map_err(|_| Error::extension("Extension UI channel unavailable"))?;
            return Ok(None);
        }

        let (tx, mut rx) = oneshot::channel();
        let token = Uuid::new_v4();
        {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let ui_sender = guard
                .ui_sender
                .clone()
                .ok_or_else(|| Error::extension("Extension UI sender not configured"))?;
            match guard.pending_ui.entry(request.id.clone()) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(PendingExtensionUi { token, sender: tx });
                }
                std::collections::hash_map::Entry::Occupied(_) => {
                    return Err(Error::extension(format!(
                        "Duplicate pending Extension UI request ID: {}",
                        request.id
                    )));
                }
            }
            if ui_sender.try_send(request.clone()).is_err() {
                guard.pending_ui.remove(&request.id);
                return Err(Error::extension("Extension UI channel unavailable"));
            }
        }
        // An outer timeout or task cancellation can drop this future before
        // its explicit response branches run. Bind map membership to the
        // future's lifetime so every exit releases the pending ID.
        let _pending_reply = PendingExtensionUiLease {
            inner: Arc::clone(&self.inner),
            id: request.id.clone(),
            token,
        };

        let timeout_response = request
            .is_capability_prompt()
            .then(|| request.auto_deny_response());
        let response = if let Some(remaining) = request.remaining_timeout(Instant::now()) {
            match timeout(wall_now(), remaining, rx.recv(&cx)).await {
                Ok(Ok(response)) => Ok(response),
                Ok(Err(_)) => Err(Error::extension("Extension UI response dropped")),
                Err(_) => timeout_response
                    .ok_or_else(|| Error::extension("Extension UI request timed out")),
            }
        } else {
            rx.recv(&cx)
                .await
                .map_err(|_| Error::extension("Extension UI response dropped"))
        };

        response.map(Some)
    }

    pub fn respond_ui(&self, response: ExtensionUiResponse) -> bool {
        let cx = Cx::for_request();
        let tx = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.pending_ui.remove(&response.id)
        };
        tx.is_some_and(|pending| pending.sender.send(&cx, response).is_ok())
    }

    /// Whether a response-bearing delivery is still live. Classic UI checks
    /// this at consumption time so a request cancelled by terminal close is
    /// not resurrected from its buffered event queue.
    pub fn ui_request_is_pending(&self, id: &str) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pending_ui
            .contains_key(id)
    }

    #[cfg(test)]
    pub(super) fn pending_ui_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pending_ui
            .len()
    }

    /// Build the context payload from an RCU registry snapshot.
    ///
    /// This is extracted so that it can be called once and the result cached
    /// across multiple rapid-fire event dispatches.
    async fn build_ctx_payload(snap: &RegistrySnapshot) -> Result<Value> {
        let has_ui = snap.has_ui;
        let session = snap.session.clone();
        let cwd_override = snap.cwd.clone();
        let model_registry_values = &snap.model_registry_values;
        let current_provider = snap.current_provider.as_deref();
        let current_model_id = snap.current_model_id.as_deref();
        let extension_models: &[Value] = &snap.extension_models;
        let current_system_prompt = snap.current_system_prompt.as_deref();

        let mut ctx = serde_json::Map::new();
        ctx.insert("hasUI".into(), Value::Bool(has_ui));
        ctx.insert("projectTrusted".into(), Value::Bool(snap.project_trusted));
        if !snap.all_tool_defs.is_empty() {
            ctx.insert(
                "extensionTools".into(),
                Value::Array(snap.all_tool_defs.clone()),
            );
        }
        if let Some(active) = &snap.active_tools {
            ctx.insert("activeTools".into(), json!(active));
        }
        if let Some(cwd) = cwd_override.or_else(|| {
            std::env::current_dir()
                .ok()
                .map(|p| p.display().to_string())
        }) {
            ctx.insert("cwd".into(), Value::String(cwd));
        }

        if !model_registry_values.is_empty() {
            let mut map = serde_json::Map::new();
            for (key, value) in model_registry_values {
                map.insert(key.clone(), Value::String(value.clone()));
            }
            ctx.insert("modelRegistry".into(), Value::Object(map));
        }

        if let Some(session) = session {
            session.prepare_history().await?;
            let state = session.get_state().await;
            let entries = session.get_entries().await;
            let branch = session.get_branch().await;
            let leaf_entry = branch.last().cloned().unwrap_or(Value::Null);
            ctx.insert("sessionState".into(), state);
            ctx.insert("sessionEntries".into(), Value::Array(entries));
            ctx.insert("sessionBranch".into(), Value::Array(branch));
            ctx.insert("sessionLeafEntry".into(), leaf_entry);
        }

        // Session headers normally carry only the provider and model ID.
        // Resolve that identity against the public catalog so paging can use
        // the API, context window and output limit before its first request.
        // A richer session adapter may supply effective per-session overrides;
        // retain those fields instead of replacing the whole model object.
        let mut model = ctx
            .get("sessionState")
            .and_then(|state| state.get("model"))
            .filter(|value| !value.is_null())
            .cloned();
        if model.is_none()
            && let (Some(provider), Some(model_id)) = (current_provider, current_model_id)
        {
            model = Some(serde_json::json!({
                "provider": provider,
                "id": model_id,
            }));
        }
        if let Some(Value::Object(selected)) = model.as_mut()
            && let (Some(provider), Some(model_id)) = (
                selected.get("provider").and_then(Value::as_str),
                selected.get("id").and_then(Value::as_str),
            )
            && let Some(Value::Object(catalog_entry)) = extension_models.iter().find(|entry| {
                entry.get("provider").and_then(Value::as_str) == Some(provider)
                    && entry.get("id").and_then(Value::as_str) == Some(model_id)
            })
        {
            for (key, value) in catalog_entry {
                selected.entry(key.clone()).or_insert_with(|| value.clone());
            }
        }
        if let Some(model) = model {
            ctx.insert("model".into(), model);
        }

        // gh #167: whitelisted model catalog for the synchronous
        // ctx.modelRegistry.find() shim. Entries are already projected
        // through the credential-free `pi_ai_model_entry_value` shape.
        if !extension_models.is_empty() {
            ctx.insert("models".into(), Value::Array(extension_models.to_owned()));
        }

        // gh #167: current system prompt (seeded at boot; refreshed per
        // prompt from before_agent_start payloads inside the JS bridge).
        if let Some(prompt) = current_system_prompt {
            ctx.insert("systemPrompt".into(), Value::String(prompt.to_string()));
        }

        Ok(Value::Object(ctx))
    }

    /// Tool registrations live across many turns. Resolve the live branch
    /// here, without retaining a session or cloning the whole session tree.
    pub(crate) async fn tool_context(&self, mut payload: Arc<Value>) -> Result<Arc<Value>> {
        let snapshot = self.read_snapshot();
        if let Some(session) = &snapshot.session {
            session.prepare_history().await?;
            let branch = session.get_branch().await;
            if let Some(ctx) = Arc::make_mut(&mut payload).as_object_mut() {
                ctx.insert("sessionBranch".into(), Value::Array(branch));
                ctx.insert(
                    "projectTrusted".into(),
                    Value::Bool(snapshot.project_trusted),
                );
            }
        }
        Ok(payload)
    }

    /// Obtain the context payload, using the cache when the generation matches.
    ///
    /// On cache miss the context is rebuilt from the current inner state and
    /// stored for future dispatches within the same generation.
    ///
    /// Returns `Arc<Value>` so callers can share the payload cheaply.
    async fn get_or_build_ctx_payload(&self) -> Result<Arc<Value>> {
        if let Some(actions) = self.host_actions() {
            actions.refresh_model_catalog()?;
        }
        // Seqlock fast-path: read version without any lock.
        let version = self.snapshot_version();

        // Check cache under a brief mutex lock (Arc clone = atomic increment).
        let cached = {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.ctx_cache.clone()
        };

        // Cache hit: version matches → return Arc (no deep clone).
        if let Some(ref c) = cached
            && c.generation == version
        {
            return Ok(Arc::clone(&c.payload));
        }

        // Cache miss: read state from the RCU snapshot (no mutex needed).
        // Rebuild directly from the snapshot to avoid cloning the full
        // model-registry map on cache misses.
        let snap = self.read_snapshot();
        let payload = Arc::new(Self::build_ctx_payload(&snap).await?);
        drop(snap);

        // Store in cache (best-effort; if another thread updated generation
        // between our snapshot and now, the cache will simply be stale and
        // rebuilt on the next call).
        {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // Only store if our generation is still current.
            if guard.ctx_generation == version {
                guard.ctx_cache = Some(CachedEventContext {
                    generation: version,
                    payload: Arc::clone(&payload),
                });
            }
        }

        Ok(payload)
    }

    const fn event_refreshes_session_context(event: ExtensionEventName) -> bool {
        matches!(
            event,
            ExtensionEventName::Context
                | ExtensionEventName::TurnStart
                | ExtensionEventName::TurnEnd
                | ExtensionEventName::SessionStart
                | ExtensionEventName::SessionBeforeSwitch
                | ExtensionEventName::SessionSwitch
                | ExtensionEventName::SessionBeforeFork
                | ExtensionEventName::SessionFork
                | ExtensionEventName::SessionBeforeCompact
                | ExtensionEventName::SessionCompact
                | ExtensionEventName::SessionBeforeTree
                | ExtensionEventName::SessionTree
                | ExtensionEventName::SessionShutdown
                | ExtensionEventName::ModelSelect
        )
    }

    #[allow(clippy::too_many_lines)]
    async fn dispatch_event_value(
        &self,
        event: ExtensionEventName,
        data: Option<Value>,
        timeout_ms: u64,
        request: Option<ContextRequest>,
    ) -> Result<Option<Value>> {
        box_send_future(async move {
            let started_at = Instant::now();
            let timeout_ms = self.effective_timeout(timeout_ms);
            let event_name = event.to_string();

            // --- Fast path: O(1) hook bitmap check via snapshot (no mutex) ---
            let snap = self.read_snapshot();
            let has_hook = snap.hook_bitmap.contains(&event_name);
            drop(snap);
            let runtime = if has_hook {
                let guard = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.runtime.clone()
            } else {
                None
            };

            #[cfg(feature = "wasm-host")]
            let (wasm_extensions, has_hook_wasm) = {
                let guard = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let has_hook_wasm = guard
                    .wasm_extensions
                    .iter()
                    .any(|ext| ext.event_hooks().iter().any(|hook| hook == &event_name));
                (guard.wasm_extensions.clone(), has_hook_wasm)
            };

            let has_any_hook = {
                #[cfg(feature = "wasm-host")]
                {
                    has_hook || has_hook_wasm
                }
                #[cfg(not(feature = "wasm-host"))]
                {
                    has_hook
                }
            };

            if !has_any_hook {
                return Ok(None);
            }

            tracing::info!(
                event = "ext.event.start",
                event_name = %event_name,
                timeout_ms,
                "Extension event dispatch start"
            );

            // Native transcript appends and branch navigation do not change
            // the registry generation. Refresh at lifecycle boundaries so
            // paging can classify restored exchanges and observe completed
            // turns. Streaming updates reuse the latest boundary snapshot.
            if Self::event_refreshes_session_context(event) {
                self.invalidate_ctx_cache();
            }
            let ctx_payload = if event == ExtensionEventName::Context {
                if let Some(actions) = self.host_actions() {
                    actions.refresh_model_catalog()?;
                }
                let snapshot = self.read_snapshot();
                let mut payload = Self::build_ctx_payload(&snapshot).await?;
                // Keep request-specific schemas and usage out of the cache.
                // Mutate before sharing, without cloning the session history.
                if let Some(request) = request {
                    payload["requestTools"] = Value::Array(request.tools);
                    payload["requestSystemPrompt"] = Value::String(request.system_prompt);
                    if let Some(usage) = request.usage {
                        payload["contextUsage"] = json!(context_usage_for_branch(&payload, usage));
                    }
                }
                Arc::new(payload)
            } else {
                self.get_or_build_ctx_payload().await?
            };

            let event_payload = match data {
                None => json!({ "type": event_name }),
                Some(Value::Object(mut map)) => {
                    map.insert("type".into(), Value::String(event_name.clone()));
                    Value::Object(map)
                }
                Some(other) => json!({ "type": event_name, "data": other }),
            };

            let response = if let Some(runtime) = runtime
                && has_hook
            {
                #[cfg(feature = "wasm-host")]
                let runtime_event_payload = event_payload.clone();
                #[cfg(not(feature = "wasm-host"))]
                let runtime_event_payload = event_payload;

                let js_response = runtime
                    .dispatch_event(
                        event_name.clone(),
                        runtime_event_payload,
                        Arc::clone(&ctx_payload),
                        timeout_ms,
                    )
                    .await?;
                if event == ExtensionEventName::Context
                    && js_response.get("__pi_context_aborted") == Some(&Value::Bool(true))
                {
                    return Ok(Some(js_response));
                }
                Some(js_response)
            } else {
                None
            };

            #[cfg(feature = "wasm-host")]
            let response =
                if has_hook_wasm && should_dispatch_wasm_event(&event_name, response.as_ref()) {
                    let timeout_ms = if event == ExtensionEventName::UserBash {
                        user_bash_remaining_timeout(timeout_ms, started_at)?
                    } else {
                        timeout_ms
                    };
                    let mut wasm_payload = event_payload;
                    if let Value::Object(map) = &mut wasm_payload {
                        map.insert("ctx".into(), (*ctx_payload).clone());
                    }
                    Self::dispatch_wasm_event_value(
                        &wasm_extensions,
                        &event_name,
                        &wasm_payload,
                        timeout_ms,
                    )
                    .await?
                    .or(response)
                } else {
                    response
                };

            let duration_ms = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
            tracing::info!(
                event = "ext.event.end",
                event_name = %event_name,
                duration_ms,
                has_response = response.is_some(),
                "Extension event dispatch end"
            );

            Ok(response)
        })
        .await
    }

    #[cfg(feature = "wasm-host")]
    async fn dispatch_wasm_event_value(
        extensions: &[WasmExtensionHandle],
        event_name: &str,
        event_payload: &Value,
        timeout_ms: u64,
    ) -> Result<Option<Value>> {
        if event_name == "user_bash" {
            // A shell override owns execution once it responds. Starting later
            // handlers concurrently could perform the same command twice, even
            // if only one of their results is eventually kept.
            let started_at = Instant::now();
            for extension in extensions
                .iter()
                .filter(|ext| ext.event_hooks().iter().any(|hook| hook == event_name))
            {
                let remaining_timeout_ms = user_bash_remaining_timeout(timeout_ms, started_at)?;
                match extension
                    .handle_event_value(event_payload, remaining_timeout_ms)
                    .await
                {
                    Ok(Some(value)) => return Ok(Some(value)),
                    Ok(None) => {}
                    Err(err) => {
                        tracing::warn!(
                            event = "ext.wasm.dispatch.failed",
                            extension_name = %extension.registration().name,
                            event_name = %event_name,
                            error = %err,
                            "WASM extension event dispatch failed"
                        );
                        return Err(err);
                    }
                }
            }
            return Ok(None);
        }

        // Fan out across subscribed extensions concurrently. A single
        // slow or deadlocked extension bounds to its own per-instance
        // timeout and cannot block its peers — each `WasmExtensionHandle`
        // carries its own `Arc<AsyncMutex<Instance>>`, so these futures
        // don't share a lock.
        //
        // Aggregate in stable subscription order. Session before-events
        // retain the first veto; other events keep last-response semantics.
        // All started handlers still settle and report their errors.
        let calls = extensions
            .iter()
            .filter(|ext| ext.event_hooks().iter().any(|hook| hook == event_name))
            .map(|ext| async move {
                let ext_name = ext.registration().name.clone();
                let result = ext.handle_event_value(event_payload, timeout_ms).await;
                (ext_name, result)
            })
            .collect::<Vec<_>>();

        if calls.is_empty() {
            return Ok(None);
        }

        let results = futures::future::join_all(calls).await;

        // Walk every result so each failing extension gets its own
        // attributed warn! line before we bubble. The sequential code
        // also short-circuited on the first error, but because it was
        // sequential the later extensions never ran — here they did,
        // and we want the operator to see which ones also failed.
        let mut response = None;
        let mut first_err: Option<Error> = None;
        for (ext_name, result) in results {
            match result {
                Ok(Some(value)) => {
                    if first_err.is_none() {
                        merge_wasm_event_response(event_name, &mut response, value);
                    }
                }
                Ok(None) => {}
                Err(err) => {
                    tracing::warn!(
                        event = "ext.wasm.dispatch.failed",
                        extension_name = %ext_name,
                        event_name = %event_name,
                        error = %err,
                        "WASM extension event dispatch failed"
                    );
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(response)
    }

    /// Dispatch an event to all registered extensions.
    ///
    /// Uses the per-event default deadline (see
    /// [`ExtensionEventName::default_timeout_ms`]): informational
    /// fire-and-forget events like `turn_start` get
    /// [`EXTENSION_INFO_EVENT_TIMEOUT_MS`], while actionable events
    /// (`tool_call`, `session_before_*`, etc.) keep the full
    /// [`EXTENSION_EVENT_TIMEOUT_MS`].
    pub async fn dispatch_event(
        &self,
        event: ExtensionEventName,
        data: Option<Value>,
    ) -> Result<()> {
        let _ = self
            .dispatch_event_value(event, data, event.default_timeout_ms(), None)
            .await?;
        Ok(())
    }

    /// Dispatch an event to all registered extensions and return the raw response (if any).
    pub async fn dispatch_event_with_response(
        &self,
        event: ExtensionEventName,
        data: Option<Value>,
        timeout_ms: u64,
    ) -> Result<Option<Value>> {
        self.dispatch_event_value(event, data, timeout_ms, None)
            .await
    }

    /// Dispatch the active request's context with its fresh native estimate.
    /// This is deliberately separate from arbitrary event data: extensions
    /// cannot supply the host snapshot through a context transform result.
    pub(crate) async fn dispatch_context_with_usage(
        &self,
        data: Value,
        usage: Option<ExtensionContextUsage>,
        tools: Vec<Value>,
        system_prompt: String,
        timeout_ms: u64,
    ) -> Result<Option<Value>> {
        self.dispatch_event_value(
            ExtensionEventName::Context,
            Some(data),
            timeout_ms,
            Some(ContextRequest {
                usage,
                tools,
                system_prompt,
            }),
        )
        .await
    }

    /// Dispatch `user_bash` for a `!command` the user typed. A hook that ran
    /// the command itself answers `{ result: BashResult }`, which replaces the
    /// shell run. Only an unhandled response permits the local shell to run:
    /// dispatch failures and malformed execution claims may follow effects
    /// that have already occurred and must never replay the command.
    pub async fn dispatch_user_bash(
        &self,
        command: &str,
        exclude_from_context: bool,
        cwd: &Path,
    ) -> Result<Option<crate::tools::BashRunResult>> {
        let response = match self
            .dispatch_event_with_response(
                ExtensionEventName::UserBash,
                Some(json!({
                    "command": command,
                    "excludeFromContext": exclude_from_context,
                    "cwd": cwd.display().to_string(),
                })),
                EXTENSION_EVENT_TIMEOUT_MS,
            )
            .await
        {
            Ok(Some(response)) => response,
            Ok(None) => return Ok(None),
            Err(err) => {
                tracing::warn!(
                    event = "ext.user_bash.failed",
                    error = %err,
                    "Failed to dispatch user_bash"
                );
                return Err(err);
            }
        };
        if let Some(result) = response.get("result") {
            return user_bash_result(result).map(Some).ok_or_else(|| {
                Error::extension(
                    "A user_bash hook returned a non-object result; refusing to execute the command locally",
                )
            });
        }
        if response.get("operations").is_some() {
            // pi-mono's `{ operations }` (run through the extension's own
            // exec) cannot cross the bridge: its members are functions. Do
            // not silently run a command intended for a different executor.
            return Err(Error::extension(
                "A user_bash hook returned unsupported shell operations; return a completed result instead. The command was not executed locally",
            ));
        }
        Ok(None)
    }

    pub async fn discover_resources(&self, cwd: &Path, reason: &str) -> ExtensionResourcePaths {
        let payload = json!({
            "cwd": cwd.display().to_string(),
            "reason": reason,
        });

        let response = match self
            .dispatch_event_with_response(
                ExtensionEventName::ResourcesDiscover,
                Some(payload),
                EXTENSION_EVENT_TIMEOUT_MS,
            )
            .await
        {
            Ok(value) => value,
            Err(err) => {
                tracing::warn!(
                    event = "ext.resources_discover.failed",
                    error = %err,
                    "Failed to dispatch resources_discover"
                );
                return ExtensionResourcePaths::default();
            }
        };

        let Some(value) = response else {
            return ExtensionResourcePaths::default();
        };
        let Some(obj) = value.as_object() else {
            return ExtensionResourcePaths::default();
        };

        let collect_paths = |keys: &[&str]| -> Vec<String> {
            let mut out = Vec::new();
            for key in keys {
                let Some(value) = obj.get(*key) else {
                    continue;
                };
                match value {
                    Value::Array(values) => {
                        for entry in values {
                            if let Some(path) = entry.as_str() {
                                let trimmed = path.trim();
                                if !trimmed.is_empty() {
                                    out.push(trimmed.to_string());
                                }
                            }
                        }
                    }
                    Value::String(path) => {
                        let trimmed = path.trim();
                        if !trimmed.is_empty() {
                            out.push(trimmed.to_string());
                        }
                    }
                    _ => {}
                }
            }
            out
        };

        let skill_paths = collect_paths(&["skillPaths", "skill_paths"]);
        let prompt_paths = collect_paths(&["promptPaths", "prompt_paths"]);
        let theme_paths = collect_paths(&["themePaths", "theme_paths"]);

        if skill_paths.is_empty() && prompt_paths.is_empty() && theme_paths.is_empty() {
            return ExtensionResourcePaths::default();
        }

        let roots = self.extension_roots();
        ExtensionResourcePaths {
            skill_paths: Self::resolve_resource_paths(cwd, &roots, skill_paths),
            prompt_paths: Self::resolve_resource_paths(cwd, &roots, prompt_paths),
            theme_paths: Self::resolve_resource_paths(cwd, &roots, theme_paths),
        }
    }

    /// Dispatch a cancellable event to all registered extensions.
    pub async fn dispatch_cancellable_event(
        &self,
        event: ExtensionEventName,
        data: Option<Value>,
        timeout_ms: u64,
    ) -> Result<bool> {
        let Some(response) = self
            .dispatch_event_value(event, data, timeout_ms, None)
            .await?
        else {
            return Ok(false);
        };

        Ok(event_response_cancels(&response))
    }

    /// Dispatch multiple fire-and-forget events to subscribed runtimes.
    ///
    /// Events that have no registered hooks are filtered out before crossing
    /// the bridge.  Returns `Ok(())` — individual per-event errors are logged
    /// but do not fail the batch. JS-only batches retain a single bridge call;
    /// batches with WASM subscribers use the shared ordered dispatch path.
    pub async fn dispatch_event_batch(
        &self,
        events: Vec<(ExtensionEventName, Option<Value>)>,
    ) -> Result<()> {
        if events.is_empty() {
            return Ok(());
        }

        #[cfg(feature = "wasm-host")]
        if self.wasm_extensions().iter().any(|extension| {
            events.iter().any(|(event, _)| {
                extension
                    .event_hooks()
                    .iter()
                    .any(|hook| hook == event.as_str())
            })
        }) {
            // The single-bridge optimization only reaches JS/native runtimes.
            // Observation events arrive here through EventCoalescer, so using
            // it for WASM would silently discard message/tool boundaries while
            // still delivering their coalesced updates. Share direct dispatch's
            // subscriptions, context, deadlines, and cancellation ownership.
            for (event, data) in events {
                if let Err(err) = self.dispatch_event(event, data).await {
                    tracing::warn!(
                        event = "ext.event_batch.error",
                        event_name = %event,
                        error = %err,
                        "Batch event dispatch failed"
                    );
                }
            }
            return Ok(());
        }

        let timeout_ms = self.effective_timeout(EXTENSION_EVENT_TIMEOUT_MS);

        // Filter to events with hooks using snapshot (no mutex) for hook check.
        let snap = self.read_snapshot();
        let mut filtered = Vec::with_capacity(events.len());
        let mut refresh_session_context = false;
        for (event, data) in &events {
            let event_name = event.to_string();
            if snap.hook_bitmap.contains(&event_name) {
                refresh_session_context |= Self::event_refreshes_session_context(*event);
                let event_payload = match data {
                    None => json!({ "type": event_name }),
                    Some(Value::Object(map)) => {
                        let mut map = map.clone();
                        map.insert("type".into(), Value::String(event_name.clone()));
                        Value::Object(map)
                    }
                    Some(other) => json!({ "type": event_name, "data": other }),
                };
                filtered.push((event_name, event_payload));
            }
        }
        drop(snap);
        let filtered_events = filtered;

        // Only lock mutex for js_runtime if there are events to dispatch.
        let runtime = if filtered_events.is_empty() {
            None
        } else {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.runtime.clone()
        };

        if filtered_events.is_empty() {
            return Ok(());
        }

        if refresh_session_context {
            self.invalidate_ctx_cache();
        }
        let ctx_payload = self.get_or_build_ctx_payload().await?;

        if let Some(runtime) = runtime {
            // Same record `dispatch_event_value` emits, for the same reason:
            // this is the host's own statement that an event reached
            // extensions, and it is the only way an operator can answer "did my
            // extension get this?". Logging it on one route and not the other
            // made that answer depend on an internal detail — whether the event
            // happened to be coalescable — which is invisible from outside
            // (bd-82331). Emitted inside this branch because without a runtime
            // nothing is dispatched and the line would be a lie.
            for (event_name, _) in &filtered_events {
                tracing::info!(
                    event = "ext.event.start",
                    event_name = %event_name,
                    timeout_ms,
                    batched = true,
                    "Extension event dispatch start"
                );
            }
            let results = runtime
                .dispatch_event_batch(filtered_events, ctx_payload, timeout_ms)
                .await;
            if let Err(err) = &results {
                tracing::warn!(
                    event = "ext.event_batch.error",
                    error = %err,
                    "Batch event dispatch failed"
                );
            }
        }

        Ok(())
    }

    /// Dispatch a `tool_call` event to registered extensions and return the first
    /// blocking response (if any).
    #[allow(clippy::too_many_lines)]
    pub async fn dispatch_tool_call(
        &self,
        tool_call: &crate::model::ToolCall,
        timeout_ms: u64,
    ) -> Result<Option<ToolCallEventResult>> {
        let timeout_ms = self.effective_timeout(timeout_ms);
        let event_name = "tool_call";
        // O(1) hook bitmap check.
        let (runtime, has_hook_js) = {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let has_hook = guard.hook_bitmap.contains(event_name);
            (guard.runtime.clone(), has_hook)
        };

        #[cfg(feature = "wasm-host")]
        let (wasm_extensions, has_hook_wasm) = {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let has_hook_wasm = guard
                .wasm_extensions
                .iter()
                .any(|ext| ext.event_hooks().iter().any(|hook| hook == event_name));
            (guard.wasm_extensions.clone(), has_hook_wasm)
        };

        let has_any_hook = {
            #[cfg(feature = "wasm-host")]
            {
                has_hook_js || has_hook_wasm
            }
            #[cfg(not(feature = "wasm-host"))]
            {
                has_hook_js
            }
        };

        if !has_any_hook {
            return Ok(None);
        }

        // Reuse cached event context payload instead of rebuilding session state
        // on every tool_call dispatch.
        let ctx_payload = self.get_or_build_ctx_payload().await?;
        let event_payload = json!({
            "type": "tool_call",
            "toolName": tool_call.name.clone(),
            "toolCallId": tool_call.id.clone(),
            "input": tool_call.arguments.clone()
        });

        let mut response: Option<ToolCallEventResult> = None;

        if let Some(runtime) = runtime
            && has_hook_js
        {
            let js_response = runtime
                .dispatch_event(
                    event_name.to_string(),
                    event_payload.clone(),
                    Arc::clone(&ctx_payload),
                    timeout_ms,
                )
                .await?;
            if !js_response.is_null() {
                let parsed: ToolCallEventResult = serde_json::from_value(js_response)
                    .map_err(|err| Error::extension(err.to_string()))?;
                if parsed.block {
                    return Ok(Some(parsed));
                }
                response = Some(parsed);
            }
        }

        #[cfg(feature = "wasm-host")]
        if has_hook_wasm {
            let mut wasm_payload = event_payload;
            if let Value::Object(map) = &mut wasm_payload {
                map.insert("ctx".to_string(), (*ctx_payload).clone());
            }
            if let Some(value) = Self::dispatch_wasm_event_value(
                &wasm_extensions,
                event_name,
                &wasm_payload,
                timeout_ms,
            )
            .await?
            {
                let parsed: ToolCallEventResult = serde_json::from_value(value)
                    .map_err(|err| Error::extension(err.to_string()))?;
                if parsed.block {
                    return Ok(Some(parsed));
                }
                response = response.or(Some(parsed));
            }
        }

        Ok(response)
    }

    /// Dispatch a `tool_result` event and return the accepted content/details
    /// overrides. QuickJS handlers compose explicit overrides in event order.
    #[allow(clippy::too_many_lines)]
    #[allow(clippy::significant_drop_tightening)]
    pub async fn dispatch_tool_result(
        &self,
        tool_call: &crate::model::ToolCall,
        output: &crate::tools::ToolOutput,
        is_error: bool,
        timeout_ms: u64,
    ) -> Result<Option<ToolResultEventResult>> {
        let timeout_ms = self.effective_timeout(timeout_ms);
        let event_name = "tool_result";

        // O(1) hook bitmap check.
        let (runtime, has_hook_js) = {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let has_hook = guard.hook_bitmap.contains(event_name);
            (guard.runtime.clone(), has_hook)
        };

        #[cfg(feature = "wasm-host")]
        let (wasm_extensions, has_hook_wasm) = {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let has_hook_wasm = guard
                .wasm_extensions
                .iter()
                .any(|ext| ext.event_hooks().iter().any(|hook| hook == event_name));
            (guard.wasm_extensions.clone(), has_hook_wasm)
        };

        let has_any_hook = {
            #[cfg(feature = "wasm-host")]
            {
                has_hook_js || has_hook_wasm
            }
            #[cfg(not(feature = "wasm-host"))]
            {
                has_hook_js
            }
        };

        if !has_any_hook {
            return Ok(None);
        }

        // Use cached context payload.
        let ctx_payload = self.get_or_build_ctx_payload().await?;

        let event_payload = json!({
            "type": "tool_result",
            "toolName": tool_call.name.clone(),
            "toolCallId": tool_call.id.clone(),
            "input": tool_call.arguments.clone(),
            "content": output.content.clone(),
            "details": output.details.clone(),
            "isError": is_error,
            // Context-mode and other result consumers read this complete
            // output object. The flat fields remain the transform contract.
            "result": {
                "content": output.content.clone(),
                "details": output.details.clone(),
                "isError": is_error
            }
        });

        let mut response: Option<ToolResultEventResult> = None;

        if let Some(runtime) = runtime
            && has_hook_js
        {
            let js_response = runtime
                .dispatch_event(
                    event_name.to_string(),
                    event_payload.clone(),
                    Arc::clone(&ctx_payload),
                    timeout_ms,
                )
                .await?;
            if !js_response.is_null() {
                response = Some(
                    serde_json::from_value(js_response)
                        .map_err(|err| Error::extension(err.to_string()))?,
                );
            }
        }

        #[cfg(feature = "wasm-host")]
        if has_hook_wasm {
            let mut wasm_payload = event_payload;
            if let Value::Object(map) = &mut wasm_payload {
                // A later runtime must observe the accepted JS transform,
                // including through the complete result object.
                if let Some(previous) = &response {
                    if let Some(content) = &previous.content {
                        map.insert("content".into(), json!(content));
                    }
                    if let Some(details) = &previous.details {
                        map.insert("details".into(), details.clone());
                    }
                }
                map.insert("ctx".into(), (*ctx_payload).clone());
            }
            refresh_tool_result_event_payload(&mut wasm_payload);
            if let Some(value) = Self::dispatch_wasm_event_value(
                &wasm_extensions,
                event_name,
                &wasm_payload,
                timeout_ms,
            )
            .await?
            {
                let next: ToolResultEventResult = serde_json::from_value(value)
                    .map_err(|err| Error::extension(err.to_string()))?;
                if let Some(previous) = &mut response {
                    if next.content.is_some() {
                        previous.content = next.content;
                    }
                    if next.details.is_some() {
                        previous.details = next.details;
                    }
                } else {
                    response = Some(next);
                }
            }
        }

        Ok(response)
    }

    /// Invalidate the context cache, forcing the next dispatch to rebuild it.
    ///
    /// Call this when session content changes outside the normal setter flow
    /// (e.g. after appending messages to a session).
    pub fn invalidate_ctx_cache(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.ctx_generation = guard.ctx_generation.wrapping_add(1);
        self.refresh_snapshot_with_guard_release(guard);
    }

    /// Check whether any extension has registered a hook for the given event.
    /// JavaScript hooks use the lock-free, O(1) registry bitmap. Optional WASM
    /// registrations live outside that bitmap and are checked on a miss.
    pub fn has_hook_for(&self, event_name: &str) -> bool {
        let in_bitmap = self.read_snapshot().hook_bitmap.contains(event_name);
        #[cfg(feature = "wasm-host")]
        {
            if in_bitmap {
                return true;
            }
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .wasm_extensions
                .iter()
                .any(|ext| ext.event_hooks().iter().any(|hook| hook == event_name))
        }
        #[cfg(not(feature = "wasm-host"))]
        in_bitmap
    }

    /// Returns `true` if at least one event hook is registered across all
    /// extensions.  Use this as a fast-path gate to skip event serialization
    /// entirely when no hooks are present.
    ///
    /// Lock-free: reads from the RCU snapshot.
    pub fn has_any_event_hooks(&self) -> bool {
        self.read_snapshot().has_any_hooks
    }
}

#[cfg(any(feature = "wasm-host", test))]
fn should_dispatch_wasm_event(event_name: &str, response: Option<&Value>) -> bool {
    response.is_none_or(|value| {
        !session_event_response_cancels(event_name, value)
            && (event_name != "user_bash" || value.is_null())
    })
}

#[cfg(any(feature = "wasm-host", test))]
fn merge_wasm_event_response(event_name: &str, response: &mut Option<Value>, value: Value) {
    if !response
        .as_ref()
        .is_some_and(|current| session_event_response_cancels(event_name, current))
    {
        *response = Some(value);
    }
}

#[cfg(test)]
mod context_usage_tests {
    use super::{context_usage_for_branch, extension_message_tokens};
    use crate::extensions::ExtensionContextUsage;
    use serde_json::{Value, json};

    fn anchor(provider: &str, model: &str) -> Value {
        json!({
            "type": "message", "id": "response",
            "message": {
                "role": "assistant", "provider": provider, "model": model, "api": "api",
                "content": [{"type": "text", "text": "response"}], "stopReason": "stop",
                "usage": {"input": 14_000, "output": 1_000, "cacheRead": 0,
                          "cacheWrite": 0, "totalTokens": 15_000}
            }
        })
    }

    fn observe(branch: Vec<Value>) -> Value {
        serde_json::to_value(context_usage_for_branch(
            &json!({"model": {"provider": "p", "id": "m", "api": "api"}, "sessionBranch": branch}),
            ExtensionContextUsage::from_tokens(101_500, 128_000).unwrap(),
        ))
        .unwrap()
    }

    #[test]
    fn context_usage_keeps_the_provider_basis_and_only_adds_the_persistent_tail() {
        let usage = observe(vec![
            json!({"type": "message", "message": {"role": "user", "content": "o".repeat(360_000)}}),
            anchor("p", "m"),
            json!({"type": "message", "message": {"role": "user", "content": "n".repeat(2_000)}}),
        ]);
        assert_eq!(usage["tokens"], 15_500);
        assert_eq!(usage["contextWindow"], 128_000);
        assert!(usage["percent"].as_f64().unwrap() > 12.0);
        assert!(usage["percent"].as_f64().unwrap() < 13.0);

        // No measurement yet: the native estimate still describes fresh input.
        assert_eq!(observe(Vec::new())["tokens"], 101_500);
        let unscoped = serde_json::to_value(context_usage_for_branch(
            &json!({}),
            ExtensionContextUsage::from_tokens(101_500, 128_000).unwrap(),
        ))
        .unwrap();
        assert_eq!(unscoped["tokens"], 101_500);
    }

    #[test]
    fn context_usage_refuses_invalidated_foreign_and_ambiguous_measurements() {
        let mut branches = vec![
            vec![anchor("p", "m"), json!({"type": "compaction", "summary": "changed"})],
            vec![anchor("p", "m"), json!({"type": "context_edit", "targetId": "response"})],
            vec![anchor("p", "m"), anchor("other-provider", "m")],
            vec![anchor("p", "m"), anchor("p", "m-alias")],
        ];
        let mut different_api = anchor("p", "m");
        different_api["message"]["api"] = json!("different-api");
        branches.push(vec![anchor("p", "m"), different_api]);
        let mut oversized = anchor("p", "m");
        oversized["message"]["usage"]["totalTokens"] = json!(9_007_199_254_740_992_u64);
        branches.push(vec![oversized]);
        let mut unsupported = anchor("p", "m");
        unsupported["message"]["usage"] = json!({
            "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0
        });
        unsupported["message"]["content"] = json!([
            {"type": "toolCall", "name": "tool", "arguments": {"fraction": 0.1}}
        ]);
        branches.push(vec![anchor("p", "m"), unsupported]);
        for branch in branches {
            let usage = observe(branch);
            assert_eq!(usage["tokens"], Value::Null, "{usage}");
            assert_eq!(usage["percent"], Value::Null, "{usage}");
            assert_eq!(usage["contextWindow"], 128_000, "{usage}");
        }

        // A successful response after an invalidation supplies a new basis.
        let usage = observe(vec![json!({"type": "compaction"}), anchor("p", "m")]);
        assert_eq!(usage["tokens"], 15_000);
        let mut older_message = anchor("p", "m");
        older_message["message"].as_object_mut().unwrap().remove("api");
        assert_eq!(observe(vec![older_message.clone()])["tokens"], 15_000);
        older_message["message"]["api"] = json!("");
        assert_eq!(observe(vec![older_message])["tokens"], 15_000);
        let older_model = serde_json::to_value(context_usage_for_branch(
            &json!({"model": {"provider": "p", "id": "m"},
                    "sessionBranch": [anchor("p", "m")]}),
            ExtensionContextUsage::from_tokens(101_500, 128_000).unwrap(),
        ))
        .unwrap();
        assert_eq!(older_model["tokens"], 15_000);
    }

    #[test]
    fn context_usage_ignores_failed_measurements_and_preserves_cached_usage_components() {
        let mut branch = vec![anchor("p", "m")];
        for reason in ["error", "aborted"] {
            let mut failed = anchor("foreign", "foreign");
            failed["message"]["stopReason"] = json!(reason);
            failed["message"]["usage"]["totalTokens"] = json!(999_999);
            failed["message"]["content"] = json!([{"type": "text", "text": "tail"}]);
            branch.push(failed);
        }
        assert_eq!(observe(branch)["tokens"], 15_002);
        let mut measured = anchor("p", "m");
        measured["message"]["usage"] = json!({
            "input": 10, "output": 20, "cacheRead": 30, "cacheWrite": 40, "totalTokens": 0
        });
        assert_eq!(observe(vec![measured.clone()])["tokens"], 100);
        measured["message"]["usage"]["totalTokens"] = json!(50);
        assert_eq!(observe(vec![measured])["tokens"], 50);
    }

    #[test]
    fn context_usage_tail_costs_match_content_estimates_without_serializing_metadata() {
        let large = "encoded".repeat(40_000);
        let usage = observe(vec![
            anchor("p", "m"),
            json!({"type": "message", "message": {
                "role": "toolResult", "content": [
                    {"type": "text", "text": "abcd"},
                    {"type": "image", "data": large, "mimeType": "image/png"}
                ], "details": large
            }}),
            json!({"type": "custom_message", "content": "😀😀😀", "details": large}),
            json!({"type": "branch_summary", "summary": "12345"}),
            json!({"type": "custom", "data": large}),
        ]);
        assert_eq!(usage["tokens"], 16_205);
        for (message, expected) in [
            (json!({"role": "user", "content": ""}), 0),
            (json!({"role": "assistant", "content": null}), 0),
            (json!({"role": "bashExecution", "command": "ls", "output": "file"}), 2),
            (json!({"role": "compactionSummary", "summary": "12345"}), 2),
            (json!({"role": "system", "content": "abcd",
                    "sections": {"identity": "efgh", "rules": "ijkl", "empty": ""},
                    "toolsAdded": [{"name": "t"}]}), 7),
            (json!({"role": "assistant", "content": [
                {"type": "text", "text": "abcd", "textSignature": large},
                {"type": "thinking", "thinking": "12345678", "thinkingSignature": large},
                {"type": "toolCall", "name": "read", "arguments": {"q": "x"}}
            ]}), 7),
        ] {
            assert_eq!(extension_message_tokens(&message), Some(expected), "{message}");
        }
    }
}

#[cfg(feature = "wasm-host")]
fn user_bash_remaining_timeout(timeout_ms: u64, started_at: Instant) -> Result<u64> {
    let remaining = Duration::from_millis(timeout_ms)
        .checked_sub(started_at.elapsed())
        .filter(|remaining| !remaining.is_zero())
        .ok_or_else(|| Error::extension("user_bash hook dispatch timed out"))?;
    // The WASM handle treats zero as unlimited, so a sub-millisecond remainder
    // must stay bounded instead of accidentally disabling the deadline.
    Ok(u64::try_from(remaining.as_millis())
        .unwrap_or(u64::MAX)
        .max(1))
}

/// A `user_bash` hook's `result` (OMP's `BashResult`, camelCase or
/// snake_case keys).
fn user_bash_result(result: &Value) -> Option<crate::tools::BashRunResult> {
    let obj = result.as_object()?;

    let mut output = obj
        .get("output")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let exit_code = obj
        .get("exitCode")
        .and_then(Value::as_i64)
        .or_else(|| obj.get("exit_code").and_then(Value::as_i64))
        .unwrap_or(0);
    let cancelled = obj
        .get("cancelled")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let truncated = obj
        .get("truncated")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    // A hook has already executed its command. Invalid optional metadata must
    // not discard its result and cause the caller to execute the command again.
    let capture = obj.get("capture").and_then(|value| {
        serde_json::from_value::<crate::tools::BashCapture>(value.clone())
            .ok()
            .or_else(|| {
                // A malformed optional detail must not erase a known capture
                // limitation or restore a contradictory full-output claim.
                let fields = value.as_object()?;
                let capture = crate::tools::BashCapture {
                    output_complete: fields
                        .get("outputComplete")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                    artifact_truncated: fields
                        .get("artifactTruncated")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    artifact_error: fields
                        .get("artifactError")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    artifact_path: fields
                        .get("artifactPath")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                };
                (!capture.is_complete()).then_some(capture)
            })
    });
    if let Some(capture) = &capture
        && !capture.is_complete()
    {
        capture.append_notice(&mut output);
    }
    let full_output_path = obj
        .get("fullOutputPath")
        .or_else(|| obj.get("full_output_path"))
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .filter(|_| {
            capture
                .as_ref()
                .is_none_or(crate::tools::BashCapture::is_complete)
        });
    let cancellation = obj.get("cancellation").and_then(Value::as_object);
    let cancellation_reason = cancellation
        .and_then(|details| details.get("reason"))
        .and_then(Value::as_str)
        .and_then(|reason| match reason {
            "timeout" => Some(crate::tools::BashCancellationReason::Timeout),
            "ambient_cancellation" => {
                Some(crate::tools::BashCancellationReason::AmbientCancellation)
            }
            _ => None,
        });
    let timeout_ms = cancellation
        .and_then(|details| details.get("timeoutMs"))
        .or_else(|| obj.get("timeoutMs"))
        .and_then(Value::as_u64);

    Some(crate::tools::BashRunResult {
        output,
        exit_code: i32::try_from(exit_code).unwrap_or(0),
        cancelled,
        cancellation_reason,
        timeout_ms,
        truncated,
        full_output_path,
        truncation: None,
        capture,
    })
}

#[cfg(test)]
mod session_event_veto_tests {
    use super::{merge_wasm_event_response, should_dispatch_wasm_event};
    use serde_json::{Value, json};

    #[test]
    fn wasm_session_aggregation_preserves_the_first_veto_and_stops_runtime_handoff() {
        for event_name in [
            "session_before_switch",
            "session_before_fork",
            "session_before_compact",
            "session_before_tree",
        ] {
            for veto in [
                json!(false),
                json!({"cancel": true, "reason": "first veto"}),
                json!({"cancelled": true, "reason": "first veto"}),
            ] {
                let mut response = None;
                for value in [
                    json!(true),
                    json!({"cancel": 1, "cancelled": "true"}),
                    veto.clone(),
                    json!({"cancel": false, "cancelled": false}),
                    json!({"cancelled": true, "reason": "later veto"}),
                    Value::Null,
                ] {
                    merge_wasm_event_response(event_name, &mut response, value);
                }
                assert_eq!(
                    response,
                    Some(veto),
                    "{event_name} must retain the first veto"
                );
                assert!(
                    !should_dispatch_wasm_event(event_name, response.as_ref()),
                    "{event_name} must not reach another runtime after a veto"
                );
            }
        }
    }

    #[test]
    fn wasm_session_aggregation_keeps_strict_flags_and_other_event_semantics() {
        for event_name in [
            "session_before_switch",
            "session_before_fork",
            "session_before_compact",
            "session_before_tree",
        ] {
            let mut response = None;
            for value in [
                json!(true),
                json!({"cancel": 1}),
                json!({"cancel": "true"}),
                json!({"cancelled": [true]}),
                json!({"cancelled": false, "reason": "allowed"}),
            ] {
                assert!(should_dispatch_wasm_event(event_name, Some(&value)));
                merge_wasm_event_response(event_name, &mut response, value);
            }
            assert_eq!(
                response,
                Some(json!({"cancelled": false, "reason": "allowed"}))
            );
        }

        for event_name in ["session_start", "session_before_custom", "tool_result"] {
            let mut response = None;
            merge_wasm_event_response(event_name, &mut response, json!(false));
            merge_wasm_event_response(event_name, &mut response, json!({"cancel": true}));
            merge_wasm_event_response(event_name, &mut response, json!({"last": true}));
            assert_eq!(response, Some(json!({"last": true})));
            assert!(should_dispatch_wasm_event(event_name, response.as_ref()));
        }

        assert!(should_dispatch_wasm_event("user_bash", None));
        assert!(should_dispatch_wasm_event("user_bash", Some(&Value::Null)));
        assert!(!should_dispatch_wasm_event(
            "user_bash",
            Some(&json!(false))
        ));
        assert!(!should_dispatch_wasm_event(
            "user_bash",
            Some(&json!({"result": {"output": "already executed"}}))
        ));
    }
}

#[cfg(test)]
mod provider_catalog_tests {
    use super::*;

    #[test]
    fn context_model_resolves_public_limits_for_session_and_manager_identities() {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("build runtime");
        runtime.block_on(async {
            let first = json!({
                "provider": "first", "id": "shared", "api": "openai-completions",
                "contextWindow": 32_768, "maxTokens": 4_096,
            });
            let second = json!({
                "provider": "second", "id": "shared", "api": "anthropic-messages",
                "contextWindow": 200_000, "maxTokens": 16_384,
                "reasoning": true, "input": ["text", "image"],
            });
            let manager = ExtensionManager::new();
            manager.set_extension_models(vec![first.clone(), second.clone()]);
            manager.set_current_model(Some("first".into()), Some("shared".into()));
            let fallback = manager.get_or_build_ctx_payload().await.unwrap();
            assert_eq!(fallback["model"], first);

            // A restored branch is authoritative even if the manager still
            // holds the old selection. Matching the ID alone picks the wrong
            // provider's context window and API.
            let mut session = crate::session::Session::create();
            session.append_model_change("second".into(), "shared".into());
            manager.set_session(Arc::new(crate::session::SessionHandle(Arc::new(
                asupersync::sync::Mutex::new(session),
            ))));
            let restored = manager.get_or_build_ctx_payload().await.unwrap();
            assert_eq!(restored["model"], second);
            assert_eq!(
                restored["sessionState"]["model"],
                json!({"provider": "second", "id": "shared"}),
                "model enrichment must not rewrite persisted session identity",
            );

            // Model configuration changes must invalidate the cached limits.
            let mut updated = second;
            updated["contextWindow"] = json!(300_000);
            manager.set_extension_models(vec![first, updated.clone()]);
            let refreshed = manager.get_or_build_ctx_payload().await.unwrap();
            assert_eq!(refreshed["model"], updated);
            assert_eq!(restored["model"]["contextWindow"], json!(200_000));
        });
    }

    #[test]
    fn unknown_context_model_does_not_borrow_another_providers_limits() {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("build runtime");
        runtime.block_on(async {
            let manager = ExtensionManager::new();
            manager.set_extension_models(vec![json!({
                "provider": "registered", "id": "shared",
                "contextWindow": 200_000, "maxTokens": 16_384,
            })]);
            manager.set_current_model(Some("local".into()), Some("shared".into()));
            let payload = manager.get_or_build_ctx_payload().await.unwrap();
            assert_eq!(
                payload["model"],
                json!({"provider": "local", "id": "shared"}),
            );
            manager.set_current_model(None, None);
            let payload = manager.get_or_build_ctx_payload().await.unwrap();
            assert!(payload.get("model").is_none());
        });
    }

    #[test]
    fn delayed_snapshot_cannot_overwrite_a_newer_provider_catalog() {
        let manager = ExtensionManager::new();
        manager.register_provider(json!({ "id": "first", "models": [{ "id": "chat" }] }));
        let delayed = {
            let mut inner = manager.inner.lock().unwrap();
            ExtensionManager::build_snapshot_from_inner(&mut inner)
        };
        manager.register_provider(json!({ "id": "second", "models": [{ "id": "chat" }] }));
        manager.set_current_model(Some("second".into()), Some("chat".into()));
        let accepted = manager.read_snapshot();
        manager.publish_snapshot(delayed);
        let current = manager.read_snapshot();
        assert!(Arc::ptr_eq(&accepted, &current));
        assert_eq!(current.providers.len(), 2);
        assert_eq!(current.current_provider.as_deref(), Some("second"));
        assert_eq!(manager.snapshot_version(), current.version);
    }

    #[test]
    fn catalog_source_handle_does_not_retain_the_session_snapshot() {
        let manager = ExtensionManager::new();
        let snapshot = Arc::downgrade(&manager.snapshot);
        let handle = manager.handle();
        assert!(handle.upgrade().is_some());
        drop(manager);
        assert!(snapshot.upgrade().is_none());
        assert!(handle.upgrade().is_none());
    }
}

#[cfg(test)]
mod user_bash_result_tests {
    use super::user_bash_result;
    use serde_json::json;

    #[cfg(feature = "wasm-host")]
    #[test]
    fn exhausted_user_bash_budget_never_becomes_an_unlimited_wasm_timeout() {
        let now = std::time::Instant::now();
        assert!(super::user_bash_remaining_timeout(0, now).is_err());
        let expired = now
            .checked_sub(std::time::Duration::from_secs(1))
            .expect("earlier instant");
        assert!(super::user_bash_remaining_timeout(1, expired).is_err());
    }

    #[test]
    fn incomplete_capture_never_advertises_a_full_output_path() {
        for (output_complete, artifact_truncated, artifact_error) in [
            (false, false, None),
            (true, true, None),
            (true, false, Some("disk full")),
        ] {
            let result = user_bash_result(&json!({
                "output": "retained command output",
                "exitCode": 0,
                "fullOutputPath": "retained.log",
                "capture": {
                    "outputComplete": output_complete,
                    "artifactTruncated": artifact_truncated,
                    "artifactError": artifact_error,
                    "artifactPath": "retained.log"
                }
            }))
            .expect("capture limitations must preserve the executed hook result");

            assert!(result.full_output_path.is_none());
            assert!(result.output.starts_with("retained command output"));
            assert!(result.output.contains("[Command capture:"));
            assert_eq!(
                result
                    .output
                    .contains("[Output capture stopped before all readers finished"),
                !output_complete
            );
            let capture = result.capture.expect("typed capture metadata");
            assert_eq!(capture.output_complete, output_complete);
            assert_eq!(capture.artifact_truncated, artifact_truncated);
            assert_eq!(capture.artifact_error.as_deref(), artifact_error);
            assert_eq!(capture.artifact_path.as_deref(), Some("retained.log"));
        }
    }

    #[test]
    fn complete_capture_keeps_full_output_and_defaults_optional_fields() {
        let result = user_bash_result(&json!({
            "output": "complete command output",
            "fullOutputPath": "complete.log",
            "capture": {
                "outputComplete": true,
                "futureCaptureDetail": "ignored"
            }
        }))
        .expect("complete hook result");

        assert_eq!(result.output, "complete command output");
        assert_eq!(result.full_output_path.as_deref(), Some("complete.log"));
        let capture = result.capture.expect("recognized capture metadata");
        assert!(capture.output_complete);
        assert!(!capture.artifact_truncated);
        assert!(capture.artifact_error.is_none());
        assert!(capture.artifact_path.is_none());
    }

    #[test]
    fn known_capture_limits_survive_malformed_optional_metadata() {
        for (supplied_capture, complete, truncated, error, path) in [
            (
                json!({"outputComplete": false, "artifactPath": false}),
                false,
                false,
                None,
                None,
            ),
            (
                json!({"artifactTruncated": true, "artifactPath": 5}),
                true,
                true,
                None,
                None,
            ),
            (
                json!({
                    "outputComplete": "unknown",
                    "artifactError": "disk full",
                    "artifactPath": "partial.log"
                }),
                true,
                false,
                Some("disk full"),
                Some("partial.log"),
            ),
        ] {
            let result = user_bash_result(&json!({
                "output": "hook already ran",
                "fullOutputPath": "claimed-full.log",
                "capture": supplied_capture
            }))
            .expect("partly malformed metadata must preserve the executed hook result");

            assert!(result.full_output_path.is_none());
            assert!(result.output.starts_with("hook already ran"));
            assert!(result.output.contains("[Command capture:"));
            let capture = result.capture.expect("known capture limitation");
            assert_eq!(capture.output_complete, complete);
            assert_eq!(capture.artifact_truncated, truncated);
            assert_eq!(capture.artifact_error.as_deref(), error);
            assert_eq!(capture.artifact_path.as_deref(), path);
        }
    }

    #[test]
    fn absent_or_malformed_capture_keeps_the_executed_hook_result() {
        for capture in [
            None,
            Some(json!(null)),
            Some(json!("unknown capture format")),
            Some(json!([])),
            Some(json!({"futureCaptureDetail": true})),
            Some(json!({"outputComplete": "yes"})),
            Some(json!({"outputComplete": true, "artifactTruncated": "yes"})),
            Some(json!({"outputComplete": true, "artifactError": 5})),
            Some(json!({"outputComplete": true, "artifactPath": false})),
        ] {
            let mut supplied = json!({
                "output": "hook already ran",
                "exit_code": 23,
                "cancelled": true,
                "truncated": true,
                "full_output_path": "hook.log"
            });
            if let Some(capture) = capture {
                supplied["capture"] = capture;
            }
            let result = user_bash_result(&supplied)
                .expect("optional metadata must not cause command re-execution");

            assert_eq!(result.output, "hook already ran");
            assert_eq!(result.exit_code, 23);
            assert!(result.cancelled);
            assert!(result.truncated);
            assert_eq!(result.full_output_path.as_deref(), Some("hook.log"));
            assert!(result.capture.is_none());
        }
    }
}
